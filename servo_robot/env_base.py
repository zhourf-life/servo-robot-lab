from ml_collections import config_dict
from mujoco_playground._src import mjx_env
from typing import Optional,Dict,Union,Any
import mujoco
from mujoco import mjx
from etils import epath
import jax.numpy as jp
import jax

try:  # 包方式运行（python -m ...）
    from . import constants
except ImportError:  # 脚本方式运行
    import constants

# 加载robot的xml文件和资源
def get_assets() -> Dict[str,bytes]:
    assets = {}
    mjx_env.update_assets(assets,constants.XML_PATH,"*.xml")
    mjx_env.update_assets(assets,constants.XML_PATH / "assets")
    return assets

# 环境基座
class ServoRobotBaseEnv(mjx_env.MjxEnv):
    def __init__(self,
                 xml_path:str,
                 config:config_dict.ConfigDict,
                 config_overrides:Optional[Dict[str,Union[str,int,list[Any]]]] = None,
                 ) -> None:
        super().__init__(config,config_overrides)
        self._mj_model = mujoco.MjModel.from_xml_string(epath.Path(xml_path).read_text(),assets=get_assets())
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model)
        self._xml_path = xml_path
        self.floating_base_name = constants.FLOATING_BASE_NAME
        # 获取执行器名称
        self.actuator_names=[self._mj_model.actuator(i).name for i in range(self._mj_model.nu)]
        # 获取关节名称，所有
        self.joint_names = [self._mj_model.joint(i).name for i in range(self._mj_model.njnt)]
        # ===== 执行器 → 关节的真实映射 =====
        # 执行器名和它驱动的关节名在 MuJoCo 中是两个概念，不能默认相同；
        # actuator_trnid[i, 0] 直接给出第 i 个执行器驱动的关节 ID。
        self.actuator_joint_ids = [
            int(self._mj_model.actuator_trnid[i, 0]) for i in range(self._mj_model.nu)
        ]
        self.actuator_joint_names = [
            self._mj_model.joint(jid).name for jid in self.actuator_joint_ids
        ]
        # 映射完整性断言（尽早发现 XML / 代码不一致，避免静默错误）
        assert len(self.actuator_joint_ids) == self._mj_model.nu
        assert len(set(self.actuator_joint_ids)) == self._mj_model.nu, \
            "存在多个执行器驱动同一个关节"
        assert all(jid >= 0 for jid in self.actuator_joint_ids), \
            "执行器传动目标关节 ID 无效"
        assert self.actuator_joint_names == constants.JOINTS_ORDER, (
            f"执行器顺序与 constants.JOINTS_ORDER 不一致: {self.actuator_joint_names}"
        )
        # backlash 关节 = 既不是浮动基座、也没有执行器驱动的关节（被动回差关节）
        self.backlash_joint_names = [
            i for i in self.joint_names
            if i != self.floating_base_name and i not in self.actuator_joint_names
        ]
        # 获取所有关节的id
        self.all_joint_ids = [self._mj_model.joint(i).id for i in range(self._mj_model.njnt)]
        # 获取所有关节的qpos地址
        self.all_joint_qpos_addr = [self.get_joint_addr_from_name(i) for i in self.joint_names]
        # 获取所有执行器关节的qvel地址
        self.actuator_joint_qpos_addr = [self.get_joint_addr_from_name(i) for i in self.actuator_joint_names]
        # 获取回差关节的id
        self.backlash_joint_ids = [self.get_joint_id_from_name(i) for i in self.backlash_joint_names]
        # 获取回差关节的qpos地址
        self.backlash_joint_qpos_addr = [self.get_joint_addr_from_name(i) for i in self.backlash_joint_names]
        # 获取所有关节的qvel地址
        self.all_qvel_addr = jp.array([self._mj_model.jnt_dofadr[jid] for jid in self.all_joint_ids])
        # 获取所有执行器关节的qvel地址
        self.actuator_qvel_addr = jp.array([self._mj_model.jnt_dofadr[jid] for jid in self.actuator_joint_ids])
        # 建立执行器关节名字和id的映射字典
        self.actuator_joint_dict = {
            name: jid for name, jid in zip(self.actuator_joint_names, self.actuator_joint_ids)
        }
        # 获取浮动基座的qpos地址
        self._floating_base_qpos_addr = self._mj_model.jnt_qposadr[jp.where(self._mj_model.jnt_type==0)][0]
        # 获取浮动基座的qvel地址
        self._floating_base_qvel_addr = self._mj_model.jnt_dofadr[jp.where(self._mj_model.jnt_type==0)][0]
        # 获取浮动基座的id
        self._floating_base_id = self._mj_model.joint(self.floating_base_name).id
        # 浮动基和执行器关节的id，不含回差
        no_backlash_idx = self.actuator_joint_ids + list[int]([self._floating_base_id])
        no_backlash_idx = jp.array(no_backlash_idx).sort()
        self.all_joint_no_backlash_ids = [idx for idx in no_backlash_idx]

        self.backlash_idx_to_add = []
        for i, actuator_name in enumerate(self.actuator_joint_names):
            if actuator_name + "_backlash" not in self.backlash_joint_names:
                self.backlash_idx_to_add.append(i)
        print(f"backlash_idx_to_add: {self.backlash_idx_to_add}")

        # 预计算：每个 backlash 关节值在"执行器顺序"向量中的落点。
        # 用于把 backlash 关节 qpos 一次性对齐到执行器维度（替代逐步 jp.insert），
        # 顺序与 backlash_joint_names 的关节顺序一一对应。
        self._backlash_actuator_positions = [
            i for i in range(len(self.actuator_names)) if i not in self.backlash_idx_to_add
        ]

    def align_backlash_to_actuators(self, backlash_qpos: jax.Array) -> jax.Array:
        """把 backlash 关节 qpos（按关节顺序）对齐成执行器顺序、缺失处补 0 的向量。

        之前在 _get_obs 里对每个缺失位置循环调用 jp.insert，语义相同但
        预计算索引后只需一次 scatter，JIT 更省。
        """
        if not self._backlash_actuator_positions:
            return jp.zeros(self._mjx_model.nu)
        return jp.zeros(self._mjx_model.nu).at[jp.array(self._backlash_actuator_positions)].set(
            backlash_qpos
        )

    # 获取执行器关节的qpos地址
    def get_actuator_joints_qpos_addr(self) ->jax.Array:
        addr = jp.array([self._mj_model.jnt_qposadr[jid] for jid in self.actuator_joint_ids])
        return addr

    # 获取浮动基座的qpos
    def get_floating_base_qpos(self,data:jax.Array) -> jax.Array:
        return data[self._floating_base_qpos_addr:self._floating_base_qpos_addr+7]

    # 获取浮动基座的速度qvel
    def get_floating_base_qvel(self,data:jax.Array) -> jax.Array:
        return data[self._floating_base_qvel_addr:self._floating_base_qvel_addr+6]

    # 设置浮动基座的qpos
    def set_floating_base_qpos(self,new_qpos:jax.Array,qpos:jax.Array) -> jax.Array:
        return qpos.at[self._floating_base_qpos_addr:self._floating_base_qpos_addr+7].set(new_qpos)

    # 设置浮动基座的速度qvel
    def set_floating_base_qvel(self,new_qvel:jax.Array,qvel:jax.Array) -> jax.Array:
        return qvel.at[self._floating_base_qvel_addr:self._floating_base_qvel_addr+6].set(new_qvel)

    # 获取所有执行器关节和浮动基座的qpos地址，不含回差
    def exclude_backlash_joints_addr(self) -> jax.Array:
        addr = jp.array([self._mj_model.jnt_qposadr[jid] for jid in self.all_joint_no_backlash_ids])
        return addr

    # 获取所有关节的qpos地址
    def get_all_joints_addr(self) -> jax.Array:
        addr = jp.array([self._mj_model.jnt_qposadr[jid] for jid in self.all_joint_ids])
        return addr

    # 取出所有执行器关节的角度
    def get_actuator_joints_qpos(self,data:jax.Array) -> jax.Array:
        return data[self.get_actuator_joints_qpos_addr()]

    # 设置执行器关节的角度
    def set_actuator_joints_qpos(self,new_qpos:jax.Array,qpos:jax.Array)->jax.Array:
        return qpos.at[self.get_actuator_joints_qpos_addr()].set(new_qpos)

    # 取出所有backlash关节的 qpos
    def get_actuator_backlash_qpos(self,data:jax.Array) -> jax.Array:
        if self.backlash_joint_qpos_addr == []:
            return jp.array([])
        return data[jp.array(self.backlash_joint_qpos_addr)]

    # # 取出所有执行器关节的速度
    def get_actuator_joints_qvel(self,data:jax.Array) -> jax.Array:
        return data[self.actuator_qvel_addr]

    # 获取重力向量
    def get_gravity(self,data:mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(self.mj_model,data,constants.GRAVITY_SENSOR)

    # 世界坐标系下的线速度
    def get_global_linvel(self,data:mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(self.mj_model,data,constants.GLOBAL_LINVEL_SENSOR)

    # 世界坐标系下的角速度
    def get_global_angvel(self,data:mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(self.mj_model,data,constants.GLOBAL_ANGVEL_SENSOR)

    # 获取本地线速度
    def get_local_linvel(self,data:mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(self.mj_model,data,constants.LOCAL_LINVEL_SENSOR)

    # 获取加速度计数据
    def get_accelerometer(self,data:mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(self.mj_model,data,constants.ACCELEROMETER_SENSOR)

    # 获取陀螺仪数据
    def get_gyro(self,data:mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(self.mj_model,data,constants.GYRO_SENSOR)

    # 获取双脚在世界坐标系中的位置
    def get_feet_pos(self,data:mjx.Data) -> jax.Array:
        return jp.vstack([
            mjx_env.get_sensor_data(self.mj_model,data,site_name) for site_name in constants.FEET_POS_SENSOR
        ])

    # 根据关节名称获取关节id
    def get_joint_id_from_name(self,name:str) -> int:
        return mujoco.mj_name2id(self._mj_model,mujoco.mjtObj.mjOBJ_JOINT,name)

    # 根据关节名称获取关节的qpos地址
    def get_joint_addr_from_name(self,name:str) -> int:
        # 注意：qposadr 对单个关节返回 shape (1,) 的数组，必须取 [0] 得到标量，
        # 否则地址数组是 (n,1)，data[addr] 会取出 (n,1) 导致广播错误
        return int(self._mj_model.joint(name).qposadr[0])

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self)-> int:
        return self._mjx_model.nu

    @property
    def mj_model(self) ->mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model



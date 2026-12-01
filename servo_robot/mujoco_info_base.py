"""
================================================================================
  mujoco_infer_base.py — MuJoCo CPU 推理基类
================================================================================

本文件定义了 MJInferBase 类，用于在 CPU 上用 MuJoCo 仿真器做推理（不依赖 JAX）。

与 base.py 的关系：
  - base.py        → 训练用，基于 JAX/MJX，支持 GPU 并行
  - mujoco_infer_base.py → 推理用，基于 numpy/MuJoCo，单环境 CPU 运行

两者结构几乎一样（关节切片、传感器读取），但底层不同：
  - base.py        用 jax.numpy (jp)
  - mujoco_infer_base.py 用 numpy (np)

使用场景：
  训练完成后，用 ONNX 模型 + MJInferBase 在 MuJoCo 可视化器中观察机器人行为，
  或部署到真机控制器。

================================================================================
"""

# ===== 导入 =====
# mujoco: MuJoCo 物理仿真器（CPU 版，不需要 JAX）
import mujoco
# numpy: 数值计算库（替代 JAX 的 jax.numpy）
import numpy as np
# epath: 路径工具库
from etils import epath

try:  # 包方式运行（python -m servo_robot.mujoco_infer）
    from . import constants
    from . import env_base
except ImportError:  # 脚本方式运行（uv run servo_robot/mujoco_infer.py）
    # constants: 关节/传感器/XML 路径等常量（必须与训练时一致）
    import constants
    # base: 训练基类（这里只用它的 get_assets 函数获取资源文件）
    import env_base


class MJInferBase:
    """
    MuJoCo CPU 推理基类。

    提供：
      1. 加载 MuJoCo 模型（XML + 资源）
      2. 关节切片工具（与 base.py 功能一致，但用 numpy）
      3. 传感器读取（陀螺仪、加速度计、重力等）
      4. 接触检测

    子类 MjInfer（mujoco_infer.py）继承本类，添加：
      - ONNX 策略推理
      - 观测组装
      - 键盘控制
      - 可视化循环
    """

    def __init__(self, model_path):
        """
        初始化推理基类。

        参数:
          model_path (str): MuJoCo XML 场景文件路径
                            （如 "playground/open_duck_mini_v2/xmls/scene_flat_terrain.xml"）
        """

        # ===== 1. 加载 MuJoCo 模型 =====
        # 与 base.py 的加载方式相同：
        #   - 读取 XML 文件内容为字符串
        #   - 用 base.get_assets() 获取所有资源文件（.stl 等）的字典
        #   - from_xml_string 加载模型
        self.model = mujoco.MjModel.from_xml_string(
            epath.Path(model_path).read_text(), assets=env_base.get_assets()
        )
        print(model_path)

        # ===== 2. 仿真参数 =====
        # sim_dt: 物理仿真步长 = 0.002 秒（2ms），对应 500Hz
        self.sim_dt = 0.002
        # decimation: 控制频率 = 仿真频率 / decimation = 500 / 10 = 50Hz
        # 即每 10 个物理步执行一次策略推理
        self.decimation = 10
        # 设置 MuJoCo 的仿真步长
        self.model.opt.timestep = self.sim_dt

        # ===== 3. 创建仿真数据对象 =====
        # MjData 存储当前时刻的所有物理状态（qpos, qvel, sensordata 等）
        self.data = mujoco.MjData(self.model)
        # 预先执行一步物理仿真，初始化内部状态（如传感器数据）
        mujoco.mj_step(self.model, self.data)

        # ===== 4. 基本数量 =====
        # nu: 执行器数量（真实电机数，如 10 个）
        self.num_dofs = self.model.nu

        # ===== 5. 识别浮动基座 =====
        # 遍历所有关节，找出 type==0（自由关节）的那个，即浮动基座
        # jnt_type: 0=free(浮动), 1=ball(球), 2=slide(滑动), 3=hinge(铰链)
        self.floating_base_name = [
            self.model.jnt(k).name
            for k in range(0, self.model.njnt)
            if self.model.jnt(k).type == 0
        ][
            0
        ]  # assuming only one floating object!  # 假设只有一个浮动基座

        # ===== 6. 收集执行器名称 =====
        # actuator_names: 所有执行器（电机）的名字列表
        self.actuator_names = [
            self.model.actuator(k).name for k in range(0, self.model.nu)
        ]  # will be useful to get only the actuators we care about

        # ===== 7. 收集所有关节名称 =====
        # joint_names: 所有关节（包括浮动基座、执行器关节、回差关节）
        self.joint_names = [  # njnt = all joints (including floating base, actuators and backlash joints)
            self.model.jnt(k).name for k in range(0, self.model.njnt)
        ]  # all the joint (including the backlash joints)

        # ===== 8. 识别回差关节 =====
        # 回差关节 = 不在执行器列表 且 不在浮动基座的关节
        self.backlash_joint_names = [
            j
            for j in self.joint_names
            if j != self.floating_base_name and j not in self.actuator_names
        ]  # 只包含虚拟回差关节（精确排除浮动基座，排除执行器关节）

        # ===== 9. 获取所有关节的 ID =====
        self.all_joint_ids = [self.get_joint_id_from_name(n) for n in self.joint_names]
        # 获取所有关节在 qpos 中的地址
        self.all_joint_qpos_addr = [
            self.get_joint_addr_from_name(n) for n in self.joint_names
        ]

        # ===== 10. 执行器关节的 ID 和地址 =====
        self.actuator_joint_ids = [
            self.get_joint_id_from_name(n) for n in self.actuator_names
        ]
        self.actuator_joint_qpos_addr = [
            self.get_joint_addr_from_name(n) for n in self.actuator_names
        ]

        # ===== 11. 回差关节的 ID 和地址 =====
        self.backlash_joint_ids = [
            self.get_joint_id_from_name(n) for n in self.backlash_joint_names
        ]
        self.backlash_joint_qpos_addr = [
            self.get_joint_addr_from_name(n) for n in self.backlash_joint_names
        ]

        # ===== 12. qvel 地址数组 =====
        # all_qvel_addr: 所有关节在 qvel 中的起始地址（用于切片取速度）
        self.all_qvel_addr = np.array(
            [self.model.jnt_dofadr[jad] for jad in self.all_joint_ids]
        )
        # actuator_qvel_addr: 执行器关节在 qvel 中的地址
        self.actuator_qvel_addr = np.array(
            [self.model.jnt_dofadr[jad] for jad in self.actuator_joint_ids]
        )

        # ===== 13. 执行器名称 → ID 的字典（方便按名字查） =====
        self.actuator_joint_dict = {
            n: self.get_joint_id_from_name(n) for n in self.actuator_names
        }

        # ===== 14. 浮动基座的地址 =====
        # jnt_type == 0 找出浮动基座，然后取其 qpos 地址
        # 浮动基座 qpos 占 7 位（xyz + 四元数）
        self._floating_base_qpos_addr = self.model.jnt_qposadr[
            np.where(self.model.jnt_type == 0)
        ][
            0
        ]  # Assuming there is only one floating base! the jnt_type==0 is a floating joint. 3 is a hinge

        # 浮动基座 qvel 占 6 位（线速度 + 角速度）
        self._floating_base_qvel_addr = self.model.jnt_dofadr[
            np.where(self.model.jnt_type == 0)
        ][
            0
        ]  # Assuming there is only one floating base! the jnt_type==0 is a floating joint. 3 is a hinge

        # 浮动基座的关节 ID
        self._floating_base_id = self.model.joint(self.floating_base_name).id

        # ===== 15. 构造"不含回差关节"的关节 ID 列表 =====
        # = 执行器驱动的关节 + 浮动基座（与训练端 env_base 的逻辑保持一致）
        # 注意：这里保存的是"关节 ID"（jnt id），不是 qpos 地址——
        # 两种概念不能混用；需要 qpos 地址时用 exclude_backlash_joints_addr()
        # 按 jnt_qposadr 逐个换算（见下方切片工具）。
        all_idx = self.actuator_joint_ids + [self._floating_base_id]
        all_idx.sort()  # 按 ID 从小到大排序

        self.all_joint_no_backlash_ids = all_idx

        # ===== 15b. 执行器顺序断言 =====
        # 推理端 XML 的执行器顺序必须与训练端 constants.JOINTS_ORDER 完全一致：
        # 两个模型即使都有 12 个执行器，只要顺序不同，ONNX 输出就会控制
        # 错误的关节（且不会报错）。训练端在 env_base 里已有同样断言。
        assert self.actuator_names == constants.JOINTS_ORDER, (
            f"推理模型执行器顺序与训练模型不一致: {self.actuator_names}"
        )

        # ===== 16. 传感器 ID 和地址 =====
        # 注意：传感器名字必须与 XML 完全一致（XML 里都带 "sensor_" 前缀）。
        # 之前用 "gyro"/"accelerometer" 查不到（mj_name2id 返回 -1），
        # 而 sensor_adr[-1] 会静默取到最后一个传感器的地址，导致观测全是错的数据。
        def _sensor_addr(name: str) -> int:
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sid < 0:
                raise ValueError(
                    f"模型中找不到传感器 '{name}'，请检查 XML 与 constants.py 是否一致"
                )
            return int(self.model.sensor_adr[sid])

        # 陀螺仪（角速度传感器，机器人坐标系）
        self.gyro_addr = _sensor_addr(constants.GYRO_SENSOR)
        self.gyro_dimensions = 3

        # 加速度计
        self.accelerometer_addr = _sensor_addr(constants.ACCELEROMETER_SENSOR)
        self.accelerometer_dimensions = 3

        # 局部线速度传感器（velocimeter）
        self.linvel_addr = _sensor_addr(constants.LOCAL_LINVEL_SENSOR)
        self.linvel_dimensions = 3

        # 姿态传感器（upvector：机器人 z 轴在世界系的方向，站立时 z ≈ +1）
        self.gravity_addr = _sensor_addr(constants.GRAVITY_SENSOR)
        self.gravity_dimensions = 3

        # IMU site 的 ID
        self.imu_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, constants.IMU_NAME
        )

        # 地面 / 脚底 geom（接触检测必须用 geom，不能按 body 名 "floor" 查：
        # 地板 geom 挂在 world body 上，并不存在名为 "floor" 的 body）
        self.floor_geom_id = self.model.geom(constants.FLOOR_GEOM_NAME).id
        self.feet_geom_ids = np.array(
            [self.model.geom(n).id for n in constants.FEET_GEOMS]
        )

        # ===== 17. 默认姿态（constants，原 XML home 关键帧迁出）=====
        # 默认姿态统一由 constants.py 定义，与训练端（env_main._build_init_qpos）
        # 保持同一事实来源；home_qpos 按当前模型组装（自动适配有无回差）
        self.home_qpos = self._build_home_qpos()
        # init_pos: 所有关节的初始角度（不含浮动基座）
        self.init_pos = np.array(self.get_all_joints_qpos(self.home_qpos))
        # default_actuator: 默认的执行器控制信号（站立姿态）
        self.default_actuator = np.array(constants.DEFAULT_ACTUATOR)
        # motor_targets: 当前电机目标位置（初始 = 默认值）
        self.motor_targets = self.default_actuator.copy()
        # prev_motor_targets: 上一步的电机目标（用于电机转速限制）
        self.prev_motor_targets = self.default_actuator.copy()

        # ===== 18. 初始化仿真状态 =====
        self.reset_state()

    def _build_home_qpos(self) -> np.ndarray:
        """按当前模型组装默认姿态 qpos（与训练端 env_main._build_init_qpos 等价）。"""
        qpos = np.zeros(self.model.nq)
        base = self.model.joint(constants.FLOATING_BASE_NAME)
        base_addr = int(base.qposadr[0])
        qpos[base_addr: base_addr + 3] = constants.INIT_BASE_POS
        qpos[base_addr + 3: base_addr + 7] = constants.INIT_BASE_QUAT
        for i, name in enumerate(constants.JOINTS_ORDER):
            adr = int(self.model.joint(name).qposadr[0])
            qpos[adr] = constants.DEFAULT_ACTUATOR[i]
            try:
                bl_adr = int(self.model.joint(name + "_backlash").qposadr[0])
            except KeyError:  # 无回差模型中没有 <名>_backlash 关节
                continue
            qpos[bl_adr] = constants.DEFAULT_BACKLASH[i]
        return qpos

    def reset_state(self):
        """把仿真状态重置到默认姿态（constants 定义，速度清零）。"""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_qpos
        self.data.ctrl[:] = self.default_actuator
        self.motor_targets = self.default_actuator.copy()
        self.prev_motor_targets = self.default_actuator.copy()
        # 前向计算一次，保证 sensordata / 接触信息是最新的
        mujoco.mj_forward(self.model, self.data)

    # ===== 名称 → ID 的查询工具 =====

    def get_actuator_id_from_name(self, name: str) -> int:
        """Return the id of a specified actuator"""
        # 按名字查执行器 ID
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

    def get_joint_id_from_name(self, name: str) -> int:
        """Return the id of a specified joint"""
        # 按名字查关节 ID
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)

    def get_joint_addr_from_name(self, name: str) -> int:
        """Return the address of a specified joint"""
        # 按名字查关节在 qpos 中的地址
        # 注意：model.joint(name).qposadr 返回的是 shape (1,) 的数组，
        # 必须取标量，否则地址数组会变成 (n,1)，data[addr] 取出来就是二维数组
        jnt_id = self.get_joint_id_from_name(name)
        return int(np.asarray(self.model.jnt_qposadr).reshape(-1)[jnt_id])

    def get_dof_id_from_name(self, name: str) -> int:
        """Return the id of a specified dof"""
        # 按名字查自由度 ID
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_DOF, name)

    def get_actuator_joint_qpos_from_name(
        self, data: np.ndarray, name: str
    ) -> np.ndarray:
        """Return the qpos of a given actual joint"""
        # 按名字查某个执行器关节的当前角度
        addr = self.model.jnt_qposadr[self.actuator_joint_dict[name]]
        return data[addr]

    # ===== 地址数组查询 =====

    def get_actuator_joints_addr(self) -> np.ndarray:
        """Return the all the idx of actual joints"""
        # 返回所有执行器关节在 qpos 中的地址数组
        addr = np.array(
            [self.model.jnt_qposadr[idx] for idx in self.actuator_joint_ids]
        )
        return addr

    # ===== 浮动基座切片工具 =====

    def get_floating_base_qpos(self, data: np.ndarray) -> np.ndarray:
        # 取出浮动基座的位置（7 维：xyz + 四元数）
        return data[
            self._floating_base_qpos_addr : self._floating_base_qpos_addr + 7
        ]

    def get_floating_base_qvel(self, data: np.ndarray) -> np.ndarray:
        # 取出浮动基座的速度（6 维：线速度 + 角速度）
        return data[self._floating_base_qvel_addr : self._floating_base_qvel_addr + 6]

    def set_floating_base_qpos(
        self, new_qpos: np.ndarray, qpos: np.ndarray
    ) -> np.ndarray:
        # 设置浮动基座的位置
        qpos[self._floating_base_qpos_addr : self._floating_base_qpos_addr + 7] = (
            new_qpos
        )
        return qpos

    def set_floating_base_qvel(
        self, new_qvel: np.ndarray, qvel: np.ndarray
    ) -> np.ndarray:
        # 设置浮动基座的速度
        qvel[self._floating_base_qvel_addr : self._floating_base_qvel_addr + 6] = (
            new_qvel
        )
        return qvel

    # ===== 关节切片工具 =====

    def exclude_backlash_joints_addr(self) -> np.ndarray:
        """Return the all the idx of actual joints and floating base"""
        # 返回"不含回差关节"的所有关节地址（浮动基座 + 执行器）
        addr = np.array(
            [self.model.jnt_qposadr[idx] for idx in self.all_joint_no_backlash_ids]
        )
        return addr

    def get_all_joints_addr(self) -> np.ndarray:
        """Return the all the idx of all joints"""
        # 返回所有关节（含回差）的地址
        addr = np.array([self.model.jnt_qposadr[idx] for idx in self.all_joint_ids])
        return addr

    def get_actuator_joints_qpos(self, data: np.ndarray) -> np.ndarray:
        """Return the all the qpos of actual joints"""
        # 用高级索引一次性取出所有执行器关节的角度
        return data[self.get_actuator_joints_addr()]

    def set_actuator_joints_qpos(
        self, new_qpos: np.ndarray, qpos: np.ndarray
    ) -> np.ndarray:
        """Set the qpos only for the actual joints (omit the backlash joint)"""
        # 设置执行器关节的角度（不影响回差关节）
        qpos[self.get_actuator_joints_addr()] = new_qpos
        return qpos

    def get_actuator_joints_qvel(self, data: np.ndarray) -> np.ndarray:
        """Return the all the qvel of actual joints"""
        # 取出所有执行器关节的速度
        return data[self.actuator_qvel_addr]

    def set_actuator_joints_qvel(
        self, new_qvel: np.ndarray, qvel: np.ndarray
    ) -> np.ndarray:
        """Set the qvel only for the actual joints (omit the backlash joint)"""
        # 设置执行器关节的速度
        qvel[self.actuator_qvel_addr] = new_qvel
        return qvel

    def get_all_joints_qpos(self, data: np.ndarray) -> np.ndarray:
        """Return the all the qpos of all joints"""
        # 取出所有关节的角度（含回差）
        return data[self.get_all_joints_addr()]

    def get_all_joints_qvel(self, data: np.ndarray) -> np.ndarray:
        """Return the all the qvel of all joints"""
        # 取出所有关节的速度（含回差）
        return data[self.all_qvel_addr]

    def get_joints_nobacklash_qpos(self, data: np.ndarray) -> np.ndarray:
        """Return the all the qpos of actual joints with the floating base"""
        # 取出"不含回差关节"的所有关节角度（浮动基座 + 执行器）
        return data[self.exclude_backlash_joints_addr()]

    def set_complete_qpos_from_joints(
        self, no_backlash_qpos: np.ndarray, full_qpos: np.ndarray
    ) -> np.ndarray:
        """In the case of backlash joints, we want to ignore them (remove them) but we still need to set the complete state incuding them"""
        # 把"不含回差"的关节角度写回完整 qpos（回差部分保持不变）
        full_qpos[self.exclude_backlash_joints_addr()] = no_backlash_qpos
        return np.array(full_qpos)

    # ===== 传感器读取 =====

    def get_sensor(self, data, name, dimensions):
        # 通用传感器读取：按名字和维度从 sensordata 中切片
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            raise ValueError(f"模型中找不到传感器 '{name}'")
        addr = int(self.model.sensor_adr[sid])
        return data.sensordata[addr : addr + dimensions]

    def get_gyro(self, data):
        # 陀螺仪：3 维角速度
        return data.sensordata[self.gyro_addr : self.gyro_addr + self.gyro_dimensions]

    def get_accelerometer(self, data):
        # 加速度计：3 维线加速度
        return data.sensordata[
            self.accelerometer_addr : self.accelerometer_addr
            + self.accelerometer_dimensions
        ]

    def get_linvel(self, data):
        # 局部线速度（velocimeter，无需再叠加一次采样）
        return data.sensordata[
            self.linvel_addr : self.linvel_addr + self.linvel_dimensions
        ]

    def get_gravity(self, data):
        # 姿态（upvector 传感器：机身 z 轴在世界系的方向，framezaxis）
        # 正常站立时 z 分量 = +1，摔倒倒立时 z 分量 = -1
        return data.sensordata[
            self.gravity_addr : self.gravity_addr + self.gravity_dimensions
        ]

    def get_body_frame_gravity(self, data):
        """世界系重力向量转到机身坐标系（与训练 _get_obs 的计算完全一致）。

        训练端: data.site_xmat[site].T @ [0,0,-1]（mjx 的 site_xmat 是 3x3）。
        注意与 get_gravity（sensor_upvector / framezaxis = 机身 z 轴在世界系）
        不是同一个向量：前者是机身系下的重力方向 [0,0,-1]（直立时），
        用于观测；后者用于摔倒检测。
        """
        # MuJoCo CPU 的 site_xmat 是 (nsite, 9)，需 reshape 成 3x3
        xmat = np.asarray(data.site_xmat[self.imu_site_id]).reshape(3, 3)
        return xmat.T @ np.array([0.0, 0.0, -1.0])

    # ===== 接触检测 =====

    def check_geom_contact(self, data, geom_id1: int, geom_id2: int) -> bool:
        """检查两个 geom 之间当前是否有接触（与训练时 geoms_colliding 语义一致）。"""
        for i in range(data.ncon):
            contact = data.contact[i]
            if (contact.geom1 == geom_id1 and contact.geom2 == geom_id2) or (
                contact.geom1 == geom_id2 and contact.geom2 == geom_id1
            ):
                return True
        return False

    def check_contact(self, data, body1_name, body2_name) -> bool:
        """
        检查两个 body 之间是否有接触。

        注意：地板 geom 挂在 world body 上，不存在名为 "floor" 的 body；
        按 body 名查不到时返回 False（脚部接触请用 get_feet_contacts）。
        """
        body1_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, body1_name
        )
        body2_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, body2_name
        )
        if body1_id < 0 or body2_id < 0:
            return False

        for i in range(data.ncon):
            contact = data.contact[i]
            if (
                self.model.geom_bodyid[contact.geom1] == body1_id
                and self.model.geom_bodyid[contact.geom2] == body2_id
            ) or (
                self.model.geom_bodyid[contact.geom1] == body2_id
                and self.model.geom_bodyid[contact.geom2] == body1_id
            ):
                return True

        return False

    def get_feet_contacts(self, data):
        """
        检测两只脚是否接触地面（与训练时一致：脚底 geom vs 地面 geom）。

        返回:
          np.ndarray: shape (2,) 的 0/1 数组，顺序与 constants.FEET_GEOMS 一致
          （训练时的 obs 里 contact 是 jp.array([bool, bool])，拼接后是 0.0/1.0）
        """
        return np.array(
            [
                self.check_geom_contact(data, geom_id, self.floor_geom_id)
                for geom_id in self.feet_geom_ids
            ],
            dtype=np.float64,
        )

    # ===== 回差（backlash）关节处理 =====

    def get_joint_angles_with_backlash(self, qpos: np.ndarray) -> np.ndarray:
        """
        取执行器关节角度，并按训练时的做法叠加回差关节角度。

        训练时：joint_angles = qpos[actuators] + qpos[backlash]（缺失位置补 0）。
        不含回差关节的模型（scene.xml）直接返回执行器角度。
        """
        joint_angles = self.get_actuator_joints_qpos(qpos).astype(np.float64)
        if len(self.backlash_joint_names) == 0:
            return joint_angles

        backlash = qpos[self.backlash_joint_qpos_addr].astype(np.float64)
        # 与 env_base 中 backlash_idx_to_add 的逻辑保持一致：
        # 没有对应 "<actuator>_backlash" 关节的位置插入 0
        idx_to_add = [
            i
            for i, name in enumerate(self.actuator_names)
            if name + "_backlash" not in self.backlash_joint_names
        ]
        for i in idx_to_add:
            backlash = np.insert(backlash, i, 0.0)
        return joint_angles + backlash

"""
================================================================================
  env_main.py — 统一业务环境
================================================================================

walking 和 standing 的差异（指令范围、奖励开关、噪声/延迟/推力）全部由
env_config.py 中各阶段配置表达，本环境不再区分任务类型：

  - 观测维度统一为 walking 版（state 中包含 motor_targets 项）。
  - sample_command / 指令重采样始终启用；站立阶段指令范围为 [0,0]，
    采样结果恒为零向量，行为与原 EnvStanding 等价。
  - 全部奖励项（含 orientation）每步都会计算，是否生效由
    reward_config.scales 的权重决定（0 = 关闭），对 JIT 无影响。

env_base.ServoRobotBaseEnv 为环境基类（模型加载、关节/执行器地址等通用设施）。
================================================================================
"""

from typing import Any, Dict, Optional, Union
from ml_collections import config_dict

try:  # 包方式运行（python -m servo_robot.main）
    from . import constants
    from .env_base import ServoRobotBaseEnv
    from .env_config import default_config
    from .rewards import (
        reward_tracking_lin_vel,
        reward_tracking_ang_vel,
        reward_feet_air_time,
        cost_torques,
        cost_action_rate,
        cost_stand_still,
        cost_joint_pos_limits,
        cost_feet_slip,
        cost_feet_height,
        cost_orientation,
        cost_ang_vel_xy,
        cost_lin_vel_z,
        cost_termination,
        reward_alive,
    )
except ImportError:  # 脚本方式运行（uv run servo_robot/main.py / mjpython ...）
    import constants
    from env_base import ServoRobotBaseEnv
    from env_config import default_config
    from rewards import (
        reward_tracking_lin_vel,
        reward_tracking_ang_vel,
        reward_feet_air_time,
        cost_torques,
        cost_action_rate,
        cost_stand_still,
        cost_joint_pos_limits,
        cost_feet_slip,
        cost_feet_height,
        cost_orientation,
        cost_ang_vel_xy,
        cost_lin_vel_z,
        cost_termination,
        reward_alive,
    )

import jax
import jax.numpy as jp
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import math
from mujoco_playground._src import mjx_env
from mujoco_playground._src.collision import geoms_colliding


class EnvMain(ServoRobotBaseEnv):
    def __init__(
            self,
            task: str = "scene_backlash",
            config: config_dict.ConfigDict = default_config(),
            config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        """初始化环境。

        参数:
            task: 任务名（如 "scene_backlash"），决定加载哪个 XML 模型
            config: 配置字典（来自 env_config.py 的各阶段配置函数）
            config_overrides: 可选的覆盖项，会合并到 config 中（用于实验时灵活调参）
        """
        super().__init__(
            xml_path=constants.task_to_xml(task).as_posix(),
            config=config,
            config_overrides=config_overrides,
        )
        self._post_init()

    def _post_init(self) -> None:
        """环境特有的初始化（在父类 __init__ 之后执行）。

        主要做三件事：
          1. 从 MuJoCo 模型中读取关键参数（默认姿态、关节限位、body/site/geom ID 等）
          2. 为观测噪声配置 per-joint 的噪声幅度
          3. 预计算脚部线速度传感器的 sensordata 地址
        """

        # ===== 读取默认姿态（constants，原 XML home 关键帧迁出）=====
        # 默认姿态统一由 constants.py 定义：INIT_BASE_POS/QUAT + DEFAULT_ACTUATOR
        # （+ DEFAULT_BACKLASH，仅含回差关节的模型使用）。
        # _default_actuator 只包含真实关节，不包含 floating base 和 backlash 关节
        self._init_q = self._build_init_qpos()
        self._default_actuator = jp.array(constants.DEFAULT_ACTUATOR)

        # ===== 踝关节前馈（ankle_feedforward）所需的索引预计算 =====
        # ankle: 前馈作用点（foot_pitch/foot_roll，残差叠加点）；
        # hip_knee: 前馈公式输入（hip_pitch/knee 的电机目标）
        _ji = constants.JOINTS_ORDER
        self._ankle_idx = jp.array([
            _ji.index(n) for n in ("left_foot_pitch", "left_foot_roll",
                                   "right_foot_pitch", "right_foot_roll")
        ])
        self._hip_knee_idx = jp.array([
            _ji.index(n) for n in ("left_hip_pitch", "left_knee",
                                   "right_hip_pitch", "right_knee")
        ])

        # ===== 计算软关节限位 =====
        # 只取执行器关节的限位（backlash 是被动关节，策略无法控制，不计入惩罚维度）
        self._lowers, self._uppers = self.mj_model.jnt_range[self.actuator_joint_ids].T
        # 软限位 = 在硬限位基础上向内收缩，留出安全余量
        #   c = 中心点 = (lower + upper) / 2
        #   r = 范围 = upper - lower
        #   soft_lower = c - 0.5 * r * factor  （factor=0.95 → 收缩 5%）
        #   soft_upper = c + 0.5 * r * factor
        c = (self._lowers + self._uppers) / 2
        r = self._uppers - self._lowers
        self._soft_lowers = c - 0.5 * r * self._config.soft_joint_pos_limit_factor
        self._soft_uppers = c + 0.5 * r * self._config.soft_joint_pos_limit_factor

        # ===== 基本数量与 ID 缓存 =====
        # 缓存这些 ID/数量是为了避免在 step/reset 中重复查找（性能优化）
        self._njoints = self._mj_model.njnt  # 关节总数
        self._actuators = self._mj_model.nu  # 执行器（电机）数量

        # 躯干 body 的 ID（用于读取躯干质量、质心等）
        self._torso_body_id = self._mj_model.body(constants.ROOT_BODY).id
        # 躯干子树总质量（包含所有连杆），用于动力学归一化等
        self._torso_mass = self._mj_model.body_subtreemass[self._torso_body_id]
        # IMU site 的 ID（用于读取陀螺仪、加速度计等传感器数据）
        self._site_id = self._mj_model.site(constants.IMU_NAME).id

        # 双脚 site 的 ID 数组（用于读取脚的位置、计算空气时间等）
        self._feet_site_id = np.array(
            [self._mj_model.site(name).id for name in constants.FEET_SITES]
        )
        # 地面 geom 的 ID（用于碰撞检测，判断脚是否着地）
        self._floor_geom_id = self._mj_model.geom(constants.FLOOR_GEOM_NAME).id
        # 双脚 geom 的 ID 数组（脚部碰撞几何体）
        self._feet_geom_id = np.array(
            [self._mj_model.geom(name).id for name in constants.FEET_GEOMS]
        )

        # ===== 脚部线速度传感器地址 =====
        # MuJoCo 的 sensordata 是一个扁平数组，每个传感器占用其中一段连续地址
        # 这里为每只脚的 "global_linvel" 传感器记录其地址范围 [adr, adr+dim)
        foot_linvel_sensor_adr = []
        for site in constants.FEET_GLOBAL_LINVEL_SENSOR:
            sensor_id = self._mj_model.sensor(f"{site}").id
            sensor_adr = self._mj_model.sensor_adr[sensor_id]  # 起始地址
            sensor_dim = self._mj_model.sensor_dim[sensor_id]  # 维度（通常为 3）
            foot_linvel_sensor_adr.append(
                list(range(sensor_adr, sensor_adr + sensor_dim))
            )
        self._foot_linvel_sensor_adr = jp.array(foot_linvel_sensor_adr)

        # ===== 为每个执行器配置 qpos 噪声幅度 =====
        # 思路：先建一个全 0 数组，再按关节类型（hip/knee/ankle/foot）填入对应噪声幅度
        qpos_noise_scale = np.zeros(self._actuators)

        hip_ids = [
            idx for idx, j in enumerate(constants.JOINTS_ORDER) if "_hip" in j
        ]
        knee_ids = [
            idx for idx, j in enumerate(constants.JOINTS_ORDER) if "_knee" in j
        ]
        ankle_ids = [
            idx for idx, j in enumerate(constants.JOINTS_ORDER) if "foot_pitch" in j
        ]
        foot_ids = [
            idx for idx, j in enumerate(constants.JOINTS_ORDER) if "foot_roll" in j
        ]

        qpos_noise_scale[hip_ids] = self._config.noise_config.scales.hip_pos
        qpos_noise_scale[knee_ids] = self._config.noise_config.scales.knee_pos
        qpos_noise_scale[ankle_ids] = self._config.noise_config.scales.ankle_pos
        qpos_noise_scale[foot_ids] = self._config.noise_config.scales.foot_pos
        # 最终保存为 JAX 数组，供 _get_obs 中加噪声时使用
        self._qpos_noise_scale = jp.array(qpos_noise_scale)

    def _build_init_qpos(self) -> jax.Array:
        """按当前模型组装默认姿态 qpos（原 XML home 关键帧的等价 Python 实现）。

        布局：浮动基座（constants.INIT_BASE_POS/QUAT）→ 各执行器关节
        （constants.DEFAULT_ACTUATOR，按 JOINTS_ORDER 顺序）→ 对应的
        backlash 关节（constants.DEFAULT_BACKLASH，模型中不存在则跳过）。
        与模型的 nq 无关地自动适配（无回差 nq=19 / 有回差 nq=31）。
        """
        qpos = jp.zeros(self._mj_model.nq)
        base = self._mj_model.joint(constants.FLOATING_BASE_NAME)
        base_addr = int(base.qposadr[0])
        qpos = qpos.at[base_addr: base_addr + 3].set(jp.array(constants.INIT_BASE_POS))
        qpos = qpos.at[base_addr + 3: base_addr + 7].set(
            jp.array(constants.INIT_BASE_QUAT)
        )
        for i, name in enumerate(constants.JOINTS_ORDER):
            adr = int(self._mj_model.joint(name).qposadr[0])
            qpos = qpos.at[adr].set(constants.DEFAULT_ACTUATOR[i])
            try:
                bl_adr = int(self._mj_model.joint(name + "_backlash").qposadr[0])
            except KeyError:  # 无回差模型中没有 <名>_backlash 关节
                continue
            qpos = qpos.at[bl_adr].set(constants.DEFAULT_BACKLASH[i])
        return qpos

    def reset(self, rng: jax.Array) -> mjx_env.State:
        """重置环境到一个随机初始状态。

        域随机化思想：每次 reset 都给机器人一个略有不同的初始条件，
        让策略学会从各种初始状态恢复，提高鲁棒性。

        参数:
            rng: JAX 随机数 key（用于可复现的随机初始化）

        返回:
            mjx_env.State: 初始状态，包含 data/obs/reward/done/metrics/info
        """
        # ===== 1. 初始化 qpos 和 qvel =====
        qpos = self._init_q  # the complete qpos
        qvel = jp.zeros(self.mjx_model.nv)

        # ===== 2. 给 floating base 的位置和朝向加随机扰动 =====
        # x、y 位置扰动幅度由 init_base_xy_noise 控制（课程化：
        # 站立/学步阶段为 0，后期逐步扩大），偏航角加 ±init_yaw_noise 扰动
        rng, key = jax.random.split(rng)
        dxy = jax.random.uniform(
            key, (2,),
            minval=-self._config.init_base_xy_noise,
            maxval=self._config.init_base_xy_noise,
        )

        # 取出 floating base 的 qpos（7 维：x, y, z, qx, qy, qz, qw）
        base_qpos = self.get_floating_base_qpos(qpos)
        # 把 x、y 位置加上扰动（z 不变，保持初始高度）
        base_qpos = base_qpos.at[0:2].set(
            qpos[self._floating_base_qpos_addr: self._floating_base_qpos_addr + 2]
            + dxy
        )  # x y noise

        # 随机偏航角（绕 z 轴）：课程化范围由 init_yaw_noise 控制，
        # 站立/学步前期为 0（固定朝向），后期逐步扩大
        rng, key = jax.random.split(rng)
        yaw = jax.random.uniform(
            key, (1,),
            minval=-self._config.init_yaw_noise,
            maxval=self._config.init_yaw_noise,
        )
        # 把偏航角转成四元数（绕 [0,0,1] 轴旋转 yaw 弧度）
        quat = math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)
        # 与原始四元数相乘，得到新的朝向（四元数乘法表示旋转的复合）
        new_quat = math.quat_mul(
            qpos[self._floating_base_qpos_addr + 3: self._floating_base_qpos_addr + 7],
            quat,
        )  # yaw noise

        # 随机 roll/pitch 扰动：yaw 扰动只能检验任意朝向下的行走，
        # roll/pitch 扰动才真正检验机器人从倾斜姿态恢复平衡的能力。
        # 幅度由 init_base_roll_pitch_noise 控制（rad），站立/学步前期为 0。
        rng, key = jax.random.split(rng)
        roll_pitch = jax.random.uniform(
            key, (2,),
            minval=-self._config.init_base_roll_pitch_noise,
            maxval=self._config.init_base_roll_pitch_noise,
        )
        quat_roll = math.axis_angle_to_quat(jp.array([1.0, 0.0, 0.0]), roll_pitch[0:1])
        quat_pitch = math.axis_angle_to_quat(jp.array([0.0, 1.0, 0.0]), roll_pitch[1:2])
        new_quat = math.quat_mul(math.quat_mul(new_quat, quat_roll), quat_pitch)

        # 把新四元数写回 base_qpos 的 [3:7] 位置（qx, qy, qz, qw）
        base_qpos = base_qpos.at[3:7].set(new_quat)

        # 把修改后的 base_qpos 写回完整 qpos
        qpos = self.set_floating_base_qpos(base_qpos, qpos)

        # ===== 3. 给关节角度加随机扰动 =====
        # 加性扰动 ±init_joint_noise：小范围扰动保证初始姿态接近 home、脚底基本贴地
        rng, key = jax.random.split(rng)

        # add noise to actual joints (excluding floating base and backlash)
        qpos_j = self.get_actuator_joints_qpos(qpos) + jax.random.uniform(
            key, (self._actuators,),
            minval=-self._config.init_joint_noise,
            maxval=self._config.init_joint_noise,
        )
        qpos = self.set_actuator_joints_qpos(qpos_j, qpos)

        # ===== 4. 给 floating base 速度加随机扰动 =====
        # 6 维速度（vx, vy, vz, wx, wy, wz）加 ±init_base_vel_noise 的扰动；
        # 站立/学步前期该值为 0（完全静止的初始状态）
        rng, key = jax.random.split(rng)
        init_vel_noise = self._config.init_base_vel_noise
        qvel = self.set_floating_base_qvel(
            jax.random.uniform(
                key, (6,), minval=-init_vel_noise, maxval=init_vel_noise
            ),
            qvel,
        )

        # ===== 5. 用初始化后的 qpos/qvel 创建 mjx.Data =====
        # ctrl: 初始控制输入（用当前关节角度作为电机目标，让机器人从当前姿态开始保持）
        ctrl = self.get_actuator_joints_qpos(qpos)
        data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=ctrl)

        # ===== 6. 采样初始指令 =====
        # 站立阶段指令范围为 [0,0]，采样结果恒为零向量
        rng, cmd_rng = jax.random.split(rng)
        cmd = self.sample_command(cmd_rng)

        # ===== 7. 采样随机推力间隔 =====
        rng, push_rng = jax.random.split(rng)
        push_interval = jax.random.uniform(
            push_rng,
            minval=self._config.push_config.interval_range[0],
            maxval=self._config.push_config.interval_range[1],
        )
        # 把秒数转换为环境步数（push_interval / dt）
        push_interval_steps = jp.round(push_interval / self.dt).astype(jp.int32)

        # ===== 8. 采样本回合的动作/IMU 固定延迟步数 =====
        # 每个 episode 随机采样一个固定延迟（[min, max] 闭区间），
        # 而不是每个控制周期重采样——这更接近真实的固定通信/采样延迟；
        # 后续如需模拟时序抖动，再在此基础上下扰动的版本可另行实验。
        rng, delay_rng = jax.random.split(rng)
        action_delay_idx = jax.random.randint(
            delay_rng,
            (1,),
            minval=self._config.noise_config.action_min_delay,
            maxval=self._config.noise_config.action_max_delay + 1,
        )
        rng, delay_rng = jax.random.split(rng)
        imu_delay_idx = jax.random.randint(
            delay_rng,
            (1,),
            minval=self._config.noise_config.imu_min_delay,
            maxval=self._config.noise_config.imu_max_delay + 1,
        )

        # ===== 9. 预填充 IMU 历史缓冲区 =====
        # 用本回合初始时刻的 IMU 测量值填满整个历史缓冲区。
        # 不能用零初始化：当延迟为 1~3 步时，初始观测可能读到零向量，
        # 而真实 IMU 不会在启动瞬间输出全零的重力方向。
        imu_max_delay = self._config.noise_config.imu_max_delay
        init_imu = jp.concatenate(
            [
                self.get_gyro(data),                                       # 3 角速度 ω (gyro)
                self.get_accelerometer(data),                              # 3 加速度计 a (含重力)
                data.site_xmat[self._site_id].T @ jp.array([0, 0, -1]),    # 3 机体下的重力方向向量
            ]
        )
        imu_history = jp.tile(init_imu, (imu_max_delay + 1,))

        # ===== 10. 构建初始 info 字典（环境内部状态，不直接喂给策略）=====
        info = {
            "rng": rng,                # 随机数 key（每个环境独立，保证可复现）
            "step": 0,                 # 距上次指令重采样的步数
            "command": cmd,            # 当前指令 [vx, vy, wz]
            "last_act": jp.zeros(self.mjx_model.nu),         # 上一步动作（用于 action_rate 代价）
            "last_last_act": jp.zeros(self.mjx_model.nu),    # 上上步动作
            "last_last_last_act": jp.zeros(self.mjx_model.nu), # 上上上步动作
            "motor_targets": ctrl,                           # 上一步的电机目标位置
                                                             # （与初始 ctrl 一致，
                                                             #  保证电机限速器在
                                                             #  第一步的差值约束
                                                             #  基于正确的上一目标）
            "feet_air_time": jp.zeros(2),                    # 每只脚的腾空时间累计
            "last_contact": jp.zeros(2, dtype=bool),         # 上一步脚是否着地
            "swing_peak": jp.zeros(2),                       # 每只脚摆动阶段的相对抬脚高度峰值
            # 每只脚最近一次触地时 site 的世界高度：作为相对抬脚高度的基准，
            # 使 swing_peak 表示"脚抬离地面多少"，而不是脚在世界系中的绝对高度
            "foot_ground_z": data.site_xpos[self._feet_site_id][..., -1],
            # Push related.（随机推力相关）
            "push": jp.array([0.0, 0.0]),                    # 上一次施加的推力向量
            "push_step": 0,                                  # 距离下次推力的步数计数
            "push_interval_steps": push_interval_steps,      # 推力间隔（步数）
            # History related.（延迟模拟相关）
            # action_history: 动作历史缓冲区，共 (max_delay+1) 行 × actuators，
            #   本回合延迟步数已在上面固定采样
            "action_history": jp.zeros(
                (self._config.noise_config.action_max_delay + 1) * self._actuators
            ),
            # 本回合固定的动作延迟步数（reshape 后的行索引）
            "action_delay_idx": action_delay_idx,
            # imu_history: IMU 历史缓冲区，共 (max_delay+1) 行 × 9，
            #   每行 = [gyro(3), accelerometer(3), gravity(3)]——三种 IMU 数据
            #   统一延迟，保证策略收到的是"同一个时刻的完整 IMU 数据包"，
            #   而不是当前 gyro + 几步前的 gravity 的混合体。
            #   已用初始时刻测量值预填充（见上面第 9 步）。
            "imu_history": imu_history,
            # 本回合固定的 IMU 延迟步数（reshape 后的行索引）
            "imu_delay_idx": imu_delay_idx,
        }

        # ===== 11. 构建初始 metrics 字典（用于记录各项奖励/代价的累积值）=====
        metrics = {}
        # 遍历 reward_config.scales，为非零项创建对应的累积器
        for k, v in self._config.reward_config.scales.items():
            if v != 0:
                if v > 0:
                    # 正权重 → 奖励项，记录到 reward/{name}
                    metrics[f"reward/{k}"] = jp.zeros(())
                else:
                    # 负权重 → 代价项，记录到 cost/{name}（取正值存储）
                    metrics[f"cost/{k}"] = jp.zeros(())
        metrics["swing_peak"] = jp.zeros(())

        # ===== 12. 检测初始脚部接触状态，生成初始观测 =====
        contact = jp.array(
            [
                geoms_colliding(data, geom_id, self._floor_geom_id)
                for geom_id in self._feet_geom_id
            ]
        )
        obs = self._get_obs(data, info, contact)
        reward, done = jp.zeros(2)
        # 返回完整的初始 State 对象
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        """执行一个环境步（控制周期）。

        主要流程：
          1. 分裂随机数 key
          2. 处理动作延迟（从历史中随机取一个旧动作）
          3. 随机推力扰动
          4. 计算电机目标位置（含电机转速限制）
          5. 物理仿真步进
          6. 接触检测、空气时间统计
          7. 终止判断与奖励计算
          8. 滚动动作历史（与部署端观测时序对齐）
          9. 指令重采样
          10. 计算观测，更新 info/metrics，返回新 state

        参数:
            state: 当前环境状态
            action: 策略输出的动作（形状 (nu,)，乘 action_scale 后再加到默认姿态）

        返回:
            新的 mjx_env.State
        """

        # ===== 1. 分裂随机数 key（供推力方向 / 推力大小使用）=====
        # 注意：动作/IMU 延迟步数已改为每个 episode 固定采样（见 reset），
        # 此处不再每步重采样延迟
        state.info["rng"], push1_rng, push2_rng = jax.random.split(
            state.info["rng"], 3
        )

        # ===== 2. 处理动作延迟（模拟真实系统的控制延迟）=====
        # 把每一步的动作都存到 history 里，然后随机取一个历史动作作为"实际执行"的动作
        # 这样策略"以为自己控制了机器人"，但实际执行的是几步前的旧指令
        action_history = (
            jp.roll(state.info["action_history"], self._actuators)
            .at[: self._actuators]
            .set(action)
        )
        state.info["action_history"] = action_history
        # 使用本回合固定的延迟步数（reset 时采样，见 info["action_delay_idx"]）
        action_w_delay = action_history.reshape((-1, self._actuators))[
            state.info["action_delay_idx"][0]
        ]  # action with delay

        # ===== 3. 随机推力扰动（域随机化：训练时定期推机器人）=====
        # push_theta: 推力方向角度（0~2π）
        push_theta = jax.random.uniform(push1_rng, maxval=2 * jp.pi)
        # push_magnitude: 推力大小（速度增量，在配置的 [min, max] 区间内）
        push_magnitude = jax.random.uniform(
            push2_rng,
            minval=self._config.push_config.magnitude_range[0],
            maxval=self._config.push_config.magnitude_range[1],
        )
        # 推力向量 = magnitude * [cos(theta), sin(theta)]
        push = jp.array([jp.cos(push_theta), jp.sin(push_theta)])
        # 判断本步是否到了推力时刻：(push_step + 1) % interval == 0 → True（施加推力）
        push *= (
            jp.mod(state.info["push_step"] + 1, state.info["push_interval_steps"]) == 0
        )
        # 如果配置里 enable=False，则永远不推
        push *= self._config.push_config.enable

        # 把推力加到 floating base 的 x、y 线速度上（瞬间改变速度，模拟被推了一下）
        qvel = state.data.qvel
        qvel = qvel.at[
            self._floating_base_qvel_addr: self._floating_base_qvel_addr + 2
        ].set(
            push * push_magnitude
            + qvel[self._floating_base_qvel_addr: self._floating_base_qvel_addr + 2]
        )  # floating base x,y
        data = state.data.replace(qvel=qvel)
        state = state.replace(data=data)

        # ===== 4. 计算电机目标位置 =====
        # 公式: motor_target = default_actuator + action * action_scale
        motor_targets = (
            self._default_actuator + action_w_delay * self._config.action_scale
        )

        # ===== 4.5 踝关节前馈：脚底放平补偿（可选，ankle_feedforward 开关）=====
        # 运动学实测标定的补偿规则（在"腿竖直向下"的站立构型下精确，残差 0.005°；
        # body 倾斜角由 IMU upvector 提取：body_pitch=atan2(u_x,u_z)，
        # body_roll=atan2(-u_y,u_z)，站立标定 u=(sinψ,-sinφ,cosψ)）：
        #   foot_pitch_左 = knee_左 - hip_pitch_左 - body_pitch
        #   foot_pitch_右 = knee_右 - hip_pitch_右 + body_pitch
        #   foot_roll_两侧 = -body_roll
        # 超出关节软限位时钳制到限位。策略动作仍以残差形式叠加（前馈 + 动作偏移），
        # 保留踝关节的主动平衡调节能力，不是完全锁死。
        if self._config.ankle_feedforward:
            up = self.get_gravity(state.data)      # IMU upvector（世界系 3 维）
            body_pitch = jp.arctan2(up[0], up[2])
            body_roll = jp.arctan2(-up[1], up[2])
            hk = motor_targets[self._hip_knee_idx]  # [hp_L, knee_L, hp_R, knee_R]
            ff = jp.stack([
                hk[1] - hk[0] - body_pitch,         # left_foot_pitch
                -body_roll,                         # left_foot_roll
                hk[3] - hk[2] + body_pitch,         # right_foot_pitch
                -body_roll,                         # right_foot_roll
            ])
            residual = (
                motor_targets[self._ankle_idx]
                - self._default_actuator[self._ankle_idx]
            )
            motor_targets = motor_targets.at[self._ankle_idx].set(
                jp.clip(ff + residual,
                        self._soft_lowers[self._ankle_idx],
                        self._soft_uppers[self._ankle_idx])
            )

        # ===== 5. 电机转速限制（模拟真实电机的最大转速）=====
        # 本步的 motor_target 与上一步的差值不能超过 max_motor_velocity * dt
        if self._config.use_motor_speed_limits:
            prev_motor_targets = state.info["motor_targets"]
            motor_targets = jp.clip(
                motor_targets,
                prev_motor_targets
                - self._config.max_motor_velocity * self.dt,  # control dt
                prev_motor_targets
                + self._config.max_motor_velocity * self.dt,  # control dt
            )

        # ===== 6. 物理仿真步进 =====
        # mjx_env.step: 执行 n_substeps 次物理子步（sim_dt），把 motor_targets 作为控制输入
        data = mjx_env.step(self.mjx_model, state.data, motor_targets, self.n_substeps)

        # 保存本步的电机目标，供下一步做转速限制
        state.info["motor_targets"] = motor_targets

        # ===== 7. 接触检测与空气时间统计 =====
        # 检查每只脚是否与地面碰撞（着地）
        contact = jp.array(
            [
                geoms_colliding(data, geom_id, self._floor_geom_id)
                for geom_id in self._feet_geom_id
            ]
        )
        # contact_filt: 本步或上步接触 → 用于判断"刚刚着地"（first_contact）
        contact_filt = contact | state.info["last_contact"]
        # first_contact: 之前在空中（air_time > 0）且现在接触 → 脚刚落地的瞬间
        first_contact = (state.info["feet_air_time"] > 0.0) * contact_filt
        # 累加空气时间（每步加 dt）
        state.info["feet_air_time"] += self.dt
        # 记录摆动阶段的相对抬脚高度峰值（用于评估/奖励抬腿高度）
        p_f = data.site_xpos[self._feet_site_id]  # 脚 site 的世界坐标 (2, 3)
        p_fz = p_f[..., -1]                       # z 坐标（高度）
        # 触地时更新"触地基准高度"，摆动中的脚相对该基准计算离地高度，
        # 这样 swing_peak 是相对地面的抬脚高度（clearance），
        # 与 max_foot_height 的语义一致（脚 site 不一定在接触时 z=0）
        state.info["foot_ground_z"] = jp.where(
            contact, p_fz, state.info["foot_ground_z"]
        )
        foot_clearance = p_fz - state.info["foot_ground_z"]
        state.info["swing_peak"] = jp.maximum(state.info["swing_peak"], foot_clearance)

        # ===== 8. 终止判断与奖励 =====
        # 奖励先于动作历史滚动计算：action_rate 代价比较的是本步动作与
        # "上一步"动作（此刻 last_act 还没被覆盖）
        done = self._get_termination(data)

        rewards = self._get_reward(
            data, action, state.info, state.metrics, done, first_contact, contact
        )
        # 把每项奖励乘以对应的权重（来自 reward_config.scales；权重 0 = 关闭该项）
        rewards = {
            k: v * self._config.reward_config.scales[k] for k, v in rewards.items()
        }
        # 总奖励 = 各项加权和 × dt（按时间步长归一化），并 clip 避免数值爆炸。
        # 例外：termination 是"一次性事件惩罚"，不随 dt 缩放——若也乘 dt，
        # 20s 回合里摔一次实际只罚 weight×0.02（-10 → -0.2），威慑力几乎为零，
        # 会诱导策略"早点摔倒止损"（实测出现过回合长度越训越短）。
        reward = jp.clip(
            (sum(rewards.values()) - rewards["termination"]) * self.dt
            + rewards["termination"],
            -10000,
            10000.0,
        )

        # ===== 9. 滚动动作历史（必须放在 _get_obs 之前）=====
        # 这样本步动作会立刻出现在下一步观测里，与部署端
        # （先推理、循环末尾更新历史）的观测时序完全对齐
        state.info["last_last_last_act"] = state.info["last_last_act"]
        state.info["last_last_act"] = state.info["last_act"]
        state.info["last_act"] = action

        # ===== 10. 更新 info 计数与指令重采样（必须放在 _get_obs 之前）=====
        # 时序保证：重采样发生在本步末尾，本步返回给策略的 obs["state"]
        # 中的 command、下一步奖励使用的 command、info["command"] 三者一致——
        # 策略看到的指令就是它接下来被要求执行的指令。
        state.info["push"] = push                 # 记录本步推力（供观测/调试）
        state.info["step"] += 1                   # 距上次指令重采样的步数 +1
        state.info["push_step"] += 1              # 距离下次推力的计数 +1
        # 每隔 command_resample_interval 步重新采样一次指令；
        # 使用 >= 保证"interval=500 时恰好在第 500 步触发"（计数语义与配置一致）
        # 站立阶段指令范围为 [0,0]，重采样结果仍为零向量，无副作用
        resample = state.info["step"] >= self._config.command_resample_interval
        state.info["rng"], cmd_rng = jax.random.split(state.info["rng"])
        state.info["command"] = jp.where(
            resample,
            self.sample_command(cmd_rng),
            state.info["command"],
        )
        # 如果回合结束（done）或到达重采样间隔，重置 step 计数器
        state.info["step"] = jp.where(
            done | resample,
            0,
            state.info["step"],
        )

        # ===== 11. 更新脚部状态 =====
        # 脚一旦接触地面，空气时间清零、摆动峰值清零（开始新的摆动周期）
        state.info["feet_air_time"] *= ~contact
        state.info["last_contact"] = contact
        state.info["swing_peak"] *= ~contact

        # ===== 12. 更新 metrics（记录各项奖励/代价的当前值）=====
        for k, v in rewards.items():
            rew_scale = self._config.reward_config.scales[k]
            if rew_scale != 0:
                if rew_scale > 0:
                    state.metrics[f"reward/{k}"] = v
                else:
                    # 代价项取正值存储（便于日志显示）
                    state.metrics[f"cost/{k}"] = -v
        state.metrics["swing_peak"] = jp.mean(state.info["swing_peak"])

        # ===== 13. 计算观测（使用重采样后的最新指令）=====
        obs = self._get_obs(data, state.info, contact)

        # ===== 14. 组装并返回新 state =====
        done = done.astype(reward.dtype)
        state = state.replace(data=data, obs=obs, reward=reward, done=done)
        return state

    def _get_termination(self, data: mjx.Data) -> jax.Array:
        """判断回合是否终止（done）。

        终止条件（任一满足即终止）：
          1. 摔倒：机身 z 轴在世界系的方向（站立时 z ≈ +1），
             倾倒超过约 60°（z < 0.5）视为摔倒
          2. 基座高度过低（< 0.15 m，防止"半跪/趴地"仍然存活刷存活奖励）
          3. qpos / qvel 出现 NaN 或 Inf（数值异常）

        参数:
            data: mjx.Data，当前物理状态

        返回:
            布尔标量，True 表示回合结束
        """
        fall_termination = self.get_gravity(data)[-1] < 0.5

        # 基座高度过低时终止
        base_height = data.qpos[self._floating_base_qpos_addr + 2]
        height_termination = base_height < 0.15

        # 检查数值异常，包括 NaN 和 Inf
        invalid_state = (
            ~jp.isfinite(data.qpos).all()
            | ~jp.isfinite(data.qvel).all()
        )

        return (
            fall_termination
            | height_termination
            | invalid_state
        )

    def _get_obs(
            self, data: mjx.Data, info: dict[str, Any], contact: jax.Array
    ) -> mjx_env.Observation:
        """构建观测字典。

        返回两个观测：
          - state: 策略网络实际看到的观测（含噪声，模拟真实传感器）
          - privileged_state: 特权观测（无噪声、信息更全），仅用于训练价值函数
            （即 critic），不喂给 actor。这是 asymmetric actor-critic 的常见做法。

        注意：观测布局改动必须同步 mujoco_infer.get_obs！

        参数:
            data: mjx.Data，当前物理状态
            info: 环境 info 字典
            contact: 双脚接触状态（布尔数组，长度 2）

        返回:
            {"state": ..., "privileged_state": ...}
        """

        # ===== 1. 陀螺仪（角速度）观测 + 噪声 =====
        gyro = self.get_gyro(data)
        info["rng"], noise_rng = jax.random.split(info["rng"])
        # 加均匀噪声：噪声幅度 = level * scales.gyro
        # noisy = true_value + (2 * uniform - 1) × level × scales.xxx
        #        ↑ 真实值      ↑ U(0,1)  → U(-1,1)       ↑ 阶段系数   ↑ 观测项系数
        noisy_gyro = (
            gyro
            + (2 * jax.random.uniform(noise_rng, shape=gyro.shape) - 1)
            * self._config.noise_config.level
            * self._config.noise_config.scales.gyro
        )

        # ===== 2. 加速度计观测 + 噪声 =====
        accelerometer = self.get_accelerometer(data)
        info["rng"], noise_rng = jax.random.split(info["rng"])
        noisy_accelerometer = (
            accelerometer
            + (2 * jax.random.uniform(noise_rng, shape=accelerometer.shape) - 1)
            * self._config.noise_config.level
            * self._config.noise_config.scales.accelerometer
        )

        # ===== 3. 重力方向观测 + 噪声 + 延迟 =====
        # 重力方向 = IMU site 的旋转矩阵的转置 × 世界系重力向量 [0, 0, -1]
        # 即把世界系重力转到机器人坐标系，反映机身 roll/pitch 姿态。
        # 这是策略仅有的直接姿态观测，真机 IMU 可提供该量
        gravity = data.site_xmat[self._site_id].T @ jp.array([0, 0, -1])
        info["rng"], noise_rng = jax.random.split(info["rng"])
        noisy_gravity = (
            gravity
            + (2 * jax.random.uniform(noise_rng, shape=gravity.shape) - 1)
            * self._config.noise_config.level
            * self._config.noise_config.scales.gravity
        )

        # Handle IMU delay（IMU 延迟模拟，与动作延迟同理）
        # 把 [gyro, accelerometer, gravity] 三种 IMU 数据统一为 9 维，
        # 一起入历史栈、一起取延迟读数——策略收到的是同一时刻的完整 IMU
        # 数据包，而不是"当前 gyro + 几步前 gravity"的混合体（与真实 IMU
        # 的数据采集时序一致）。
        # 延迟步数本回合固定（reset 时采样，见 info["imu_delay_idx"]）。
        imu_data = jp.concatenate([noisy_gyro, noisy_accelerometer, noisy_gravity])
        imu_history = jp.roll(info["imu_history"], 9).at[:9].set(imu_data)
        info["imu_history"] = imu_history
        delayed_imu = imu_history.reshape((-1, 9))[info["imu_delay_idx"][0]]
        noisy_gyro = delayed_imu[0:3]
        noisy_accelerometer = delayed_imu[3:6]
        noisy_gravity = delayed_imu[6:9]

        # ===== 4. 关节角度观测（含 backlash 处理）+ 噪声 =====
        # 真实关节角度 + 回差关节角度 = "等效关节角度"（齿轮间隙：电机转了关节没动）
        joint_angles = self.get_actuator_joints_qpos(data.qpos)
        joint_backlash = self.get_actuator_backlash_qpos(data.qpos)
        # 对齐到执行器维度（无 backlash 的位置补 0，索引已在 __init__ 预计算）
        joint_angles = joint_angles + self.align_backlash_to_actuators(joint_backlash)

        info["rng"], noise_rng = jax.random.split(info["rng"])
        # 关节角度噪声幅度按关节类型不同（hip/knee/ankle 各自的 scale）
        noisy_joint_angles = (
            joint_angles
            + (2.0 * jax.random.uniform(noise_rng, shape=joint_angles.shape) - 1.0)
            * self._config.noise_config.level
            * self._qpos_noise_scale
        )

        # ===== 5. 关节角速度观测 + 噪声 =====
        joint_vel = self.get_actuator_joints_qvel(data.qvel)
        info["rng"], noise_rng = jax.random.split(info["rng"])
        noisy_joint_vel = (
            joint_vel
            + (2.0 * jax.random.uniform(noise_rng, shape=joint_vel.shape) - 1.0)
            * self._config.noise_config.level
            * self._config.noise_config.scales.joint_vel
        )

        # ===== 6. 局部线速度观测 =====
        # linvel 默认只进入特权观测（critic）。是否加入 actor 观测由
        # config.actor_obs_linvel 控制（默认 False，保持 86 维布局不变）：
        #   - 开启后 actor 能直接看到机身线速度（布局变为 89 维，obs 在
        #     gravity 之后插入 3 维 linvel），作为一组对比实验使用；
        #   - 注意真机没有 MuJoCo 那样的真实速度，需配合状态估计器使用，
        #     且必须同步修改 mujoco_infer.get_obs 的观测拼装顺序！
        linvel = self.get_local_linvel(data)

        # ===== 7. 拼接策略观测 state（含噪声，喂给 actor）=====
        # 注释里的数字表示该项的维度（nu = 执行器数）
        state_parts = [
            noisy_gyro,  # 3                陀螺仪（角速度）
            noisy_accelerometer,  # 3       加速度计
            noisy_gravity,  # 3             重力方向（姿态观测，roll/pitch）
        ]
        if self._config.actor_obs_linvel:
            state_parts.append(linvel)  # 3 机身线速度（实验开关，默认关闭）
        state_parts += [
            info["command"],  # 3           指令（vx, vy, wz）
            noisy_joint_angles - self._default_actuator,  # nu  关节角度偏差
            noisy_joint_vel * self._config.dof_vel_scale,  # nu  关节速度（缩放后）
            info["last_act"],  # nu          上一步动作
            info["last_last_act"],  # nu     上上步动作
            info["last_last_last_act"],  # nu 上上上步动作
            info["motor_targets"],  # nu    上一步电机目标
            contact,  # 2                    双脚接触状态
        ]
        state = jp.hstack(state_parts)

        # ===== 8. 拼接特权观测 privileged_state（无噪声，喂给 critic）=====
        # 特权观测包含策略看不到但训练时有用的信息
        accelerometer = self.get_accelerometer(data)
        global_angvel = self.get_global_angvel(data)
        # 脚部线速度：从 sensordata 中按地址取出，再展平
        feet_vel = data.sensordata[self._foot_linvel_sensor_adr].ravel()
        # 根高度：floating base 的 z 坐标
        root_height = data.qpos[self._floating_base_qpos_addr + 2]

        privileged_state = jp.hstack(
            [
                state,                                      # 先放策略观测（复用）
                gyro,  # 3                                  真实陀螺仪
                accelerometer,  # 3                         真实加速度计
                gravity,  # 3                               真实重力方向
                linvel,  # 3                                真实局部线速度
                global_angvel,  # 3                         全局角速度
                joint_angles - self._default_actuator,      # 真实关节角度偏差
                joint_vel,                                  # 真实关节速度
                root_height,  # 1                           根高度
                data.actuator_force,  # nu                  关节力矩
                contact,  # 2                               接触状态
                feet_vel,  # 2*3                            脚部线速度
                info["feet_air_time"],  # 2                 脚部空气时间
            ]
        )

        return {
            "state": state,
            "privileged_state": privileged_state,
        }

    def _get_reward(
            self,
            data: mjx.Data,
            action: jax.Array,
            info: dict[str, Any],
            metrics: dict[str, Any],
            done: jax.Array,
            first_contact: jax.Array,
            contact: jax.Array,
    ) -> dict[str, jax.Array]:
        """计算各项奖励/代价（未乘权重）。

        是否生效由 reward_config.scales 的权重决定（权重 0 = 关闭），
        因此站立/行走等阶段共用本函数，无需在环境内做任务分支。

        奖励项（正数，鼓励）：
          - tracking_lin_vel: 线速度跟踪奖励（前进/侧移指令跟踪）
          - tracking_ang_vel: 角速度跟踪奖励（转向指令跟踪）
          - feet_air_time:    步态奖励（指令非零时脚腾空后落地）
          - alive:            存活奖励（只要不摔倒就有）

        代价项（负数，惩罚）：
          - orientation:      机身倾斜惩罚（站立阶段核心信号）
          - feet_slip:        支撑脚打滑惩罚
          - feet_height:      抬脚高度偏离目标惩罚
          - torques:          关节力矩惩罚（节能）
          - action_rate:      动作变化率惩罚（平滑）
          - stand_still:      零指令时姿态偏差惩罚（指令非零时内部自动置 0）
          - joint_pos_limits: 关节软限位惩罚

        返回:
            dict: {奖励名: 原始值（未乘权重）}
        """
        del metrics  # Unused.

        ret = {
            # 线速度跟踪：奖励局部线速度接近指令的 [vx, vy]
            "tracking_lin_vel": reward_tracking_lin_vel(
                info["command"],
                self.get_local_linvel(data),
                self._config.reward_config.tracking_sigma,
            ),
            # 角速度跟踪：奖励角速度（陀螺仪）接近指令的 [wz]
            "tracking_ang_vel": reward_tracking_ang_vel(
                info["command"],
                self.get_gyro(data),
                self._config.reward_config.tracking_sigma,
            ),
            # 步态奖励：指令非零时，脚腾空超过 threshold_min 后落地才有奖励
            # （零指令时内部自动置 0，站立阶段即使权重非 0 也不会生效）
            "feet_air_time": reward_feet_air_time(
                info["feet_air_time"],
                first_contact,
                info["command"],
            ),
            # 机身倾斜惩罚：机身 z 轴偏离直立（站立阶段核心信号，
            # 行走阶段由 reward_config 保留小权重持续生效）
            "orientation": cost_orientation(self.get_gravity(data)),
            # 机身滚转/俯仰角速度惩罚：抑制左右摇晃和前后俯仰
            # （终止条件只挡"摔倒"，不挡"大幅摇晃但没摔倒"）
            "ang_vel_xy": cost_ang_vel_xy(self.get_global_angvel(data)),
            # 机身垂直速度惩罚：抑制行走时上下跳动
            "lin_vel_z": cost_lin_vel_z(self.get_global_linvel(data)),
            # 摔倒终止惩罚：回合提前终止时给一次负奖励（不随 dt 缩放，
            # 见 step 中的总奖励计算；权重过大才需担心策略过度保守）
            "termination": cost_termination(done),
            # 脚部打滑惩罚：支撑脚接触地面时水平速度应接近 0。
            # 使用脚部各自的世界系线速度，能真正测出支撑脚是否拖地滑行
            "feet_slip": cost_feet_slip(
                contact,
                data.sensordata[self._foot_linvel_sensor_adr],  # shape (2, 3)
            ),
            # 抬脚高度惩罚：摆动腿落地瞬间检查本次摆动峰值高度是否接近目标
            "feet_height": cost_feet_height(
                info["swing_peak"],
                first_contact,
                self._config.reward_config.max_foot_height,
            ),
            # 关节力矩惩罚：力矩越大惩罚越大
            "torques": cost_torques(data.actuator_force),
            # 动作变化率惩罚：本步动作与上一步差异越大惩罚越大
            "action_rate": cost_action_rate(action, info["last_act"]),
            # 存活奖励：每步固定正值
            "alive": reward_alive(),
            # 关节软限位惩罚：接近/超出软限位时代价上升，保护硬件机械限位
            "joint_pos_limits": cost_joint_pos_limits(
                self.get_actuator_joints_qpos(data.qpos),
                self._soft_lowers,
                self._soft_uppers,
            ),
            # 静止惩罚：当指令为 0 时，惩罚机器人偏离默认姿态（内部有 cmd_norm 门控）
            "stand_still": cost_stand_still(
                info["command"],
                self.get_actuator_joints_qpos(data.qpos),
                self.get_actuator_joints_qvel(data.qvel),
                self._default_actuator,
            ),
        }

        return ret

    def sample_command(self, rng: jax.Array) -> jax.Array:
        """随机采样一个摇杆指令。

        指令格式（3 维向量）：
            [vx, vy, wz]
          - vx, vy: 目标线速度（m/s）
          - wz: 目标偏航角速度（rad/s）
          采样范围由 config 的 lin_vel_x / lin_vel_y / ang_vel_yaw 决定；
          站立阶段范围全为 [0,0]，采样结果恒为零向量。

        特殊规则：有 10% 概率把所有指令置零（让机器人练习原地站立）。

        参数:
            rng: JAX 随机数 key

        返回:
            形状 (3,) 的指令数组
        """
        # 一次分裂出 4 个独立的 key，分别用于采样 3 个指令 + 1 个伯努利判定
        rng1, rng2, rng3, rng4 = jax.random.split(rng, 4)

        # 各自在配置范围内均匀采样
        lin_vel_x = jax.random.uniform(
            rng1, minval=self._config.lin_vel_x[0], maxval=self._config.lin_vel_x[1]
        )
        lin_vel_y = jax.random.uniform(
            rng2, minval=self._config.lin_vel_y[0], maxval=self._config.lin_vel_y[1]
        )
        ang_vel_yaw = jax.random.uniform(
            rng3,
            minval=self._config.ang_vel_yaw[0],
            maxval=self._config.ang_vel_yaw[1],
        )

        # With 10% chance, set everything to zero.
        # 10% 概率 → 全零指令（练习站立）；90% 概率 → 拼接采样出的 3 个指令
        return jp.where(
            jax.random.bernoulli(rng4, p=0.1),
            jp.zeros(3),
            jp.hstack(
                [
                    lin_vel_x,
                    lin_vel_y,
                    ang_vel_yaw,
                ]
            ),
        )

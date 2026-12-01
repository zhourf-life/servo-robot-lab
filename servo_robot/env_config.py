"""
================================================================================
  env_config.py — 训练配置集中管理（课程训练用）
================================================================================

设计思路（"基础配置 + 阶段覆盖"）：
  - _base_config()：存放与环境/动作/观测定义相关的固定参数（时间步、缩放、
    电机限制等），整个训练过程中保持不变，保证各阶段之间策略参数可以继承
    （动作维度、观测维度不变化）。
  - 各阶段 *_config()：只定义相对基础配置的差异（指令范围、奖励开关、噪声、
    延迟、推力），通过 _make_stage_config() 深合并到基础配置上生成。
  - 所有奖励项（含 orientation）在基础配置中都占一个权重位（默认 0 = 关闭），
    阶段配置只改权重即可开关奖励，环境代码不需要分支——这保证了所有阶段
    共用同一套 env_main.EnvMain。

课程训练路线（对应各阶段配置函数）：
  阶段 1  standing_config        静态站立（零指令、无噪声、无推力）
  阶段 2  basic_walking_config   基础前进（低速指令学步态）
  阶段 3  stable_walking_config  稳定连续行走（扩大前进/后退范围）
  阶段 4  multi_direction_config 多方向（合并版；另有 4A/4B/4C 子阶段
          multi_direction_4a/b/c：侧移、转向逐项打开，推荐课程路线）
  阶段 5  walking_config         多方向组合运动（完整指令范围）
  阶段 6  sim2real_config        Sim2Real 鲁棒性（噪声/延迟/推力全开）

  default_config() 返回 walking_config()，作为完整配置的默认入口。
================================================================================
"""

from typing import Callable

from ml_collections import config_dict


def _base_config() -> config_dict.ConfigDict:
    """基础配置：整个训练过程中保持固定的参数 + 各奖励项的默认权重。

    注意：
      - 观测/动作维度相关参数（action_scale、dof_vel_scale、history_len 等）
        不要在阶段间改动，否则策略继承时网络形状会不匹配。
      - reward_config.scales 必须包含 env_main._get_reward 里返回的全部奖励项
        名称（含 orientation），权重为 0 即表示该项关闭。
      - noise scales 统一采用 walking 版数值（与部署端观测定义一致）。
    """
    return config_dict.create(
        # ===== 时间步与回合长度（固定，不要跨阶段修改）=====
        ctrl_dt=0.02,            # 控制周期 50Hz
        sim_dt=0.002,            # 物理仿真步长 500Hz（n_substeps = ctrl_dt/sim_dt = 10）
        episode_length=1000,     # 回合长度（1000 步 = 20s）
        action_repeat=1,
        action_scale=0.25,       # motor_target = default_actuator + action * action_scale
        init_joint_noise=0.03,   # reset 时主动关节加扰动（rad）
        # ===== 初始状态随机化（课程化：先确定性、再逐步扩大）=====
        # reset 时浮动基座 x/y 位置的随机范围（±m）；站立/学步阶段固定为 0，
        # 后期逐步扩大（这些是建议的初始实验范围，需结合真机测试标定）
        init_base_xy_noise=0.05,
        # reset 时浮动基座偏航角的随机范围（±rad）；站立/学步前期固定为 0，
        # 避免策略一开始就要适应任意朝向
        init_yaw_noise=0.5,
        # reset 时浮动基座 roll/pitch 的随机范围（±rad）：yaw 扰动只能检验
        # 任意朝向行走，roll/pitch 扰动才检验从倾斜姿态恢复平衡的能力
        init_base_roll_pitch_noise=0.05,
        # reset 时浮动基座六维速度的扰动幅度（m/s、rad/s）；前期关闭
        init_base_vel_noise=0.05,
        # 是否把机身局部线速度加入 actor 观测（False=仅特权观测，86 维不变；
        # True=obs 变为 89 维，作为对比实验用，须同步修改 mujoco_infer.get_obs）
        actor_obs_linvel=False,
        dof_vel_scale=0.05,      # 关节速度观测缩放
        history_len=0, # 无观测历史
        soft_joint_pos_limit_factor=0.95, # 关节软限位因子
        max_motor_velocity=5.24,  # rad/s ≈ 50 RPM
        use_motor_speed_limits=True,
        # ===== 踝关节前馈（脚底放平补偿）=====
        # True 时把"保持脚底水平"的运动学补偿作为前馈加到踝关节电机目标上，
        # 策略动作仍以残差形式叠加（详见 env_main.step 的 ankle_feedforward 块）。
        # 站立阶段开启（脚底贴地是站立核心）；行走阶段必须关闭——
        # 步态需要蹬地/离地时的踝关节自由度，硬锁平脚底会破坏步态。
        # 注意：开关改变动作语义，跨阶段继承 checkpoint 时必须保持一致。
        ankle_feedforward=False,
        command_resample_interval=500,  # 指令重采样间隔（控制步数，500 步 = 10s）

        # ===== 噪声/延迟配置 =====
        # 基础配置 = 行走课程阶段（阶段 5）的水平：极小观测噪声、零延迟，
        # 让策略先在接近确定性的观测下掌握完整指令组合；
        # 站立/学步阶段覆盖为 0，Sim2Real 阶段覆盖为全开。
        noise_config=config_dict.create(
            level=0.2,           # 噪声总开关：0.0 = 完全关闭
            action_min_delay=0,  # 动作延迟范围（环境步数）
            action_max_delay=0,
            imu_min_delay=0,
            imu_max_delay=0,
            scales=config_dict.create(
                hip_pos=0.03,          # 髋关节角度噪声（rad）
                knee_pos=0.05,         # 膝关节角度噪声（rad）
                ankle_pos=0.08,        # 踝关节角度噪声（rad）
                foot_pos=0.03,         # 脚关节角度噪声（rad）
                joint_vel=1.0,         # 关节角速度噪声（rad/s）
                gravity=0.1,           # 重力方向观测噪声
                linvel=0.1,            # 线速度观测噪声（当前观测中未启用）
                gyro=0.1,              # 陀螺仪噪声
                accelerometer=0.05,    # 加速度计噪声
            ),
        ),

        # ===== 奖励配置 =====
        # scales 含全部奖励项；阶段配置通过覆盖权重来"开/关/调"各项
        reward_config=config_dict.create(
            scales=config_dict.create(
                tracking_lin_vel=3.0,   # 线速度跟踪奖励
                tracking_ang_vel=1.5,   # 角速度跟踪奖励（防"只扭腰不迈步"需压低）
                feet_air_time=1.0,      # 步态奖励（指令非零时腾空-落地交替才有奖励）
                feet_slip=-0.25,        # 支撑脚打滑惩罚
                feet_height=-1.0,       # 抬脚高度偏离目标惩罚（目标 = max_foot_height）
                orientation=-0.25,      # 姿态直立代价（行走阶段保留小权重，抑制摇晃）
                ang_vel_xy=-0.05,       # 机身滚转/俯仰角速度惩罚（限制左右摇晃）
                lin_vel_z=-0.5,         # 机身垂直速度惩罚（抑制上下跳动）
                termination=-5.0,       # 摔倒终止惩罚（较小，避免策略过度保守不敢迈步）
                torques=-1.0e-3,        # 力矩惩罚（节能）
                action_rate=-0.2,       # 动作变化率惩罚（平滑）
                stand_still=-0.2,       # 零指令时偏离默认姿态惩罚（指令非零自动失效）
                alive=0.5,              # 存活奖励（不能太大，否则站着就能吃满）
                joint_pos_limits=-1.0,  # 关节软限位惩罚（保护机械限位）
            ),
            # tracking_sigma: 速度跟踪高斯核宽度。
            #   r = exp(-error / sigma)；0.02 时误差 0.05 m/s → 得分 ≈0.88
            tracking_sigma=0.02,
            # 摆动腿脚部 site 的目标离地高度（m，相对触地基准，非绝对世界高度）
            max_foot_height=0.03,
        ),

        # ===== 动力学随机化开关（randomize.domain_randomize）=====
        # 与观测噪声(noise_config)、动作/IMU延迟、推力(push_config)是完全独立的
        # 随机化手段，必须分别控制。前期阶段在确定性动力学下训练，
        # 只有 sim2real 阶段才启用摩擦/质量/惯量/质心/KP 等物理参数随机化。
        domain_randomization=config_dict.create(
            enable=False,
        ),

        # ===== 随机推力（域随机化；实现为 floating base x/y 速度增量，单位 m/s）=====
        # 基础配置默认关闭：行走课程阶段（1~5）都在确定性动力学下训练，
        # 外部推力属于 Sim2Real 扰动，由 sim2real_config 开启
        push_config=config_dict.create(
            enable=False,
            interval_range=[5.0, 10.0],  # 推力间隔（秒）
            magnitude_range=[0.05, 0.2],  # 速度增量范围（m/s）
        ),

        # ===== 指令采样范围（完整多方向组合运动的最终范围）=====
        lin_vel_x=[-0.2, 0.5],    # 前后线速度（m/s），整体偏向前进
        lin_vel_y=[-0.2, 0.2],    # 左右线速度（m/s）
        ang_vel_yaw=[-1.0, 1.0],  # 偏航角速度（rad/s）
    )


def _make_stage_config(overrides: dict) -> config_dict.ConfigDict:
    """把阶段覆盖项深合并到基础配置上，返回新的 ConfigDict。

    overrides 支持嵌套 dict（如 reward_config={"scales": {...}}），
    只有列出的键会被覆盖，其余保持基础配置的值。
    """

    def deep_update(base, patch):
        for k, v in patch.items():
            if isinstance(v, dict) and k in base:
                deep_update(base[k], v)
            else:
                base[k] = v

    cfg = _base_config()
    deep_update(cfg, overrides)
    return cfg


# ==============================================================================
# 阶段 1：静态站立（standing）
# ==============================================================================
def standing_config() -> config_dict.ConfigDict:
    """阶段 1：稳定站立。

    要点：
      - 指令范围全为 [0, 0]：sample_command 采样出的指令恒为零向量；
        tracking / feet_air_time 等运动奖励关闭（权重 0）。
      - 启用 orientation 姿态代价 + 提高 alive 权重：先学会站稳不摔。
      - 噪声、延迟、推力全部关闭（level=0、delay=0、push off）。
      - stand_still 只在零指令时生效（cost_stand_still 内部有 cmd_norm 门控），
        站立阶段指令恒为零，因此始终生效。
    """
    return _make_stage_config({
        "init_joint_noise": 0.03, # 初始关节角度噪声（rad）
        # 站立阶段初始状态完全确定：无位置/姿态/速度扰动
        "init_base_xy_noise": 0.0, # 初始浮动基座位置噪声（m）
        "init_yaw_noise": 0.0,    # 初始偏航角噪声（rad）
        "init_base_roll_pitch_noise": 0.0,  # 初始浮动基座滚转/俯仰角噪声（rad）
        "init_base_vel_noise": 0.0,      # 初始浮动基座速度噪声（m/s）
        # 站立阶段开启踝关节前馈：脚底放平补偿（规则由运动学实测标定），
        # 让策略把探索预算集中在躯干平衡上，而不是从零学踝关节补偿
        "ankle_feedforward": True,
        # 零指令
        "lin_vel_x": [0.0, 0.0],
        "lin_vel_y": [0.0, 0.0],
        "ang_vel_yaw": [0.0, 0.0],
        # 关闭观测噪声与延迟
        "noise_config": {
                         "level": 0.0,
                         "action_min_delay": 0,
                         "action_max_delay": 0,
                         "imu_min_delay": 0,
                         "imu_max_delay": 0
                         },
        # 关闭随机推力
        "push_config": {"enable": False},
        # 奖励：关闭运动相关项，保留稳定/平滑/姿态项
        "reward_config": {"scales": {
            "tracking_lin_vel": 0.0,
            "tracking_ang_vel": 0.0,
            "feet_air_time": 0.0,
            "feet_height": 0.0,
            "feet_slip": -0.25,   # 约束支撑脚不滑动
            "orientation": -0.5,  # 惩罚机身倾斜（站立核心信号）
            "ang_vel_xy": -0.05,    # 惩罚浮动基座滚转/俯仰角速度（rad/s）
            "lin_vel_z": -0.5,     # 惩罚浮动基座速度（m/s）
            "termination": -10.0,  # 终止奖励（负数）
            "torques": -1.0e-3,  # 惩罚关节力（N/m）
            "action_rate": -0.25,  # 动作变化率惩罚（平滑）
            # stand_still 含 Σ|qvel| 项，摔倒中很大；权重过大时活着的每步净奖励
            # 为负，PPO 会学到"早点摔倒止损"（实测回合长度 50→26 越训越短）
            "stand_still": -0.1,
            # alive 加大以保证"站得住"的每步净奖励明确为正：
            # 站立任务除 alive 外全是 cost，站满 20s 必须显著优于摔一次
            "alive": 2.5,
            "joint_pos_limits": -1.0,  # 惩罚关节位置超出范围（负数）
        }},
    })


# ==============================================================================
# 阶段 2：基础前进（basic walking）
# ==============================================================================
def basic_walking_config() -> config_dict.ConfigDict:
    """阶段 2：基础前进（学步态）。

    要点：
      - 只打开小幅前进指令 [0, 0.15]；保留零指令段，避免策略失去站立能力。
      - 打开 tracking_lin_vel / feet_air_time / feet_slip；feet_height 先给
        较小权重。转向/侧移相关项关闭。
      - 噪声、延迟、推力仍关闭。
    """
    return _make_stage_config({
        "init_joint_noise": 0.03,
        # 学步初期仍固定初始位置/姿态、无初始速度扰动
        "init_base_xy_noise": 0.0,
        "init_yaw_noise": 0.0,
        "init_base_roll_pitch_noise": 0.0,
        "init_base_vel_noise": 0.0,
        "lin_vel_x": [0.0, 0.15],
        "lin_vel_y": [0.0, 0.0],
        "ang_vel_yaw": [0.0, 0.0],
        "noise_config": {
                        "level": 0.0,
                        "action_min_delay": 0,
                        "action_max_delay": 0,
                        "imu_min_delay": 0,
                        "imu_max_delay": 0
        },
        "push_config": {"enable": False},
        "reward_config": {"scales": {
            "tracking_lin_vel": 3.0,
            "tracking_ang_vel": 0.0,
            "feet_air_time": 1.0,
            "feet_height": -0.5,  # 权重先小一些，避免和步态奖励互相干扰
            "feet_slip": -0.25,
            "orientation": -0.25,  # 行走阶段持续保留姿态直立约束
            "ang_vel_xy": -0.05,
            "lin_vel_z": -0.5,
            "termination": -5.0,
            "torques": -1.0e-3,
            "action_rate": -0.2,
            "stand_still": -0.2,  # 仅零指令时生效
            "alive": 0.5,
            "joint_pos_limits": -1.0,
        }},
    })


# ==============================================================================
# 阶段 3：稳定连续行走（stable walking）
# ==============================================================================
def stable_walking_config() -> config_dict.ConfigDict:
    """阶段 3：稳定连续前进/后退行走。

    要点：
      - 扩大前进范围并引入小量后退 [-0.1, 0.3]；侧移/转向仍关闭。
      - tracking_ang_vel 保持较小权重（指令恒为 0 时该项鼓励不乱转）。
      - 噪声仍关闭；初始关节扰动略加大。
    """
    return _make_stage_config({
        "init_joint_noise": 0.04,
        # 步态初步成型，允许小范围初始位置/姿态扰动和轻微初始速度
        "init_base_xy_noise": 0.01,
        "init_yaw_noise": 0.1,
        "init_base_roll_pitch_noise": 0.02,
        "init_base_vel_noise": 0.02,
        "lin_vel_x": [-0.1, 0.3],
        "lin_vel_y": [0.0, 0.0],
        "ang_vel_yaw": [0.0, 0.0],
        "noise_config": {"level": 0.0,
                         "action_min_delay": 0, "action_max_delay": 0,
                         "imu_min_delay": 0, "imu_max_delay": 0},
        "push_config": {"enable": False},
        "reward_config": {"scales": {
            "tracking_lin_vel": 3.0,
            "tracking_ang_vel": 1.0,
            "feet_air_time": 1.0,
            "feet_height": -1.0,
            "feet_slip": -0.25,
            "orientation": -0.25,  # 行走阶段持续保留姿态直立约束
            "ang_vel_xy": -0.05,
            "lin_vel_z": -0.5,
            "termination": -5.0,
            "torques": -1.0e-3,
            "action_rate": -0.2,
            "stand_still": -0.2,
            "alive": 0.5,
            "joint_pos_limits": -1.0,
        }},
    })


# ==============================================================================
# 阶段 4：多方向运动（multi-direction，含 4A/4B/4C 子阶段）
# ==============================================================================
def _multi_direction_sub_config(lin_vel_x, lin_vel_y, ang_vel_yaw) -> config_dict.ConfigDict:
    """阶段 4 子阶段公共模板（4A/4B/4C 只是指令范围不同）。

    ⚠️ 注意：本阶段把观测噪声从阶段 2/3 的 0.0 提到 0.2——这是有意为之
    （新运动能力要在带噪声的观测下学习），但意味着"确定性动力学"假设
    在阶段 4 就结束了。如果想保持"先在干净观测下学会全部指令、再统一
    加噪声"，请按 阶段 3 → 阶段 5（level=0.2）→ 阶段 6 的路线走。
    """
    return _make_stage_config({
        "init_joint_noise": 0.04,
        "init_base_xy_noise": 0.02,
        "init_yaw_noise": 0.3,
        "init_base_roll_pitch_noise": 0.04,
        "init_base_vel_noise": 0.05,
        "lin_vel_x": lin_vel_x,
        "lin_vel_y": lin_vel_y,
        "ang_vel_yaw": ang_vel_yaw,
        "noise_config": {"level": 0.2,
                         "action_min_delay": 0, "action_max_delay": 0,
                         "imu_min_delay": 0, "imu_max_delay": 0},
        "push_config": {"enable": False},
        "reward_config": {"scales": {
            "tracking_lin_vel": 3.0,
            "tracking_ang_vel": 1.5,
            "feet_air_time": 1.0,
            "feet_height": -1.0,
            "feet_slip": -0.25,
            "orientation": -0.25,  # 行走阶段持续保留姿态直立约束
            "ang_vel_xy": -0.05,
            "lin_vel_z": -0.5,
            "termination": -5.0,
            "torques": -1.0e-3,
            "action_rate": -0.2,
            "stand_still": -0.2,
            "alive": 0.5,
            "joint_pos_limits": -1.0,
        }},
    })


def multi_direction_4a_config() -> config_dict.ConfigDict:
    """阶段 4A：在阶段 3 的前后行走范围内，先加入小幅侧移（不转向）。

    逐项打开运动能力：侧移指令范围较小，验证机器人能否执行侧移而
    不破坏已有步态。
    """
    return _multi_direction_sub_config(
        lin_vel_x=[-0.1, 0.3],   # 保持阶段 3 范围
        lin_vel_y=[-0.05, 0.05], # 小幅侧移
        ang_vel_yaw=[0.0, 0.0],  # 不转向
    )


def multi_direction_4b_config() -> config_dict.ConfigDict:
    """阶段 4B：扩大侧移范围并加入小幅转向。"""
    return _multi_direction_sub_config(
        lin_vel_x=[-0.1, 0.3],   # 保持阶段 3 / 4A 范围
        lin_vel_y=[-0.15, 0.15], # 保持并扩大 4A 侧移范围
        ang_vel_yaw=[-0.25, 0.25],  # 小范围转向
    )


def multi_direction_4c_config() -> config_dict.ConfigDict:
    """阶段 4C：扩大前后 / 侧移 / 转向范围（等于原 multi_direction）。"""
    return _multi_direction_sub_config(
        lin_vel_x=[-0.2, 0.3],
        lin_vel_y=[-0.15, 0.15],
        ang_vel_yaw=[-0.5, 0.5],
    )


def multi_direction_config() -> config_dict.ConfigDict:
    """阶段 4（合并版）：后退 / 侧移 / 原地转向，一次全部打开。

    建议：如果想逐项验证侧移 / 转向能力，优先使用子阶段
    multi_direction_4a / 4b / 4c（见上方），课程意义更清晰；
    本配置保留用于直接从阶段 3 跳到完整多方向训练。

    ⚠️ 本配置与子阶段一样将噪声 level 提到 0.2（阶段 2/3 为 0.0），
    属于"跳阶段"的快捷入口，扰动比子阶段路线更陡，见
    _multi_direction_sub_config 的 docstring。
    """
    return _multi_direction_sub_config(
        lin_vel_x=[-0.2, 0.3],
        lin_vel_y=[-0.15, 0.15],
        ang_vel_yaw=[-0.5, 0.5],
    )


# ==============================================================================
# 阶段 5：多方向组合运动（omnidirectional，即完整 walking 配置）
# ==============================================================================
def walking_config() -> config_dict.ConfigDict:
    """阶段 5：多方向组合运动（完整指令范围）。

    与基础配置相同（基础配置本身即按完整组合运动调好的数值）：
      - 指令范围 vx=[-0.2,0.5], vy=[-0.2,0.2], wz=[-1.0,1.0]
      - 全套奖励（tracking / feet_air_time / feet_slip / feet_height /
        orientation / ang_vel_xy / lin_vel_z / termination ...）
      - 10% 概率全零指令（sample_command 内置），保留站立能力
      - 观测噪声极小（level=0.2）、推力关闭、动力学随机化关闭：
        先让机器人在准确的仿真模型中掌握完整指令组合
    """
    return _make_stage_config({})


# ==============================================================================
# 阶段 6：Sim2Real 鲁棒性（sim2real）
# ==============================================================================
def sim2real_config() -> config_dict.ConfigDict:
    """阶段 6：Sim2Real 鲁棒性训练。

    在阶段 5 已掌握运动能力的基础上，逐步加入现实不确定性：
      - 观测噪声全开（level=1.0，幅度标定自真实传感器）
      - 动作/IMU 延迟 [0, 3] 控制步
      - 随机推力 [0.05, 0.2] m/s
      - 初始关节扰动加大到 ±0.05，初始状态随机化扩大
      - 动力学随机化开启（电机增益、摩擦、armature、质量、惯量、
        躯干质心），由训练入口挂接 randomize.domain_randomize

    注意：观测噪声、动作延迟、推力、动力学参数随机化是相互独立的
    随机化手段，分别由 noise_config / push_config /
    domain_randomization 控制。后续可拆成 6A~6E 子阶段逐项引入。
    """
    return _make_stage_config({
        "init_joint_noise": 0.05,
        "init_base_xy_noise": 0.05,
        "init_yaw_noise": 1.0,
        "init_base_roll_pitch_noise": 0.05,
        "init_base_vel_noise": 0.05,
        "noise_config": {"level": 1.0,
                         "action_min_delay": 0, "action_max_delay": 3,
                         "imu_min_delay": 0, "imu_max_delay": 3},
        "push_config": {"enable": True,
                        "interval_range": [5.0, 10.0],
                        "magnitude_range": [0.05, 0.2]},
        "domain_randomization": {"enable": True},
        # 指令范围与阶段 5 相同，此处可不覆盖
    })


def default_config() -> config_dict.ConfigDict:
    """默认配置 = 完整 walking 配置（阶段 5）。"""
    return walking_config()


# 阶段名 → 配置函数 的注册表（供 main.py / 课程训练入口使用）
STAGE_CONFIGS: dict[str, Callable[[], config_dict.ConfigDict]] = {
    "standing": standing_config,            # 阶段 1
    "basic_walking": basic_walking_config,  # 阶段 2
    "stable_walking": stable_walking_config,  # 阶段 3
    "multi_direction": multi_direction_config,  # 阶段 4（合并版）
    # 阶段 4 子阶段：侧移 / 转向逐项打开（推荐课程路线）
    "multi_direction_4a": multi_direction_4a_config,
    "multi_direction_4b": multi_direction_4b_config,
    "multi_direction_4c": multi_direction_4c_config,
    "walking": walking_config,              # 阶段 5（组合运动）
    "sim2real": sim2real_config,            # 阶段 6
}


# ==============================================================================
# 各阶段推荐训练规模（供 main.py 在命令行未显式指定时作为默认值）
# ==============================================================================
# 说明：
#   - num_timesteps：总环境步数。经验上 1M 步以下策略基本学不会走路；
#     阶段越靠后指令范围越大、扰动越多，需要的采样量越多。
#   - num_evals：评测/存盘次数。每次 eval 都会存一份 orbax checkpoint + ONNX，
#     次数越多磁盘占用越大；阶段 1 任务简单不需要频繁评测。
#   - 这些是"经验参考值"而非硬性要求：命令行 --num_timesteps / --num_evals
#     显式传值时永远优先生效；想系统性扫描超参时直接覆盖即可。
STAGE_TRAINING_DEFAULTS: dict[str, dict] = {
    # 阶段 1 站立：任务简单（零指令），2M 步足够收敛，无需频繁存档
    "standing":            {"num_timesteps": 2_000_000,  "num_evals": 5},
    # 阶段 2 基础前进：步态从零学起，需要 1e8 步中的一部分先成型
    "basic_walking":       {"num_timesteps": 8_000_000,  "num_evals": 10},
    # 阶段 3 稳定行走：扩大前后范围 + 引入初始状态扰动
    "stable_walking":      {"num_timesteps": 12_000_000, "num_evals": 12},
    # 阶段 4 子阶段：逐项加入侧移/转向，范围逐级扩大
    "multi_direction_4a":  {"num_timesteps": 12_000_000, "num_evals": 12},
    "multi_direction_4b":  {"num_timesteps": 12_000_000, "num_evals": 12},
    "multi_direction_4c":  {"num_timesteps": 12_000_000, "num_evals": 12},
    # 阶段 4 合并版：一次打开全部多方向指令，难度高于子阶段，多给一些采样
    "multi_direction":     {"num_timesteps": 16_000_000, "num_evals": 12},
    # 阶段 5 完整组合运动：全指令范围
    "walking":             {"num_timesteps": 16_000_000, "num_evals": 15},
    # 阶段 6 Sim2Real：噪声/延迟/推力/动力学随机化全开，扰动最多、最难收敛
    "sim2real":            {"num_timesteps": 20_000_000, "num_evals": 15},
}

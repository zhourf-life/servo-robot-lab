"""
================================================================================
  rewards.py — 常用奖励函数集合
================================================================================

本文件定义了一组在强化学习（RL）训练中常用的奖励/代价函数。
这些函数是"纯函数"（pure function），输入数组 → 输出标量，便于在 JAX 中
组合、编译和自动微分。

奖励函数的设计哲学：
  - 鼓励"好"的行为（reward，值越大越好）
  - 惩罚"坏"的行为（cost，值越小/越负越好）
  - 通过加权求和组合成总奖励

函数分类：
  1. 跟踪奖励（Tracking rewards）：让机器人的运动跟上指令
  2. 基座奖励（Base-related）：约束机身姿态、高度
  3. 能量奖励（Energy-related）：节能、平滑运动
  4. 其他奖励（Other）：站立、终止、存活
  5. 姿态奖励（Pose-related）：头部、关节偏离
  6. 脚部奖励（Feet-related）：打滑、间隙、高度、空中时间

参考：
  https://github.com/google-deepmind/mujoco_playground
  （Berkeley Humanoid 的 joystick.py 中有这些函数的使用示例）
================================================================================
"""

import jax
import jax.numpy as jp


# ==============================================================================
# 一、跟踪奖励（Tracking Rewards）
# 目的：让机器人的实际运动速度尽可能接近指令（command）要求的速度
# ==============================================================================


def reward_tracking_lin_vel(
    commands: jax.Array,
    local_vel: jax.Array,
    tracking_sigma: float,
) -> jax.Array:
    """
    跟踪线速度奖励：让机器人的线速度跟上指令。

    原理：
      计算实际线速度与指令线速度的误差，误差越小奖励越高。
      采用指数衰减：exp(-error / sigma)
        - 误差为 0 → 奖励 = 1.0（完美跟踪）
        - 误差大   → 奖励趋近 0（完全没跟踪上）

    参数:
      commands:       指令速度 [vx, vy, vz]，shape (3,)
      local_vel:      机器人在自身坐标系下的实际线速度 [vx, vy, vz]，shape (3,)
      tracking_sigma: 容忍系数（温度参数），越大对误差越宽容

    返回:
      标量奖励值，范围 [0, 1]
    """
    # y_tol: y 方向速度的容忍阈值（m/s）
    # 机器人横向（y 方向）速度允许极小的误差（正常行走时横向晃动约 0.02 m/s 量级）。
    # 注意：此前 y_tol=0.1 会导致小幅度侧移指令（如 0.05~0.1 m/s）即使完全不执行
    # 也没有跟踪误差，策略会倾向忽略侧移指令——阶段 4/5 指令范围 vy=[-0.2,0.2] 时
    # 这个漏洞影响明显，故收紧为 0.02。
    y_tol = 0.02

    # x 方向（前进方向）的误差：直接用速度差的平方
    error_x = jp.square(commands[0] - local_vel[0])

    # y 方向（横向）的误差：先取绝对值差，再减去极小的容忍阈值
    # 如果误差在容忍阈值内，误差算 0；超出部分才计入惩罚
    error_y = jp.clip(jp.abs(local_vel[1] - commands[1]) - y_tol, 0.0, None)

    # 总误差 = x 误差 + y 误差的平方
    lin_vel_error = error_x + jp.square(error_y)

    # 指数衰减：误差越小，奖励越接近 1
    # nan_to_num: 把 NaN 替换成 0，防止数值爆炸导致训练崩溃
    return jp.nan_to_num(jp.exp(-lin_vel_error / tracking_sigma))


def reward_tracking_ang_vel(
    commands: jax.Array,
    ang_vel: jax.Array,
    tracking_sigma: float,
) -> jax.Array:
    """
    跟踪角速度奖励：让机器人的角速度跟上指令。

    与线速度跟踪类似，只关注 z 轴角速度（偏航/yaw 方向的旋转速度）。
    x、y 轴的角速度（滚转、俯仰）在行走时应该尽量小，由其他 cost 约束。

    参数:
      commands:       指令速度 [vx, vy, wz]，shape (3,)，这里只用 commands[2]
      ang_vel:        实际角速度 [wx, wy, wz]，shape (3,)，这里只用 ang_vel[2]
      tracking_sigma: 容忍系数

    返回:
      标量奖励值，范围 [0, 1]
    """
    # 只跟踪 z 轴角速度（偏航），误差平方
    ang_vel_error = jp.square(commands[2] - ang_vel[2])

    # 指数衰减
    return jp.nan_to_num(jp.exp(-ang_vel_error / tracking_sigma))


# ==============================================================================
# 二、基座相关奖励（Base-Related Rewards）
# 目的：约束机器人机身的姿态、高度，保持稳定
# ==============================================================================


def cost_lin_vel_z(global_linvel) -> jax.Array:
    """
    惩罚机身 z 方向（垂直方向）的线速度。

    行走时，机器人不应该有明显的上下起伏（跳动）。
    这个代价项惩罚任何 z 方向的速度，让机身尽可能平稳。

    参数:
      global_linvel: 世界坐标系下的线速度 [vx, vy, vz]，shape (3,)

    返回:
      标量代价，值越大表示 z 方向跳动越剧烈
    """
    return jp.nan_to_num(jp.square(global_linvel[2]))


def cost_ang_vel_xy(global_angvel) -> jax.Array:
    """
    惩罚机身 x、y 方向（滚转、俯仰）的角速度。

    行走时，机器人不应该左右摇晃或前后俯仰。
    只惩罚 x、y 轴角速度，不惩罚 z 轴（偏航是允许的）。

    参数:
      global_angvel: 世界坐标系下的角速度 [wx, wy, wz]，shape (3,)

    返回:
      标量代价，值越大表示晃动越剧烈
    """
    # 只取前两个分量（x、y 轴），平方求和
    return jp.nan_to_num(jp.sum(jp.square(global_angvel[:2])))


def cost_orientation(torso_zaxis: jax.Array) -> jax.Array:
    """
    惩罚机身偏离直立姿态。

    torso_zaxis 是机器人 z 轴在世界坐标系中的方向向量（3 维）。
    正常站立时，z 轴朝上，torso_zaxis = [0, 0, 1]。
    如果机器人倾斜/摔倒，z 轴会偏离，前两个分量（x、y）不为零。

    原理：惩罚 z 轴的 x、y 分量，让机器人保持直立。

    参数:
      torso_zaxis: 机身 z 轴在世界系下的方向向量，shape (3,)

    返回:
      标量代价，值越大表示倾斜越严重
    """
    # 惩罚 z 轴在 x-y 平面的投影（即倾斜程度）
    return jp.nan_to_num(jp.sum(jp.square(torso_zaxis[:2])))


def cost_base_height(base_height: jax.Array, base_height_target: float) -> jax.Array:
    """
    惩罚机身高度偏离目标值。

    行走时，机器人的臀部高度应该保持在一个固定值，
    不能忽高忽低（像弹簧一样跳动）。

    参数:
      base_height:       当前机身高度（标量）
      base_height_target: 目标机身高度（标量）

    返回:
      标量代价，值越大表示高度偏离越严重
    """
    return jp.nan_to_num(jp.square(base_height - base_height_target))


def reward_base_y_swing(
    base_y_speed: jax.Array,
    freq: float,
    amplitude: float,
    t: float,
    tracking_sigma: float,
) -> jax.Array:
    """
    奖励机身 y 方向（左右）的周期性摆动。

    这是为侧向行走/八字步设计的奖励：
    让机器人的 y 方向速度按正弦规律周期性摆动。

    参数:
      base_y_speed:   当前机身 y 方向速度（标量）
      freq:           摆动频率（Hz）
      amplitude:      摆动振幅（m/s）
      t:              当前时间（秒）
      tracking_sigma: 容忍系数

    返回:
      标量奖励值，范围 [0, 1]
    """
    # 计算目标 y 方向速度：正弦曲线
    target_y_speed = amplitude * jp.sin(2 * jp.pi * freq * t)

    # 速度误差的平方
    y_speed_error = jp.square(target_y_speed - base_y_speed)

    # 指数衰减奖励
    return jp.nan_to_num(jp.exp(-y_speed_error / tracking_sigma))


# ==============================================================================
# 三、能量相关奖励（Energy-Related Rewards）
# 目的：让机器人的运动更节能、更平滑，减少电机负担
# ==============================================================================


def cost_torques(torques: jax.Array) -> jax.Array:
    """
    惩罚关节力矩过大。

    力矩越大，电机消耗的能量越多，也越容易损坏。
    惩罚力矩的平方和，让策略学会用尽可能小的力矩完成任务。

    参数:
      torques: 各关节的力矩值数组，shape (num_joints,)

    返回:
      标量代价，值越大表示能耗越高
    """
    return jp.nan_to_num(jp.sum(jp.square(torques)))


def cost_energy(qvel: jax.Array, qfrc_actuator: jax.Array) -> jax.Array:
    """
    惩罚关节功率（功率 = 力 × 速度）。

    这是更直接的能耗指标：功率 = |速度| × |力矩|。
    让策略学会用低速低力矩的方式运动。

    参数:
      qvel:           关节角速度数组，shape (num_joints,)
      qfrc_actuator:  关节驱动力矩数组，shape (num_joints,)

    返回:
      标量代价，值越大表示瞬时功率越高
    """
    # 功率 = |速度| × |力矩|，逐关节求和
    return jp.nan_to_num(jp.sum(jp.abs(qvel) * jp.abs(qfrc_actuator)))


def cost_action_rate(act: jax.Array, last_act: jax.Array) -> jax.Array:
    """
    惩罚动作变化过快（控制平滑性）。

    如果策略输出的动作（目标电机位置）在相邻时间步之间变化太大，
    会导致电机频繁加减速，增加机械磨损和能耗。
    惩罚动作差的平方和，让控制指令更平滑。

    参数:
      act:      当前步的动作（策略输出），shape (num_joints,)
      last_act: 上一步的动作，shape (num_joints,)

    返回:
      标量代价，值越大表示动作变化越剧烈
    """
    c1 = jp.nan_to_num(jp.sum(jp.square(act - last_act)))
    return c1


# ==============================================================================
# 四、其他奖励（Other Rewards）
# ==============================================================================


def cost_joint_pos_limits(
    qpos: jax.Array, soft_lowers: float, soft_uppers: float
) -> jax.Array:
    """
    惩罚关节接近软极限。

    每个关节都有一个物理可达范围 [lower, upper]。
    当关节角度接近极限时，应该给惩罚，避免策略把关节推到极限位置。
    使用"软极限"（比硬极限稍窄的范围），提前开始惩罚。

    原理：
      低于软下限的部分 → 惩罚 = soft_lowers - qpos
      高于软上限的部分 → 惩罚 = qpos - soft_uppers
      在软极限范围内 → 惩罚 = 0

    参数:
      qpos:        关节角度数组，shape (num_joints,)
      soft_lowers: 软下限（可以是标量或数组）
      soft_uppers: 软上限（可以是标量或数组）

    返回:
      标量代价，值越大表示越多关节接近极限
    """
    # 低于软下限的惩罚：max(0, soft_lowers - qpos)
    out_of_limits = -jp.clip(qpos - soft_lowers, None, 0.0)
    # 高于软上限的惩罚：max(0, qpos - soft_uppers)
    out_of_limits += jp.clip(qpos - soft_uppers, 0.0, None)
    # 对惩罚求和
    return jp.nan_to_num(jp.sum(out_of_limits))


def cost_stand_still(
    commands: jax.Array,
    qpos: jax.Array,
    qvel: jax.Array,
    default_pose: jax.Array,
) -> jax.Array:
    """
    惩罚空闲时（指令为 0）的关节运动。

    当指令为 0（机器人应该站着不动）时，关节角度应该保持在默认姿态，
    关节速度应该为 0。惩罚偏离默认姿态的程度和关节速度。

    参数:
      commands:     指令速度 [vx, vy, wz]，shape (3,)
      qpos:         关节角度数组，shape (num_joints,)
      qvel:         关节角速度数组，shape (num_joints,)
      default_pose: 默认站立姿态的关节角度数组，shape (num_joints,)

    返回:
      标量代价，仅在指令接近 0 时生效
    """
    # 计算指令的模长，判断是否"静止指令"
    cmd_norm = jp.linalg.norm(commands[:3])

    # 本机器人 12 个关节全是腿部关节（无头部/颈部），全部参与惩罚
    # 姿态误差 = 所有关节角度偏离默认姿态的绝对值之和
    pose_cost = jp.sum(jp.abs(qpos - default_pose))
    # 速度误差 = 所有关节速度的绝对值之和
    vel_cost = jp.sum(jp.abs(qvel))

    # 总代价 = (姿态代价 + 速度代价) × 静止指令标志
    # 当指令接近 0 时 (cmd_norm < 0.01)，代价生效
    # 当指令非 0 时，代价乘以 0（不惩罚运动）
    return jp.nan_to_num(pose_cost + vel_cost) * (cmd_norm < 0.01)


def cost_termination(done: jax.Array) -> jax.Array:
    """
    惩罚回合终止（摔倒）。

    当回合因为摔倒等原因提前终止时，给一个负奖励，
    让策略学会避免摔倒。

    参数:
      done: 终止标志（布尔或 0/1），True 表示回合结束

    返回:
      直接返回 done 的值（0 或 1），由外部乘以权重变负
    """
    return done


def reward_alive() -> jax.Array:
    """
    存活奖励：每步给一个固定正奖励，鼓励机器人"活着"。

    最简单的奖励：恒等于 1.0。让机器人尽可能久地站立/行走。

    返回:
      标量 1.0
    """
    return jp.array(1.0)

def cost_joint_deviation_hip(
    qpos: jax.Array, cmd: jax.Array, hip_indices: jax.Array, default_pose: jax.Array
) -> jax.Array:
    """
    惩罚髋关节偏离默认姿态（仅在侧行时生效）。

    当机器人侧行（y 方向指令非零）时，髋关节的偏离会被惩罚。
    这有助于保持稳定的步态。

    参数:
      qpos:          关节角度数组
      cmd:           指令数组，用 cmd[1]（y 方向指令）判断是否侧行
      hip_indices:   髋关节的索引数组
      default_pose:  默认姿态

    返回:
      标量代价
    """
    # 髋关节偏离默认姿态的绝对值之和
    cost = jp.sum(jp.abs(qpos[hip_indices] - default_pose[hip_indices]))
    # 仅在侧行时（y 方向指令 > 0.1）惩罚
    cost *= jp.abs(cmd[1]) > 0.1
    return jp.nan_to_num(cost)


def cost_joint_deviation_knee(
    qpos: jax.Array, knee_indices: jax.Array, default_pose: jax.Array
) -> jax.Array:
    """
    惩罚膝关节偏离默认姿态。

    膝关节在行走中承受巨大的力，偏离默认姿态可能导致不稳定。

    参数:
      qpos:          关节角度数组
      knee_indices:  膝关节的索引数组
      default_pose:  默认姿态

    返回:
      标量代价
    """
    return jp.nan_to_num(
        jp.sum(jp.abs(qpos[knee_indices] - default_pose[knee_indices]))
    )


def cost_pose(
    qpos: jax.Array, default_pose: jax.Array, weights: jax.Array
) -> jax.Array:
    """
    惩罚关节姿态偏离默认姿态（带权重）。

    与 cost_stand_still 类似，但：
      - 使用平方误差（更惩罚大偏差）
      - 每个关节可以有不同的权重（重要的关节权重更大）

    参数:
      qpos:          关节角度数组
      default_pose:  默认姿态
      weights:       每个关节的权重数组

    返回:
      标量代价
    """
    return jp.nan_to_num(jp.sum(jp.square(qpos - default_pose) * weights))


# ==============================================================================
# 六、脚部相关奖励（Feet-Related Rewards）
# 目的：优化步态：减少打滑、控制抬脚高度、保持合理的步频
# ==============================================================================


def cost_feet_slip(contact: jax.Array, feet_linvel: jax.Array) -> jax.Array:
    """
    惩罚脚部打滑。

    当脚接触地面时，脚自己的水平速度应该为 0（不打滑）。
    如果接触中的脚有水平速度，说明在打滑（拖脚滑行）。

    注意：必须使用每只脚各自的世界坐标系线速度（FEET_GLOBAL_LINVEL_SENSOR），
    而不是机身的 global_linvel——机身在水平移动时支撑脚未必打滑（正常行走）。

    参数:
      contact:     每只脚的接触标志，shape (2,)，1=接触地面
      feet_linvel: 每只脚在世界坐标系下的线速度，shape (2, 3)

    返回:
      标量代价，接触中脚的水平速度越大，代价越高
    """
    # 每只脚在 x-y 平面的水平速度，shape (2, 2)
    feet_vel_xy = feet_linvel[..., :2]
    # 代价 = Σ ||脚水平速度|| × 接触标志（只惩罚接触中的脚）
    cost = jp.sum(jp.linalg.norm(feet_vel_xy, axis=-1) * contact)
    return jp.nan_to_num(cost)


def cost_feet_clearance(
    feet_vel: jax.Array,
    foot_pos: jax.Array,
    max_foot_height: float,
) -> jax.Array:
    """
    惩罚脚部在最大高度附近的水平速度。

    当脚抬到最高点附近时，不应该有水平速度（否则会蹭地或打滑）。
    这个代价项鼓励"抬脚→移动→落地"的干净步态。

    参数:
      feet_vel:        脚部速度数组，shape (2, 3) 或类似
      foot_pos:        脚部位置数组，shape (2, 3)
      max_foot_height: 最大允许的脚部高度

    返回:
      标量代价
    """
    # 脚的水平速度模长
    vel_xy = feet_vel[..., :2]
    vel_norm = jp.sqrt(jp.linalg.norm(vel_xy, axis=-1))

    # 脚的 z 坐标（高度）
    foot_z = foot_pos[..., -1]
    # 脚高度与最大高度的偏差
    delta = jp.abs(foot_z - max_foot_height)

    # 偏差越小（接近最大高度）× 速度越大 → 代价越大
    return jp.nan_to_num(jp.sum(delta * vel_norm))


def cost_feet_height(
    swing_peak: jax.Array,
    first_contact: jax.Array,
    max_foot_height: float,
) -> jax.Array:
    """
    惩罚脚部摆动高度偏离目标值。

    当脚触地时（first_contact=1），检查本次摆动的最高点（swing_peak）
    是否接近目标最大高度。太高或太低都惩罚。

    参数:
      swing_peak:       每只脚摆动阶段的最高点，shape (2,)
      first_contact:    每只脚的"首次触地"标志，shape (2,)
      max_foot_height:  目标最大抬脚高度

    返回:
      标量代价，仅在首次触地时生效
    """
    # 归一化误差：实际峰值 / 目标峰值 - 1.0
    error = swing_peak / max_foot_height - 1.0
    # 只在首次触地时惩罚
    return jp.nan_to_num(jp.sum(jp.square(error) * first_contact))


def reward_feet_air_time(
    air_time: jax.Array,
    first_contact: jax.Array,
    commands: jax.Array,
    threshold_min: float = 0.1,
    threshold_max: float = 0.5,
) -> jax.Array:
    """
    奖励脚部有合理的腾空时间。

    脚腾空时间太长（抬太久）或太短（蹭地走）都不好。
    让腾空时间落在 [threshold_min, threshold_max] 区间内。

    参数:
      air_time:        当前脚的腾空时间（秒），shape (2,)
      first_contact:   首次触地标志，shape (2,)
      commands:        指令速度（判断是否在行走）
      threshold_min:   最小合理腾空时间
      threshold_max:   最大合理腾空时间

    返回:
      标量奖励
    """
    # 指令模长
    cmd_norm = jp.linalg.norm(commands[:3])

    # 只在首次触地时给奖励，且腾空时间超过最小值
    air_time = (air_time - threshold_min) * first_contact
    # 截断到最大值（超过上限的部分不算奖励）
    air_time = jp.clip(air_time, max=threshold_max - threshold_min)
    # 对两只脚的奖励求和
    reward = jp.sum(air_time)
    # 双脚同帧落地（跳跃/弹跳步态）不给奖励：连续双足行走要求左右脚
    # 交替触地，否则该奖励会鼓励"双脚一起跳"的局部最优
    reward *= jp.sum(first_contact) < 2
    # 零指令时不给奖励（站立时不应该抬脚）
    reward *= cmd_norm > 0.01
    return jp.nan_to_num(reward)


def reward_feet_phase(
    foot_pos: jax.Array,
    rz: jax.Array,
) -> jax.Array:
    """
    奖励脚部高度跟踪正弦参考轨迹。

    这是基于步态相位的奖励：脚的高度应该按正弦曲线变化。
    rz 是当前步态相位对应的目标脚高。

    参数:
      foot_pos: 脚部位置数组，shape (2, 3)
      rz:       正弦参考轨迹的脚高值，shape (2,)

    返回:
      标量奖励，范围 [0, 1]
    """
    # 脚的 z 坐标
    foot_z = foot_pos[..., -1]
    # 高度误差平方和
    error = jp.sum(jp.square(foot_z - rz))
    # 指数衰减
    reward = jp.exp(-error / 0.01)
    return jp.nan_to_num(reward)

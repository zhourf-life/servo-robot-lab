# -*- coding: utf-8 -*-
"""
mjdata_info.py — MuJoCo 初学者教程：mjdata 中 RL 训练常用信息一览

如果说 MjModel 是模型的"静态图纸"（不会变），
那么 MjData 就是仿真的"动态状态板"（每一步都在更新）：

  ┌───────────────┬────────────────────────────────────┐
  │ mjdata 成员   │ 含义                                │
  ├───────────────┼────────────────────────────────────┤
  │ time          │ 当前仿真时间（秒）                   │
  │ qpos / qvel   │ 关节位置 / 速度（RL 观测的核心）      │
  │ qacc          │ 关节加速度（正向动力学算出）          │
  │ ctrl          │ 当前施加给执行器的控制量（= 你的动作） │
  │ sensordata    │ 所有传感器读数的一维汇总数组          │
  │ xpos / xquat  │ 各 body 的全局位置 / 朝向            │
  │ site_xpos     │ 各 site 的全局位置                  │
  │ ncon/contact  │ 当前接触点数量 / 接触信息            │
  │ qfrc_bias     │ 重力+科氏力等偏置力矩（用于抵消重力）  │
  │ actuator_force│ 各执行器实际输出的力/力矩            │
  └───────────────┴────────────────────────────────────┘

重要概念（初学者最常踩的坑）：
  1. 刚创建的 MjData 是全零的！必须先调用 mj_forward() 或 mj_step()
     一次，xpos、site_xpos、sensordata 这些"派生量"才有意义。
  2. qpos/qvel 的排列由 MjModel 决定（见 mjmodel_info.py 的维度说明）。
  3. RL 环境 step() 的标准写法：
        data.ctrl[:] = action      # 写入动作
        mujoco.mj_step(model, data)  # 推进物理
        obs = data.qpos, data.qvel, ...  # 读取观测
"""

import mujoco
import numpy as np


# ==============================================================
# 1. 时间与基本状态 —— RL 观测和动作的直接来源
# ==============================================================
def demo_time_state(model: mujoco.MjModel, data: mujoco.MjData):
    """
    最核心的动态状态。RL 环境 step() 读写的基本就是这几个字段：

      time  = 当前仿真时间，每 mj_step 一次增加 model.opt.timestep
      qpos  = 广义坐标（关节位置），长度 model.nq
              注意含 free joint 时，前 7 维是 [x,y,z, qw,qx,qy,qz]
      qvel  = 广义速度，长度 model.nv
              free joint 时对应 [vx,vy,vz, wx,wy,wz]（角速度是3维，不是四元数！）
      qacc  = 广义加速度，长度 model.nv
      ctrl  = 当前控制量，长度 model.nu —— 这就是 RL 智能体的"动作"
      act   = 执行器内部状态（如气动/肌肉模型才有，通常为空）
    """
    print("=" * 60)
    print("[1] 时间与基本状态")
    print(f"  time  = {data.time:.4f} s")
    print(f"  qpos ({len(data.qpos)} 维) = {np.array2string(data.qpos, precision=4)}")
    print(f"  qvel ({len(data.qvel)} 维) = {np.array2string(data.qvel, precision=4)}")
    print(f"  qacc 前 6 维 = {np.array2string(data.qacc[:6], precision=4)}")
    print(f"  ctrl ({len(data.ctrl)} 维) = {np.array2string(data.ctrl, precision=4)}")
    print(f"  act   = {np.array2string(data.act, precision=4)}")

    # 本模型有 free joint（trunk_2_freejoint），演示如何拆出根部位姿
    free_qposadr = None
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            free_qposadr = model.jnt_qposadr[j]  # free 关节在 qpos 中的起始位置
            break
    if free_qposadr is not None:
        root_pos = data.qpos[free_qposadr:free_qposadr + 3]      # [x, y, z]
        root_quat = data.qpos[free_qposadr + 3:free_qposadr + 7]  # [qw, qx, qy, qz]
        print(f"\n  本模型含 free joint（起始索引 {free_qposadr}）：")
        print(f"    根部位置 = {np.array2string(root_pos, precision=4)} m")
        print(f"    根部四元数(qw,qx,qy,qz) = {np.array2string(root_quat, precision=4)}")
        print(f"    → 躯干高度 z = {root_pos[2]:.4f} m（站立类任务 reward 的常用项）")
    print("=" * 60)


# ==============================================================
# 2. body 的全局位姿 —— mj_forward 之后才有值
# ==============================================================
def demo_body_frames(model: mujoco.MjModel, data: mujoco.MjData):
    """
    body 的全局（世界坐标系）位置和朝向。

    注意这些不是"状态"，而是由 qpos 经正向运动学算出的"派生量"，
    所以必须先调用 mj_forward / mj_step 才有正确的值。

      xpos  = 各 body 全局位置，形状 (nbody, 3)，单位米
      xquat = 各 body 全局姿态四元数，形状 (nbody, 4)，格式 (w, x, y, z)
      xmat  = 各 body 全局姿态旋转矩阵，形状 (nbody, 9)（3x3 展平）
      xipos = 各 body 质心（惯性中心）的全局位置

    RL 中常用：读躯干的 z 高度判断是否摔倒、读姿态矩阵判断躯干是否水平等。
    """
    print("=" * 60)
    print("[2] body 全局位姿（需先 mj_forward/mj_step）")
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        print(f"  body[{i}] '{name}'")
        print(f"    xpos(位置) = {np.array2string(data.xpos[i], precision=4)}")
        # xmat 是 3x3 旋转矩阵的展平形式，reshape 成矩阵更好读
        # 判断"躯干是否直立"的常用技巧：看其局部 z 轴在世界系下的方向 xmat.reshape(3,3)[:,2]
        z_axis_world = data.xmat[i].reshape(3, 3)[:, 2]
        print(f"    局部 z 轴在世界系方向 = {np.array2string(z_axis_world, precision=3)}"
              f"（理想直立时应接近 [0,0,1]）")
    print("=" * 60)


# ==============================================================
# 3. site 的全局位姿 —— RL 任务点（如足底、末端）的常用查询
# ==============================================================
def demo_sites(model: mujoco.MjModel, data: mujoco.MjData):
    """
    site（站点）是挂在 body 上的标记点，常用来表示：
      - 足底接触点（本模型的 right_foot_bottom_tpu 等）
      - 末端执行器 / 工具点
      - IMU 安装点

      site_xpos = 各 site 全局位置 (nsite, 3)
      site_xmat = 各 site 全局姿态 (nsite, 9)

    RL 奖励函数里"脚踩在目标点"这类距离项，通常就是
    || data.site_xpos[foot_id] - target_pos || 的范数。
    """
    print("=" * 60)
    print("[3] site 全局位姿")
    for i in range(model.nsite):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i)
        print(f"  site[{i}] '{name}': xpos = "
              f"{np.array2string(data.site_xpos[i], precision=4)}")

    # 常用片段：按名字取某个 site 的位置（名字 → id → data 查询）
    target_name = model.site(0).name if model.nsite > 0 else None
    if target_name:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, target_name)
        print(f"\n  按名字查询示例：'{target_name}' 的位置 = "
              f"{np.array2string(data.site_xpos[sid], precision=4)}")
    print("=" * 60)


# ==============================================================
# 4. 传感器读数 —— sensordata 的正确读取方式
# ==============================================================
def demo_sensors(model: mujoco.MjModel, data: mujoco.MjData):
    """
    所有传感器读数汇总在 data.sensordata（一维数组，长度 model.nsensordata）。

    读取方法（配 mjmodel_info.py 的 demo_sensors 一起看）：
      model.sensor_adr[i] = 第 i 个传感器在数组中的起始下标
      model.sensor_dim[i] = 占用几个数值
      读数 = data.sensordata[adr : adr + dim]

    RL 中 sensordata 常直接拼进观测（IMU、力传感器尤其常用）。
    """
    print("=" * 60)
    print("[4] 传感器读数（sensordata）")
    print(f"  sensordata 总长度 = {model.nsensordata}")
    for i in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i)
        adr, dim = model.sensor_adr[i], model.sensor_dim[i]
        reading = data.sensordata[adr:adr + dim]
        print(f"  传感器[{i}] '{name}' dim={dim}: "
              f"{np.array2string(reading, precision=4)}")
    print("=" * 60)


# ==============================================================
# 5. 接触信息 —— 行走/抓取类任务的核心
# ==============================================================
def demo_contacts(model: mujoco.MjModel, data: mujoco.MjData):
    """
    当前时刻的接触点信息。

      data.ncon    = 接触点数量（每步都会变！）
      data.contact = 接触列表，可按下标访问每个接触点：
        .geom1 / .geom2  发生接触的两个 geom 的 id（-1 表示无）
        .dist            间距（<0 表示穿透，即正在接触）
        .pos             接触点全局位置 (3,)
        .frame           接触坐标系（9 维：法向轴 + 2 个切向轴）

    想要接触力的大小，需要调用 mj_contactForce：
      它把接触力分解到接触坐标系 [法向, 切向1, 切向2, 扭转, 滚动1, 滚动2]
      condim=3 的普通接触只有前 3 个分量有意义。

    RL 常用：奖励足底接触（支撑判断）、惩罚意外碰撞、检测摔倒。
    """
    print("=" * 60)
    print("[5] 接触信息")
    print(f"  当前接触点数量 ncon = {data.ncon}")
    wrench = np.zeros(6)  # 用于接收接触力 [法向, 切1, 切2, 扭转, 滚1, 滚2]
    for i in range(min(data.ncon, 10)):  # 只打印前 10 个，避免刷屏
        c = data.contact[i]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or f"geom{c.geom1}"
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or f"geom{c.geom2}"
        mujoco.mj_contactForce(model, data, i, wrench)
        print(f"  接触[{i}] {g1} <-> {g2}")
        print(f"    dist = {c.dist:.5f} (<0 表示穿透), pos = "
              f"{np.array2string(c.pos, precision=3)}")
        print(f"    接触力 [法向, 切1, 切2] = "
              f"{np.array2string(wrench[:3], precision=3)} N")
    print("=" * 60)


# ==============================================================
# 6. 力与力矩 —— 读懂"机器人此刻在受什么力"
# ==============================================================
def demo_forces(model: mujoco.MjModel, data: mujoco.MjData):
    """
    正向动力学算出的各种力（都按 dof/body 索引，每步更新）：

      qfrc_bias       = 重力 + 科氏力 + 离心力产生的"偏置力矩"（按 dof）
                        PD 控制里常加 ctrl += qfrc_bias 来"抵消重力"
      qfrc_passive    = 弹簧、阻尼等被动元件产生的力
      qfrc_constraint = 约束力（接触、关节限位等）
      actuator_force  = 各执行器实际输出的力/力矩（长度 nu）
                        → RL 常用它做能耗惩罚项：reward -= c * sum(f^2)
      cfrc_ext        = 各 body 受到的总外力（含接触力），(nbody, 6)
    """
    print("=" * 60)
    print("[6] 力与力矩")
    print(f"  qfrc_bias（重力/科氏补偿力矩）前 6 维 = "
          f"{np.array2string(data.qfrc_bias[:6], precision=3)}")
    print(f"  qfrc_passive 前 6 维 = "
          f"{np.array2string(data.qfrc_passive[:6], precision=3)}")
    print(f"  qfrc_constraint 前 6 维 = "
          f"{np.array2string(data.qfrc_constraint[:6], precision=3)}")
    print(f"  actuator_force = {np.array2string(data.actuator_force, precision=3)}")
    print(f"  能耗惩罚示例: sum(actuator_force^2) = "
          f"{np.sum(data.actuator_force ** 2):.4f}")
    print("=" * 60)


# ==============================================================
# 7. 仿真推进 —— step 循环与数据演变
# ==============================================================
def demo_step_loop(model: mujoco.MjModel, data: mujoco.MjData):
    """
    演示标准的仿真循环。RL 环境 step() 内部就是这个模式：
      1. 写动作到 data.ctrl
      2. mj_step 推进物理（每步 time += timestep）
      3. 读状态做观测 / 算 reward / 判断 done

    mj_step 内部顺序：正向动力学（算加速度）→ 积分（更新 qpos/qvel）
    所以 step 之后读到的 qpos/qvel 是"新时刻"的值。
    """
    print("=" * 60)
    print("[7] 仿真推进循环")

    # 重置到初始状态，再摆到 'home' 关键帧（如果模型定义了）
    mujoco.mj_resetData(model, data)
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)  # 用第 0 个 keyframe
        # ⚠️ 保持关键帧自带的 ctrl（home 姿态的电机目标）。
        # 位置执行器的 ctrl 是关节目标角，若写成 0（如膝关节 home 目标是
        # 1.26 rad 而不是 0），执行器会猛拉关节，实测 3 个控制步内
        # |qvel| 冲到 9+，演示数据完全失真。
        # （mj_resetDataKeyframe 已经把 key_ctrl 拷进 data.ctrl，这里显式
        # 写一遍只是强调"ctrl 来自关键帧"这个事实。）
        data.ctrl[:] = model.key_ctrl[0]

    print(f"  重置后: time={data.time:.3f}, 躯干高度={data.qpos[2]:.4f}")

    n_substeps = 10  # 每个策略步内推进 10 个物理步（决策频率 = 1/(timestep*10)）
    for k in range(3):  # 模拟 3 个策略决策步
        # 1. 写入动作：这里用 home 关键帧的电机目标（保持站立姿态）
        data.ctrl[:] = model.key_ctrl[0] if model.nkey > 0 else np.zeros(model.nu)
        for _ in range(n_substeps):        # 2. 推进物理
            mujoco.mj_step(model, data)
        # 3. 读取观测
        height = data.qpos[2]
        qvel_norm = np.linalg.norm(data.qvel)
        print(f"  决策步{k + 1}: time={data.time:.4f}s, "
              f"躯干高度={height:.4f} m, |qvel|={qvel_norm:.4f}")
    print("=" * 60)


# ==============================================================
# 8. 实战：从 mjdata 计算 RL 奖励项（小综合示例）
# ==============================================================
def demo_reward_recipe(model: mujoco.MjModel, data: mujoco.MjData):
    """
    综合示例：像写 Gym 环境的 reward 函数一样，用 mjdata 计算
    双足行走任务中几个最典型的奖励/惩罚项。可直接复制改造。

    常见奖励设计（以人形行走为例）：
      + 前进速度跟踪:  exp(-|v_actual - v_target|^2)
      + 存活奖励:      每步 +1（或小常数）
      - 摔倒惩罚:      躯干高度过低 / 姿态过度倾斜
      - 能耗惩罚:      sum(actuator_force^2) 或 sum(ctrl^2)
      - 动作平滑惩罚:  ||a_t - a_{t-1}||
      - 关节限位惩罚:  接近 jnt_range 边界时惩罚
    """
    print("=" * 60)
    print("[8] RL 奖励项计算示例（可直接复制到 Env 中）")

    # 取出躯干（第一个 body 或带 free joint 的 body）
    trunk_id = 1  # 本模型 body[1] = trunk_2
    height = data.xpos[trunk_id][2]
    upright = data.xmat[trunk_id].reshape(3, 3)[2, 2]  # 躯干 z 轴与世界 z 轴的点积

    # --- 1) 存活 + 姿态奖励 ---
    alive_reward = 1.0
    upright_reward = upright  # 接近 1 表示直立，接近 0 表示倒地
    print(f"  躯干高度 z = {height:.4f} m, 直立程度(躯干z轴·世界z轴) = {upright:.4f}")
    print(f"  alive_reward = {alive_reward}, upright_reward = {upright_reward:.4f}")

    # --- 2) 速度跟踪奖励（目标前进速度 0.5 m/s） ---
    # free joint 的线速度在 qvel 的前 3 维（需先找到 free joint 的 dofadr）
    v_target = 0.5
    v_actual = float(data.qvel[0])  # 简化示例：取 qvel 第一维
    vel_reward = np.exp(-abs(v_actual - v_target))
    print(f"  速度跟踪: v_actual={v_actual:.3f}, v_target={v_target}, "
          f"vel_reward={vel_reward:.4f}")

    # --- 3) 能耗惩罚 ---
    energy_penalty = float(np.sum(data.actuator_force ** 2))
    print(f"  energy_penalty = {energy_penalty:.4f}（乘以权重后从 reward 中扣除）")

    # --- 4) 摔倒判定（done 条件） ---
    is_fallen = height < 0.25 or upright < 0.7
    print(f"  done 判定: 高度<{0.25} 或 直立<{0.7} → is_fallen = {is_fallen}")
    print("=" * 60)


# ==============================================================
# 主程序：加载模型并逐个演示
# ==============================================================
if __name__ == "__main__":
    # 配置路径
    model_path = "../xmls1/scene_backlash.xml"

    # 1. 加载静态模型（MjModel，不会变）
    model = mujoco.MjModel.from_xml_path(model_path)
    # 2. 创建动态数据容器（MjData，每步更新）
    data = mujoco.MjData(model)

    # 3. 关键一步！先做一次 mj_forward：
    #    由 qpos 计算派生量（xpos/site_xpos/sensordata 等），
    #    否则这些字段全为 0，读出来会误导你
    mujoco.mj_forward(model, data)

    demo_time_state(model, data)    # 1. 时间与基本状态（qpos/qvel/ctrl）
    demo_body_frames(model, data)   # 2. body 全局位姿
    demo_sites(model, data)         # 3. site 全局位姿
    demo_sensors(model, data)       # 4. 传感器读数
    # 接触信息演示前先 reset 到 home 关键帧：默认 qpos 全 0 时机器人
    # 半埋在地面里，会打印出 dist<0 的深穿透"假接触"（实测 dist=-0.34m），
    # 与真实站立时的接触状态完全不同，容易误导
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
    demo_contacts(model, data)      # 5. 接触信息（home 姿态下）
    demo_forces(model, data)        # 6. 力与力矩
    demo_step_loop(model, data)     # 7. 仿真推进循环（会重置数据）
    # 注意：demo_step_loop 重置并推进了仿真，
    # 之后想再看派生量请重新调用 mj_forward
    mujoco.mj_forward(model, data)
    demo_reward_recipe(model, data)  # 8. RL 奖励项综合示例

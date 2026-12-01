# -*- coding: utf-8 -*-
"""
mjmodel_info.py — MuJoCo 初学者教程：mjmodel 中 RL 训练常用信息一览

MuJoCo 的核心由两部分组成：
  - model (MjModel)：模型的"静态定义"，由 XML 编译而来，不会随仿真变化
      （关节范围、执行器参数、质量、摩擦系数、时间步长等）
  - data  (MjData)： 仿真的"动态状态"，每一步都会更新
      （当前关节角度 qpos、速度 qvel、控制量 ctrl、传感器读数 sensordata 等）

RL 训练中你最常从 model 里查的信息：
  1. 维度信息（nq/nv/nu）→ 决定观测空间和动作空间的形状
  2. 关节信息（名称/类型/范围）→ 设计观测归一化、动作裁剪
  3. 执行器信息（ctrlrange/gear/kp）→ 设计动作空间的缩放和映射
  4. 质量/惯量 → domain randomization（域随机化）
  5. 传感器信息 → 知道 sensordata 里每一维是什么
  6. 仿真参数（timestep/积分器）→ 决定 sim 步频和策略控制频率

每个例子都用独立的函数包装，可在 __main__ 中逐个调用。
"""

import mujoco
import numpy as np


# ==============================================================
# 1. 维度信息 —— RL 训练中最先要看的"总账"
# ==============================================================
def demo_dimensions(model: mujoco.MjModel):
    """
    查看模型的核心维度。这些数字直接决定你 RL 环境
    observation_space 和 action_space 的形状。

    nq   = 广义坐标个数（qpos 的长度）：每个关节的角度/位置
    nv   = 广义速度个数（qvel 的长度）：铰链/滑轨关节时 nv == nq，
           有自由浮动体（free joint，7 维：3 平移 + 4 四元数）时 nv > nq
    nu   = 执行器（actuator）个数 → 动作空间维度 action_dim = nu
    na   = 关节执行器内部状态个数（较少用到）
    nbody / njnt / ngeom / nsite = 刚体/关节/几何体/站点的个数
    nsensor = 传感器个数
    """
    print("=" * 60)
    print("[1] 模型维度（决定 RL 观测/动作空间大小）")
    print(f"  nq      = {model.nq}   <- qpos 长度（关节位置）")
    print(f"  nv      = {model.nv}   <- qvel 长度（关节速度）")
    print(f"  nu      = {model.nu}   <- ctrl 长度（执行器数量 = 动作维度）")
    print(f"  nbody   = {model.nbody}   <- 刚体数量")
    print(f"  njnt    = {model.njnt}   <- 关节数量")
    print(f"  ngeom   = {model.ngeom}   <- 几何体数量")
    print(f"  nsite   = {model.nsite}   <- 站点(site)数量")
    print(f"  nsensor = {model.nsensor}   <- 传感器数量")
    print(f"\n  提示：RL 环境中常见的观测拼接方式是")
    print(f"        obs = concat(qpos[{model.nq}], qvel[{model.nv}], ctrl[{model.nu}], ...)")
    print("=" * 60)


# ==============================================================
# 2. 仿真参数 —— 时间步长、积分器、重力
# ==============================================================
def demo_simulation_params(model: mujoco.MjModel):
    """
    仿真相关的全局参数。

    timestep  = 物理仿真步长（秒）。RL 中常用 0.002~0.01。
                策略控制频率通常是 timestep 的整数倍（本项目每 10 个物理步决策一次）。
    integrator= 积分器类型（0=Euler 欧拉，2=implicitfast 隐式快速，常用于带阻尼的机器人）
    gravity   = 重力加速度向量（默认 [0, 0, -9.81]）
    nconmax   = 接触相关的分配上限（一般不直接用）
    """
    print("=" * 60)
    print("[2] 仿真参数")
    print(f"  timestep   = {model.opt.timestep} s")
    print(f"  integrator = {model.opt.integrator} (0=Euler, 1=RK4, 2=implicitfast)")
    print(f"  gravity    = {model.opt.gravity} m/s^2")
    # 与训练/部署端一致：env_base.decimation = 10，即 500Hz 物理 / 10 = 50Hz 控制
    print(f"  本项目策略每 10 个物理步决策一次（decimation=10），"
          f"控制频率 = {1.0 / (model.opt.timestep * 10):.1f} Hz")
    print("=" * 60)


# ==============================================================
# 3. 关节信息 —— 名称、类型、范围
# ==============================================================
def demo_joints(model: mujoco.MjModel):
    """
    遍历所有关节。RL 训练中关节范围（jnt_range）非常重要：
      - 观测归一化：obs = 2*(qpos - mid) / (range_max - range_min)
      - 动作映射：  把网络输出的 [-1, 1] 映射到关节物理范围

    关节类型（mjtJoint）：
      mjJNT_FREE (0)  自由关节：6 自由度，常用于浮动基座
      mjJNT_BALL (1)  球关节：3 自由度
      mjJNT_SLIDE(2)  滑动关节：1 自由度（平移，单位：米）
      mjJNT_HINGE(3)  铰链关节：1 自由度（旋转，单位：弧度）
    """
    print("=" * 60)
    print("[3] 关节信息")
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        jtype = model.jnt_type[i]  # 关节类型
        qposadr = model.jnt_qposadr[i]  # 该关节在 qpos 中的起始索引
        dofadr = model.jnt_dofadr[i]  # 该关节在 qvel 中的起始索引

        jnt_type_names = {0: "free(自由)", 1: "ball(球)", 2: "slide(滑动)", 3: "hinge(铰链)"}

        # jnt_limited: 0=无限制, 1=有限制（只有有限制的关节 jnt_range 才有意义）
        limited = model.jnt_limited[i]
        jnt_range = model.jnt_range[i]
        print(f"  关节[{i}] '{name}'")
        print(f"    类型      = {jtype} ({jnt_type_names.get(int(jtype), '?')})")
        print(f"    qpos 索引 = {qposadr}, dof 索引 = {dofadr}")
        print(f"    是否受限  = {limited}, 范围 = [{jnt_range[0]:+.4f}, {jnt_range[1]:+.4f}]"
              f" ({'弧度' if jtype == 3 else '米' if jtype == 2 else ''})")

        # RL 常用：把关节范围归一化到 [-1, 1]
        if limited == 1 and jnt_range[1] > jnt_range[0]:
            mid = 0.5 * (jnt_range[0] + jnt_range[1])
            half = 0.5 * (jnt_range[1] - jnt_range[0])
            print(f"    归一化: q_norm = (q - {mid:+.4f}) / {half:.4f}")
    print("=" * 60)


# ==============================================================
# 4. 执行器信息 —— 动作空间的关键
# ==============================================================
def demo_actuators(model: mujoco.MjModel):
    """
    遍历所有执行器（actuator）。执行器把策略输出的动作映射为力/力矩。

    RL 训练中最常用的执行器属性：
      ctrlrange  = 控制量的合法范围。动作网络通常输出 [-1,1]，再乘以 ctrlrange 映射过去
      ctrllimited= 控制量是否被限制
      gear       = 传动比（力矩缩放系数），比如齿轮箱减速比
      actuator_gainprm / actuator_biasprm = 执行器增益/偏置参数：
        - 对 position（位置伺服）执行器：gainprm[0]=kp，biasprm[1]=-kp
          控制律: force = kp * (ctrl - qpos) * gear
        - 对 motor（纯力矩）执行器：gainprm[0]=1，直接输出力矩

    ⚠️ 判断执行器类型不要看 actuator_gaintype！position 伺服的
    gaintype 同样是 0（fixed），会被误判成 motor(力矩)。
    正确做法是看 actuator_biastype（affine=1）或 gainprm/biasprm 的值。
    """
    print("=" * 60)
    print("[4] 执行器信息（RL 动作空间设计的关键）")
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        gaintype = model.actuator_gaintype[i]
        biastype = model.actuator_biastype[i]
        ctrlrange = model.actuator_ctrlrange[i]
        gear = model.actuator_gear[i][0]
        gainprm = model.actuator_gainprm[i]
        biasprm = model.actuator_biasprm[i]
        limited = model.actuator_ctrllimited[i]

        # 类型判断（按 gainprm/biasprm 的实际取值，而非 gaintype 枚举）：
        #   position 伺服: biastype=1(affine), gainprm[0]=kp>0, biasprm[1]=-kp<0
        #     force = gainprm[0]*ctrl + biasprm[1]*qpos = kp*(ctrl - qpos)
        #   motor 力矩:    gainprm[0]=1, biastype=0
        #   velocity 伺服: biastype=1, gainprm[0]=0, biasprm[2]=-kv<0
        if biastype == 1 and gainprm[0] > 0 and biasprm[1] < 0:
            act_type = "position(位置伺服)"
        elif biastype == 1 and gainprm[0] == 0 and biasprm[2] < 0:
            act_type = "velocity(速度伺服)"
        elif biastype == 0 and gainprm[0] == 1:
            act_type = "motor(力矩)"
        else:
            act_type = f"general(gaintype={int(gaintype)}, biastype={int(biastype)})"

        print(f"  执行器[{i}] '{name}'")
        print(f"    类型       = {act_type}")
        print(f"    ctrlrange  = [{ctrlrange[0]:+.4f}, {ctrlrange[1]:+.4f}], ctrllimited={limited}")
        print(f"    gear(传动比) = {gear:+.4f}")
        if act_type.startswith("position"):
            print(f"    kp(位置增益) = {gainprm[0]:.4f}  <- P 控制器增益，力矩 = kp*(ctrl - qpos)")
    print("=" * 60)


# ==============================================================
# 5. 质量与惯量 —— domain randomization 的素材
# ==============================================================
def demo_mass_inertia(model: mujoco.MjModel):
    """
    查看每个刚体（body）的质量和惯量。

    RL 训练（尤其 sim2real）中常做"域随机化"：
      训练时随机扰动 body_mass、body_inertia、dof_damping 等，
      让策略对真实世界的不确定性更鲁棒。
      随机化的前提是知道原始值 → 所以先学会查看它们。
    """
    print("=" * 60)
    print("[5] 质量与惯量（域随机化的素材）")
    print(f"  全身总质量 = {model.body_mass.sum():.4f} kg（含世界体，通常忽略 index 0）\n")
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        mass = model.body_mass[i]
        # body_inertia 是主轴惯量 (Ixx, Iyy, Izz)，单位 kg*m^2
        inertia = model.body_inertia[i]
        if mass > 0:  # 世界体(world)质量为 0，跳过
            print(f"  body[{i}] '{name}'")
            print(f"    质量   = {mass:.4f} kg")
            print(f"    主轴惯量 (Ixx, Iyy, Izz) = {np.array2string(inertia, precision=6)}")
    print("=" * 60)


# ==============================================================
# 6. 自由度(DOF)动力学参数 —— 阻尼、摩擦、armature
# ==============================================================
def demo_dof_params(model: mujoco.MjModel):
    """
    每个自由度（dof）的动力学参数。这些是仿真"手感"的核心，也是
    sim2real 间隙的主要来源之一：

      dof_damping    = 关节粘性阻尼（力矩 = -damping * qvel）
      dof_frictionloss= 库仑摩擦损失（静摩擦，需要克服的最小力矩）
      dof_armature   = 转子惯量（反映电机转子经减速比折算后的惯量）
                       armature 太小会导致仿真不稳定，太大动作会变迟钝
      jnt_stiffness  = 关节弹簧刚度（部分关节有弹簧特性时用，按关节索引而非 dof）
    """
    print("=" * 60)
    print("[6] 自由度(dof)动力学参数")
    print(f"  {'dof idx':<8} {'damping':>10} {'frictionloss':>13} {'armature':>10}")
    for i in range(model.nv):
        print(f"  {i:<8} {model.dof_damping[i]:>10.4f} "
              f"{model.dof_frictionloss[i]:>13.4f} "
              f"{model.dof_armature[i]:>10.6f}")
    # 注意：jnt_stiffness（关节弹簧刚度）是按"关节"索引的，长度为 njnt，
    # 与上面按 dof 索引的数组长度（nv）不同，因为一个 free/ball 关节占多个 dof
    if np.any(model.jnt_stiffness > 0):
        print(f"  有弹簧关节，jnt_stiffness = {model.jnt_stiffness}")
    print("  提示：sim2real 时通常对这三项做 ±10%~50% 随机化")
    print("=" * 60)


# ==============================================================
# 7. 传感器信息 —— sensordata 数组的"说明书"
# ==============================================================
def demo_sensors(model: mujoco.MjModel):
    """
    遍历所有传感器。仿真运行时，传感器读数都汇总在 data.sensordata
    这个一维数组里，本方法告诉你每一维对应哪个传感器。

    RL 中常用传感器：jointpos / jointvel / gyro / accelerometer /
    framepos / framequat / touch / force / torque 等。

    sensor_adr = 该传感器在 sensordata 中的起始索引
    sensor_dim = 该传感器占用几个数值
    即: sensordata[adr : adr+dim] 就是这个传感器的读数。
    """
    print("=" * 60)
    print("[7] 传感器信息（sensordata 数组的说明书）")
    print(f"  sensordata 总长度 = {model.nsensordata}\n")
    for i in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i)
        stype = model.sensor_type[i]  # 传感器类型枚举（mjtSensor）
        adr = model.sensor_adr[i]     # 在 sensordata 中的起始下标
        dim = model.sensor_dim[i]     # 数据维度
        # 该传感器观测的对象（某个 body/site/joint/geom）
        objid = model.sensor_objid[i]
        objtype = model.sensor_objtype[i]
        print(f"  传感器[{i}] '{name}': type={int(stype)}, dim={dim}, "
              f"sensordata[{adr}:{adr + dim}], objtype={int(objtype)}, objid={objid}")
    print("=" * 60)


# ==============================================================
# 8. 几何体与摩擦/接触参数
# ==============================================================
def demo_geoms(model: mujoco.MjModel):
    """
    遍历几何体（geom），查看摩擦系数等接触参数。

    geom_friction = (滑动摩擦, 扭转摩擦, 滚动摩擦)
    geom_condim   = 接触维度（1=仅法向, 3=滑动摩擦, 4/6=含滚动/扭转）

    RL 训练中接触参数（摩擦、solref/solimp 接触求解器参数）也是
    常见的域随机化对象，尤其对抓取、行走类任务影响巨大。
    """
    print("=" * 60)
    print("[8] 几何体与接触参数")
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        gtype = model.geom_type[i]
        friction = model.geom_friction[i]
        condim = model.geom_condim[i]
        contype = model.geom_contype[i]  # 接触位掩码（可与哪些 geom 碰撞）
        gtype_names = {0: "plane", 2: "sphere", 3: "capsule", 4: "ellipsoid",
                       5: "cylinder", 6: "box", 7: "mesh"}
        print(f"  geom[{i}] '{name if name else '(匿名)'}': "
              f"type={gtype}({gtype_names.get(int(gtype), '?')}), "
              f"condim={condim}, contype={contype}, "
              f"friction=(滑动{friction[0]:.3f}, 扭转{friction[1]:.3f}, 滚动{friction[2]:.3f})")
    print("=" * 60)


# ==============================================================
# 9. 关键帧（keyframe）—— 环境重置的初始姿态
# ==============================================================
def demo_keyframes(model: mujoco.MjModel):
    """
    查看 XML 中定义的 keyframe。每个 keyframe 记录了一组初始状态
    （qpos、qvel、ctrl），环境 reset() 时常用来初始化机器人姿态。

    典型 RL 环境写法：
        mujoco.mj_resetDataKeyframe(model, data, key_id)  # 重置到某个关键帧
    """
    print("=" * 60)
    print("[9] 关键帧（keyframe）")
    for i in range(model.nkey):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, i)
        qpos = model.key_qpos[i]  # 该关键帧的初始关节位置
        qvel = model.key_qvel[i]  # 该关键帧的初始关节速度
        ctrl = model.key_ctrl[i]  # 该关键帧的初始控制量
        print(f"  keyframe[{i}] '{name}':")
        print(f"    qpos = {np.array2string(qpos, precision=4)}")
        print(f"    qvel = {np.array2string(qvel, precision=4)}")
        print(f"    ctrl = {np.array2string(ctrl, precision=4)}")
    if model.nkey == 0:
        print("  （本模型未定义 keyframe，reset 时使用 XML 中的默认初始姿态）")
    print("=" * 60)


# ==============================================================
# 10. 实战：从 model 属性推导 RL 空间定义（小综合示例）
# ==============================================================
def demo_rl_space_recipe(model: mujoco.MjModel):
    """
    综合示例：像写 Gym 环境一样，用 model 属性推导观测/动作空间。
    这段代码可以直接复制到你的 Env 类里。
    """
    print("=" * 60)
    print("[10] RL 空间定义小综合（可直接复制到 Env 中）")

    # --- 动作空间：执行器数量 x ctrlrange ---
    action_dim = model.nu
    action_low = model.actuator_ctrlrange[:, 0].astype(np.float32)
    action_high = model.actuator_ctrlrange[:, 1].astype(np.float32)
    print(f"  action_space = Box(low={action_low}, high={action_high})")
    print(f"    （若网络输出 [-1,1]，可用 0.5*(high-low)*a + 0.5*(high+low) 映射回物理范围）")

    # --- 观测空间：典型拼接 qpos + qvel（可按需增删） ---
    obs_dim = model.nq + model.nv
    print(f"  obs_dim = nq + nv = {model.nq} + {model.nv} = {obs_dim}")
    print(f"    obs[:nq]      = data.qpos  （关节位置）")
    print(f"    obs[nq:nq+nv] = data.qvel  （关节速度）")
    if model.nsensor > 0:
        print(f"    也可追加 data.sensordata[{model.nsensordata}] （传感器读数）")

    # --- 归一化观测（用关节范围） ---
    limited = model.jnt_limited.astype(bool)
    jnt_range = model.jnt_range[limited]
    if len(jnt_range) > 0:
        mid = 0.5 * (jnt_range[:, 0] + jnt_range[:, 1])
        half = 0.5 * (jnt_range[:, 1] - jnt_range[:, 0])
        print(f"  有 {len(jnt_range)} 个受限关节可用于归一化：q_norm = (q - mid) / half")
    print("=" * 60)


# ==============================================================
# 主程序：加载模型并逐个演示
# ==============================================================
if __name__ == "__main__":
    # 配置路径（相对本文件的上一级目录下的 xmls 文件夹）
    model_path = "../xmls1/scene_backlash.xml"

    # 1. 加载模型：from_xml_path 会解析 XML 并编译成 MjModel
    model = mujoco.MjModel.from_xml_path(model_path)
    # 2. 创建数据容器：MjData 分配所有仿真状态缓冲区（初始状态为模型的默认位姿）
    data = mujoco.MjData(model)
    # 3. mj_forward 计算一次正向动力学，填充 data 中的派生量
    #    （如 body 全局位置 data.xpos、site 位置 data.site_xpos 等）
    #    注意：这些属于 data 而非 model，这里只是让后续查询有值可看
    mujoco.mj_forward(model, data)

    demo_dimensions(model)       # 1. 维度信息
    demo_simulation_params(model)  # 2. 仿真参数
    demo_joints(model)           # 3. 关节信息
    demo_actuators(model)        # 4. 执行器信息
    demo_mass_inertia(model)     # 5. 质量与惯量
    demo_dof_params(model)       # 6. dof 动力学参数
    demo_sensors(model)          # 7. 传感器信息
    demo_geoms(model)            # 8. 几何体与接触参数
    demo_keyframes(model)        # 9. 关键帧
    demo_rl_space_recipe(model)  # 10. RL 空间定义综合示例

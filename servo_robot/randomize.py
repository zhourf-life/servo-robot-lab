# Copyright 2025 DeepMind Technologies Limited
# Copyright 2025 Antoine Pirrone - Steve Nguyen
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Domain randomization for the Open Duck Mini V2 environment. (based on Berkeley Humanoid)"""

# ===== 导入依赖库 =====
# jax: Google 的高性能数值计算库，支持自动求导和 GPU/TPU 加速
# mjx: MuJoCo XLA，是 MuJoCo 物理引擎的 JAX 版本，可在 GPU 上并行仿真多个环境
# jax.numpy (jp): JAX 版本的 numpy，API 与 numpy 基本一致，但支持 JIT 编译和自动并行
import jax
from mujoco import mjx
import jax.numpy as jp

# ===== 默认 ID（仅作兜底）=====
# 正式使用时应由调用方（main.py）按名称查询后通过参数注入，
# 避免 XML 结构变化后随机化错对象。
DEFAULT_FLOOR_GEOM_ID = 0
DEFAULT_TORSO_BODY_ID = 1


def domain_randomize(
    model: mjx.Model,
    rng: jax.Array,
    floor_geom_id: int = DEFAULT_FLOOR_GEOM_ID,
    torso_body_id: int = DEFAULT_TORSO_BODY_ID,
    foot_geom_ids: tuple = (),
):
    """域随机化（Domain Randomization）函数。

    作用：在强化学习训练时，对物理仿真模型的各项参数进行随机扰动，
    使训练出来的策略（policy）能适应不同物理条件，从而在真实机器人上
    也能稳定工作（缩小 "sim-to-real" 仿真到现实的差距）。

    参数:
        model: mjx.Model - MuJoCo XLA 物理模型，包含机器人的所有物理参数
        rng: jax.Array - 随机数生成器的种子（random number generator key），
                         JAX 中随机数生成需要显式传入 key 以保证可复现性
        floor_geom_id: 地面 geom 的 ID（调用方按名称查询后注入）
        torso_body_id: 躯干 body 的 ID（调用方按名称查询后注入）
        foot_geom_ids: 脚掌碰撞 geom 的 ID 元组（left/right_foot_bottom_tpu），
                       调用方按名称查询后注入；接触有效摩擦由地面×脚掌共同决定，
                       只随机化地面等于只覆盖了一半（TPU 鞋底磨损/沾灰会显著降低 μ）

    返回:
        model: 随机化后的新模型
        in_axes: 指定哪些字段在 batch 维度上变化，用于后续 vmapped 操作
    """

    # ===== 以下被注释掉的代码是早期硬编码的关节地址，现已改为自动计算 =====
    # _dof_addr=jp.array([6,8,10,12,14,16,18,20,22,24])
    # _joint_addr=jp.array([7,9,11,13,15,17,19,21,23,25])

    # ===== 定位需要随机化的执行器关节自由度 =====
    # actuator_trnid[:, 0] 直接给出执行器驱动的关节 ID，形状固定为 (nu,)，
    # 同时排除不参与执行器随机化的 backlash 关节。
    jnt_id = jp.asarray(model.actuator_trnid[:, 0], dtype=jp.int32)

    # 全部使用 JAX 数组索引，避免 JIT 追踪时 NumPy 索引触发 TracerArrayConversionError。
    dof_addr = jp.asarray(model.jnt_dofadr)[jnt_id]
    """
    model.jnt_qposadr[joint_id]
    输入：joint_id，输出：该关节在 qpos 向量 里的起始下标。
    qpos 是广义位置向量，不同关节占用 qpos 长度不一样：
        hinge/slide：占 1 个 qpos
        ball：占 4 个 qpos（四元数）
        free：占 7 个 qpos（3 位置 + 4 四元数）
    ⚠️注意：qpos 维度 ≠ dof 维度！
        qvel 和 dof 一一对应：qvel[dof_id]就是该自由度速度。
        qpos 不是和 dof 一一对应，旋转用四元数，所以长度更大。
    记忆口诀：
        jnt_xxx 数组：索引 = joint_id；
        dof_xxx 数组：索引 = dof_id；
        jnt_dofadr：joint → 第一个 dof；
        dof_jntid：dof → 归属 joint。
    """

    # ===== 定义随机化动力学参数的函数 =====
    # @jax.vmap: 这是 JAX 的"向量化映射"装饰器，能把针对单个样本的函数
    # 自动转换为对 batch 中每个样本并行执行的函数。
    # 例如：rng 形状是 (num_envs, 2) 时，vmap 会让每个环境各自独立随机化参数，
    # 这样所有并行环境都拥有不同的物理参数，提高策略的泛化能力。
    @jax.vmap
    def rand_dynamics(rng):
        # ----- 1. 地面摩擦系数随机化 -----
        # U(a, b) 表示 [a, b] 区间上的均匀分布
        # 原始注释: Floor friction: =U(0.4, 1.0)
        # jax.random.split: 从一个 key 分裂出两个独立的 key，保证随机数流不重复
        rng, key = jax.random.split(rng)
        # model.geom_friction: 形状 (ngeom, 3)，每行是 (slidingfriction, torsionalfriction, rollingfriction)
        # 这里只修改第 0 个 geom（地面）的第 0 列（滑动摩擦系数）
        # .at[...].set(...): JAX 不可变数组的"原地修改"语法，实际返回一个新数组
        geom_friction = model.geom_friction.at[floor_geom_id, 0].set(
            jax.random.uniform(key, minval=0.5, maxval=1.0)  # was 0.4, 1.0
        )

        # ----- 1b. 脚掌 geom 摩擦系数随机化 -----
        # MuJoCo 接触的滑动摩擦取两接触 geom 摩擦系数的组合（combine 规则），
        # 地面 μ 和脚掌 μ 各占一半影响：只随机化地面时，TPU 鞋底磨损
        # （新鞋底 μ≈1.0 → 磨损/沾灰后 ≈0.5-0.6）在仿真里完全没有覆盖，
        # 策略学到的蹬地力在真机上会偏大 → 打滑。
        # 范围 U(0.6, 1.0)：TPU 新的 μ≈1.0，磨损后最低约 0.5-0.6。
        # 只作用在这 2 个碰撞 geom（其余 geom 均为 contype=0 纯视觉，不参与碰撞）。
        # 注：backlash 关节的 frictionloss 保持 0 不随机化 —— backlash 是
        # 模拟齿轮回差的虚拟关节（range=±0.5°，间隙内不应有额外阻力），
        # 执行器关节的 frictionloss 已覆盖真实关节摩擦。
        if foot_geom_ids:
            rng, key = jax.random.split(rng)
            # foot_geom_ids 是调用方注入的 Python 元组（静态值），可安全转成
            # JAX 数组做高级索引：.at[ids, 0].set(vals) 一次性更新所有脚掌行
            foot_ids = jp.asarray(foot_geom_ids, dtype=jp.int32)
            foot_friction = jax.random.uniform(
                key, shape=(len(foot_geom_ids),), minval=0.6, maxval=1.0
            )
            geom_friction = geom_friction.at[foot_ids, 0].set(foot_friction)

        # ----- 2. 关节静态摩擦损耗（frictionloss）随机化 -----
        # 原始注释: Scale static friction: *U(0.9, 1.1)
        # sim2real 建议扩到 ±15%：ST3215 舵机齿轮磨损、润滑老化导致的
        # 摩擦变化实际可能超过 ±10%（U(0.85, 1.15)）
        rng, key = jax.random.split(rng)
        # model.dof_frictionloss: 每个 DOF 的静态摩擦力矩（关节静止时的阻力）
        # model.geom_friction（接触摩擦）
        #     对应 XML <geom friction="mu_tang, mu_roll, mu_twist">
        #     只有两个几何体发生接触碰撞的时候才参与计算。
        #     地面 geom 和机器人脚掌 geom 相撞，求解器用两者摩擦系数算出最大切向接触力：\(F_{max}=\mu \cdot F_{normal}\)，摩擦力正比于法向压力，标准库仑接触摩擦MuJoCo。
        #     只作用在接触点，不影响关节内部。
        #     域随机化改地面滑不滑、脚抓地力，改这个。

        #     例子：四足机器人脚踩地面打滑，调geom_friction[地面,0]、geom_friction[脚掌,0]。
        # model.nu: 执行器（actuator）数量，这里用作随机数 shape
        frictionloss = model.dof_frictionloss[dof_addr] * jax.random.uniform(
            key, shape=(model.nu,), minval=0.85, maxval=1.15  # was 0.9, 1.1
        )
        """
        model.dof_frictionloss（关节内部摩擦损失）
        数组索引是 dof_id，每个动力学自由度单独一个值。
        XML：<joint type="hinge" frictionloss="0.02"/>；编译器会把 joint 的 frictionloss 复制到该 joint 对应的全部 dof 的dof_frictionloss中。
        ✅不需要任何 geom 碰撞接触；哪怕机器人悬浮在空中，关节转动就会受到这个摩擦。
        物理含义：克服关节干摩擦需要的最小力 / 力矩阈值。
            作用在 dof 上的合力矩绝对值 < dof_frictionloss[dof_id] → 关节直接锁死不动（stiction 静摩擦）。
            力矩超过阈值，关节开始运动。
        单位：
            hinge/revolute 旋转 dof：单位 N・m（牛米，力矩）
            slide/prismatic 平移 dof：单位 N（牛顿，力）
        """
        # 把新的 frictionloss 写回对应 DOF 的位置
        dof_frictionloss = model.dof_frictionloss.at[dof_addr].set(frictionloss)

        # ----- 3. 关节电枢（armature）随机化 -----
        # 原始注释: Scale armature: *U(1.0, 1.05)
        # armature: 电机转子等效到关节端的附加转动惯量，模拟电机惯量
        rng, key = jax.random.split(rng)
        armature = model.dof_armature[dof_addr] * jax.random.uniform(
            key, shape=(model.nu,), minval=1.0, maxval=1.05
        )
        dof_armature = model.dof_armature.at[dof_addr].set(armature)

        # ----- 3b. 关节速度阻尼（dof_damping）随机化 -----
        # damping 是粘滞阻尼：τ = -c·q̇，与 frictionloss（静摩擦阈值）互补 ——
        # 低速时 frictionloss 主导，高速时 damping 主导。
        # XML 中 sts3215 关节 damping=0.56 不小：行走关节速度 0-5 rad/s 时
        # 0.56×5=2.8 N·m，远大于 frictionloss，是高速区阻力的主要来源。
        # ST3215 输出轴轴承/密封圈的粘滞阻力受温度、润滑状态影响，波动比
        # 静摩擦更大，故 ±20%（U(0.8, 1.2)），比 frictionloss 的 ±15% 稍宽。
        # 只作用在执行器关节（dof_addr 来自 actuator_trnid，天然排除 backlash
        # 关节——其 damping=0.01 仅为让回差效应纯粹，随机化无意义）。
        rng, key = jax.random.split(rng)
        damping = model.dof_damping[dof_addr] * jax.random.uniform(
            key, shape=(model.nu,), minval=0.8, maxval=1.2
        )
        dof_damping = model.dof_damping.at[dof_addr].set(damping)

        # ===== 4. 躯干质心位置（center of mass）随机扰动 =====
        # 原始注释: Jitter center of mass positiion: +U(-0.05, 0.05)
        # 即在原质心位置基础上加一个三维扰动向量，每个分量范围 [-0.02, 0.02]
        # （小型双足机器人，±0.05m 过大，先用 ±0.02m；应结合真机实测再调整）
        rng, key = jax.random.split(rng)
        dpos = jax.random.uniform(key, (3,), minval=-0.02, maxval=0.02)
        # model.body_ipos: 每个 body 的惯性坐标系原点（即质心）相对于 body frame 的位置
        body_ipos = model.body_ipos.at[torso_body_id].set(
            model.body_ipos[torso_body_id] + dpos
        )

        # ----- 5. 所有连杆质量（link mass）整体缩放，并同步旋转惯量 -----
        # 原始注释: Scale all link masses: *U(0.9, 1.1)
        # 给每个 body 的质量乘上一个独立随机系数 [0.9, 1.1]。
        # 质量与惯量是相互关联的物理参数：质量变化时惯量必须按同一比例缩放，
        # 否则刚体动力学模型不一致（质量变 10% 而惯量不变）。
        rng, key = jax.random.split(rng)
        # model.nbody: body 的总数
        dmass = jax.random.uniform(key, shape=(model.nbody,), minval=0.9, maxval=1.1)
        # model.body_mass: 每个 body 的质量数组
        body_mass = model.body_mass.at[:].set(model.body_mass * dmass)
        # model.body_inertia: 每个 body 在惯性系下的主转动惯量，shape (nbody, 3)
        # 按相同比例同步缩放，保持质量分布近似不变
        body_inertia = model.body_inertia.at[:].set(
            model.body_inertia * dmass[:, None]
        )

        # ----- 6. 躯干质量额外扰动（同步躯干惯量）-----
        # 原始注释: Add mass to torso: +U(-0.2, 0.2)
        # 在上一步（整体质量缩放）基础上，再给躯干单独加上一个 [-0.1, 0.1] 的
        # 质量偏移（模拟负载/装配误差）。
        # ⚠️ 惯量必须基于"已经整体缩放过的 body_inertia"再缩放，否则第 5 步的
        # 整体随机化对躯干惯量的影响会被这里用原始 model.body_inertia 覆盖掉。
        rng, key = jax.random.split(rng)
        dmass_torso = jax.random.uniform(key, minval=-0.1, maxval=0.1)  # was -0.2, 0.2
        torso_mass_old = body_mass[torso_body_id]
        torso_mass_new = torso_mass_old + dmass_torso
        torso_inertia_scale = torso_mass_new / torso_mass_old
        body_inertia = body_inertia.at[torso_body_id].set(
            body_inertia[torso_body_id] * torso_inertia_scale
        )
        body_mass = body_mass.at[torso_body_id].set(torso_mass_new)

        # ----- 8. 执行器 PD 控制器的 P 增益（KP）随机化 -----
        # 原始注释: Randomize KP
        # KP 是 PD 控制器中的比例增益，影响关节 stiffness（刚度）
        rng, key = jax.random.split(rng)
        factor = jax.random.uniform(
            key, shape=(model.nu,), minval=0.9, maxval=1.1
        )  # was 0.8, 1.2
        # model.actuator_gainprm: 执行器增益参数，第 0 列通常是 KP
        current_kp = model.actuator_gainprm[:, 0]
        # 更新增益参数（force = kp * (target - qpos)）
        actuator_gainprm = model.actuator_gainprm.at[:, 0].set(current_kp * factor)
        # model.actuator_biasprm: 执行器偏置参数，第 1 列通常是 -kp（位置反馈）
        # 同步更新 bias，保证 PD 控制器力矩计算一致
        actuator_biasprm = model.actuator_biasprm.at[:, 1].set(-current_kp * factor)

        # 返回所有被随机化后的参数，后续会写入新模型
        # 注：不再随机化 qpos0 —— EnvMain.reset() 使用 home 关键帧的显式 qpos
        # 初始化并自行生成随机初始姿态，model.qpos0 的扰动不会生效
        return (
            geom_friction,
            body_ipos,
            dof_frictionloss,
            dof_damping,
            dof_armature,
            body_mass,
            body_inertia,
            actuator_gainprm,
            actuator_biasprm,
        )

    # ===== 调用 rand_dynamics 进行批量随机化 =====
    # 因为 rand_dynamics 被 @jax.vmap 装饰，传入一个 batched rng
    # （形状为 (num_envs, 2)）即可一次性生成 num_envs 套不同的随机参数
    (
        friction,
        body_ipos,
        frictionloss,
        damping,
        armature,
        body_mass,
        body_inertia,
        actuator_gainprm,
        actuator_biasprm,
    ) = rand_dynamics(rng)

    # ===== 构建 in_axes（指定哪些字段在 batch 维度上变化）=====
    # in_axes 是后续使用 jax.vmap 时的重要参数：它告诉 vmap 对哪些输入字段做 batch 映射。
    # 先把整个 model 树的所有字段都设为 None（表示不沿 batch 维映射）
    in_axes = jax.tree_util.tree_map(lambda x: None, model)
    # 然后只对被随机化的字段标记 0（表示沿第 0 维即 batch 维做映射）
    # 这样后续的 vmap 操作就能正确处理这些 batch 化的字段
    in_axes = in_axes.tree_replace(
        {
            "geom_friction": 0,
            "body_ipos": 0,
            "dof_frictionloss": 0,
            "dof_damping": 0,
            "dof_armature": 0,
            "body_mass": 0,
            "body_inertia": 0,
            "actuator_gainprm": 0,
            "actuator_biasprm": 0,
        }
    )

    # ===== 用随机化后的参数替换原模型中的对应字段 =====
    # mjx.Model 是一个 pytree（树结构），可以用 tree_replace 批量更新多个字段
    # 注意：因为 friction 等已经是 batched 的（形状 (num_envs, ...)），
    # 替换后 model 中这些字段也会变成 batched，从而支持并行仿真
    model = model.tree_replace(
        {
            "geom_friction": friction,
            "body_ipos": body_ipos,
            "dof_frictionloss": frictionloss,
            "dof_damping": damping,
            "dof_armature": armature,
            "body_mass": body_mass,
            "body_inertia": body_inertia,
            "actuator_gainprm": actuator_gainprm,
            "actuator_biasprm": actuator_biasprm,
        }
    )

    # 返回随机化后的 model 和 in_axes（in_axes 用于后续 vmap 步进仿真）
    return model, in_axes

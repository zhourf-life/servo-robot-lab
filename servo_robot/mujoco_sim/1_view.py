import os
import sys

import mujoco
import mujoco.viewer as viewer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from servo_robot import constants as C  # noqa: E402  默认站立姿态统一由 constants.py 管理


def place_on_ground(model, data):
    """把机器人抬到刚好站在地面上（消除初始穿透，避免接触弹飞）"""
    mujoco.mj_forward(model, data)
    # 找到所有碰撞几何体的最低点
    min_z = min(
        data.geom_xpos[i, 2] - model.geom_rbound[i]
        for i in range(model.ngeom)
        if model.geom_contype[i] or model.geom_conaffinity[i]
    )
    # 抬高基座，让最低点刚好离地 2mm
    data.qpos[2] += -min_z + 0.002
    data.qvel[:] = 0  # 清零初速度
    mujoco.mj_forward(model, data)


def build_init_qpos(model):
    """按 constants.py 组装初始 qpos（与 env_main._build_init_qpos 同一逻辑）。"""
    data = mujoco.MjData(model)
    data.qpos[:] = 0
    base_addr = model.joint(C.FLOATING_BASE_NAME).qposadr[0]
    data.qpos[base_addr: base_addr + 3] = C.INIT_BASE_POS
    data.qpos[base_addr + 3: base_addr + 7] = C.INIT_BASE_QUAT
    for i, name in enumerate(C.JOINTS_ORDER):
        adr = model.joint(name).qposadr[0]
        data.qpos[adr] = C.DEFAULT_ACTUATOR[i]
        try:  # 回差模型中存在被动 _backlash 关节
            bl = model.joint(name + "_backlash")
            data.qpos[bl.qposadr[0]] = C.DEFAULT_BACKLASH[i]
        except KeyError:
            pass
    return data


def show_robot_stand():
    # 1. 加载MuJoCo模型（替换为你的scene.xml路径）
    # model_path = "../xmls/scene.xml"
    model_path = "../xmls/scene_backlash.xml"
    try:
        model = mujoco.MjModel.from_xml_path(model_path)
        data = build_init_qpos(model)
    except Exception as e:
        print(f"加载模型失败：{e}")
        return

    # 关闭机器人自身零件间的碰撞
    # 原因：CAD装配中互相贴合的零件网格（电池盒、电池等）被MuJoCo当成碰撞对，
    # 内部产生数百牛的虚假接触力，导致机器人原地抖动、打转
    # 位掩码设计：地面(2,1)，机器人(1,2) -> 机器人-机器人不碰撞，机器人-地面碰撞
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    for i in range(model.ngeom):
        if i == floor_id:
            model.geom_contype[i] = 2
            model.geom_conaffinity[i] = 1
        else:
            model.geom_contype[i] = 1
            model.geom_conaffinity[i] = 2

    # 2. 抬到地面并站稳
    place_on_ground(model, data)

    # 3. 预热仿真几步，让机器人稳定在地面
    # 位置执行器的 ctrl 是关节目标角（rad）。home 关键帧已从 XML 迁出到
    # constants.py（DEFAULT_ACTUATOR = 直立站立姿态），ctrl 必须与之
    # 一致，否则机器人会被拉向错误姿态
    data.ctrl[:] = C.DEFAULT_ACTUATOR
    for _ in range(500):
        mujoco.mj_step(model, data)

    # 3. 启动被动模式仿真（launch_passive）
    # passive模式：仅运行物理仿真，无主动控制，机器人自然站立
    with viewer.launch_passive(model, data) as v:
        v.cam.distance = 3
        v.cam.lookat = [0, 0, 0.3]
        v.cam.azimuth = -75  # 方位角：135°=左后方（0°=正前方，90°=正左方，180°=正后方）
        print("仿真已启动，关闭窗口退出...")
        # 循环运行仿真，直到关闭窗口
        while v.is_running():
            # 单步运行物理仿真（本项目 timestep=0.002，即 500Hz）
            mujoco.mj_step(model, data)
            # 同步可视化窗口
            v.sync()


if __name__ == "__main__":
    show_robot_stand()


"""
run：
- cd mujoco_sim
- mjpython 1_view.py
"""

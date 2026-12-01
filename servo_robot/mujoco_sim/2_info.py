import mujoco
import numpy as np
from xml.etree import ElementTree as ET


class RobotStaticInfo:
    """
    机器人静态信息获取类（适配MuJoCo 3.5.0，仅依赖model和data）
    所有方法均基于MuJoCo的model（模型定义）和data（仿真数据）获取静态属性
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, xml_path: str = None):
        self.model = model
        self.data = data
        self.xml_path = xml_path  # 可选：传入robot.xml路径，用于解析class等XML属性
        self.xml_tree = None
        if xml_path:
            self.xml_tree = ET.parse(xml_path)

    # -------------------------- 1. 关节静态信息 --------------------------
    def get_all_joint_names(self) -> list:
        """获取所有关节名称列表"""
        joint_names = []
        for i in range(self.model.njnt):
            joint_name = self.model.joint(i).name
            joint_names.append(joint_name)
            print(f"{i} jointname={joint_name}")
        return joint_names

    def get_joint_limits(self):
        """获取指定关节的角度范围（min, max），单位：弧度"""
        for i in range(self.model.njnt):
            print(f"{i} jnt_range={self.model.jnt_range[i]}")

    def get_joint_type(self):
        for k in range(self.model.njnt):
            print(f"{k} jnt_type={self.model.jnt_type[k]}")

    def get_joint_damping_stiffness(self):
        """获取每个关节的阻尼和刚度值（适配MuJoCo 3.5.0）

        注意：dof_damping 按 dof 索引（free/ball 关节占多个 dof），
        jnt_stiffness 按关节索引，两者索引体系不同，不能拿 jnt id
        直接去索引 dof 数组（本模型 njnt=25、nv=30，会错位）。
        这里通过 jnt_dofadr 把关节映射到它的 dof 再读阻尼。
        """
        jnt_type_ndof = {0: 6, 1: 3, 2: 1, 3: 1}  # free/ball/slide/hinge 的 dof 数
        for j_id in range(self.model.njnt):
            dofadr = self.model.jnt_dofadr[j_id]
            ndof = jnt_type_ndof.get(int(self.model.jnt_type[j_id]), 1)
            damping = self.model.dof_damping[dofadr:dofadr + ndof]
            stiffness = self.model.jnt_stiffness[j_id]
            print(f"{j_id} dofadr={dofadr} damping={list(damping)} stiffness={stiffness}")


    # -------------------------- 2. 执行器静态信息（核心修复） --------------------------
    def get_all_actuator_names(self):
        """获取所有执行器名称列表"""
        actuator_names = []
        for i in range(self.model.nu):
            actuator_name = self.model.actuator(i).name
            actuator_names.append(actuator_name)
            print(f"{i} actuatorname={actuator_name}")


    def get_actuator_params(self):
        """获取执行器参数（适配MuJoCo 3.5.0）"""
        for a_id in range(self.model.nu):
            ctrlrange = self.model.actuator(a_id).ctrlrange
            print(f"{a_id} ctrlrange={ctrlrange}")
            # 获取kp
            kp = self.model.actuator_gainprm[a_id, 0]
            print(f"{a_id} kp={kp}")

    # -------------------------- 3. 身体/几何静态信息 --------------------------
    def get_body_names(self) -> list:
        """获取所有身体（body）名称列表"""
        body_names = []
        for i in range(self.model.nbody):
            body_name = self.model.body(i).name
            print(f"{i} bodyname={body_name}")
            body_names.append(body_name)
        return body_names

    def get_body_pos(self, body_name: str) -> np.ndarray:
        """获取指定身体的全局位置（静态初始位置）"""
        b_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if b_id == -1:
            raise ValueError(f"身体{body_name}不存在")
        return self.data.xpos[b_id].copy()

    def get_geom_friction(self, geom_name: str) -> tuple:
        """获取指定几何（geom）的摩擦系数（sliding, torsional, rolling）"""
        g_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if g_id == -1:
            raise ValueError(f"几何{geom_name}不存在")
        return (
            self.model.geom_friction[g_id][0],
            self.model.geom_friction[g_id][1],
            self.model.geom_friction[g_id][2]
        )

    def get_model_frictionloss(self):
        print("model_frictionloss (dof_frictionloss，按 dof 索引)")
        for idx, fr in enumerate(self.model.dof_frictionloss):
            print(f"{idx} fr={fr}")

    # -------------------------- 4. 质量/惯性静态信息 --------------------------
    def get_robot_total_mass(self) -> float:
        """获取机器人总质量（kg）"""
        mass = self.model.body_mass.sum()
        print(f"mass={mass}")
        return mass

    def get_body_inertia(self, body_name: str) -> np.ndarray:
        """获取指定身体的惯性矩阵（3x3）"""
        b_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if b_id == -1:
            raise ValueError(f"身体{body_name}不存在")
        inertia_6d = self.model.body_inertia[b_id]
        inertia_mat = np.array([
            [inertia_6d[0], inertia_6d[3], inertia_6d[4]],
            [inertia_6d[3], inertia_6d[1], inertia_6d[5]],
            [inertia_6d[4], inertia_6d[5], inertia_6d[2]]
        ])
        return inertia_mat

    # -------------------------- 5. 坐标系/站点静态信息 --------------------------
    def get_site_names(self) -> list:
        """获取所有站点（site）名称（对应Onshape的Frame）"""
        site_names = []
        for i in range(self.model.nsite):
            site_name = self.model.site(i).name
            site_names.append(site_name)
            print(f"{i} sitename={site_name}")
        return site_names

    def get_site_pos(self) :
        """获取指定站点的全局位置（静态初始位置）"""
        for i in range(self.model.nsite):
            site_xposi = self.data.site_xpos[i].copy()
            print(f"{i} site_xposi={site_xposi}")




# -------------------------- 使用示例（适配MuJoCo 3.5.0） --------------------------
if __name__ == "__main__":
    # 配置路径（替换为你的实际路径）
    model_path = "../xmls1/scene_backlash.xml"

    # 1. 加载模型和数据
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    # 2. 初始化静态信息类（传入XML路径，用于解析执行器class）
    robot_info = RobotStaticInfo(model, data, xml_path=model_path)

    # 3. 获取所有关节名称
    robot_info.get_all_joint_names()

    # 获取所有关节限制
    robot_info.get_joint_limits()

    # 获取所有关节阻尼和刚度
    robot_info.get_joint_damping_stiffness()

    # 获取所有执行器名称
    robot_info.get_all_actuator_names()

    # 获取所有执行器参数
    robot_info.get_actuator_params()

    # 获取所有身体名称
    robot_info.get_body_names()


    robot_info.get_robot_total_mass()

    robot_info.get_site_names()

    robot_info.get_site_pos()

    robot_info.get_joint_type()

    robot_info.get_model_frictionloss()
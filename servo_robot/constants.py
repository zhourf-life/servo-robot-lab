from etils import epath

ROOT_PATH = epath.Path(__file__).parent

XML_PATH = ROOT_PATH / 'xmls'
XML_SCENE= XML_PATH / "scene.xml"
XML_SCENE_BACKLASH= XML_PATH / "scene_backlash.xml"

# 浮动基座joint名
FLOATING_BASE_NAME = "trunk_freejoint"
# 两脚底传感器
FEET_POS_SENSOR = ["sensor_left_foot_pos","sensor_right_foot_pos"]
# 陀螺仪传感器
GYRO_SENSOR = "sensor_gyro"
# 重力传感器
GRAVITY_SENSOR = "sensor_upvector"
# 全局线速度传感器
GLOBAL_LINVEL_SENSOR = "sensor_global_linvel"
# 全局角速度传感器
GLOBAL_ANGVEL_SENSOR = "sensor_global_angvel"
# 本地线速度传感器
LOCAL_LINVEL_SENSOR = "sensor_local_linvel"
# 本地角速度传感器
ACCELEROMETER_SENSOR = "sensor_accelerometer"

# 根body名
ROOT_BODY = "trunk"
# IMU传感器名
IMU_NAME= "site_imu"
# 两脚底site名
FEET_SITES = [
    "site_left_foot",
    "site_right_foot",
]
# 两脚底全局线速度传感器
FEET_GLOBAL_LINVEL_SENSOR = [
    "sensor_left_foot_global_linvel",
    "sensor_right_foot_global_linvel",
]
# 地板geom名
FLOOR_GEOM_NAME = "floor"
# 两脚底geom名  主要是判断跟地板碰撞了
FEET_GEOMS = ["left_foot_bottom_tpu","right_foot_bottom_tpu"]

# 所有的关节，两条腿，12个
JOINTS_ORDER = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_foot_pitch",
    "left_foot_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_foot_pitch",
    "right_foot_roll"
]

# ===== 默认直立站立姿态（原 XML home 关键帧，迁至 Python 侧统一管理）=====
# 训练端（env_main）与推理端（mujoco_info_base）共用，避免两份 XML keyframe 手工同步
#
# 关节 0 位即 CAD 装配中的直立站立（Onshape 里所有关节为 0，双腿完全伸直）。
# 但 onshape-to-robot 导出时把 CAD 的竖直轴映射到了 MJCF 的 -x：
# 单位四元数下腿沿 -x 水平前伸、IMU upvector 也指向 -x，而 MuJoCo 重力沿 -z。
# 因此浮动基座初始朝向必须补一个绕 y 轴 -90° 的旋转，把"腿朝下"从 -x 对齐到 -z。
# （site_imu 的 quat 已在 XML 中同步修正，保证 upvector 旋转后指向世界 +z。）
# 该姿态经 5s 沉降仿真验证：躯干稳定在 0.3038m、仅双脚底触地、姿态无倾倒。

# 浮动基座初始位置（x, y, z），z 为脚底恰好贴地时的直立站立高度
INIT_BASE_POS = (0.0, 0.0, 0.3038)
# 浮动基座初始朝向（w, x, y, z）：绕 y 轴 -90°，把 CAD 竖直轴对齐到世界 -z
INIT_BASE_QUAT = (0.70710678, 0.0, -0.70710678, 0.0)
# 执行器默认目标角（rad），顺序与 JOINTS_ORDER 一致（= 默认 ctrl）
# 全 0 = 双腿笔直站立（与 Onshape 装配零位一致）
DEFAULT_ACTUATOR = (
    0.0,       # left_hip_yaw
    0.0,       # left_hip_roll
    0.0,       # left_hip_pitch
    0.0,       # left_knee
    0.0,       # left_foot_pitch
    0.0,       # left_foot_roll
    0.0,       # right_hip_yaw
    0.0,       # right_hip_roll
    0.0,       # right_hip_pitch
    0.0,       # right_knee
    0.0,       # right_foot_pitch
    0.0,       # right_foot_roll
)
# backlash 回差预压值（rad），与 DEFAULT_ACTUATOR 同序（压到 ±0.0087 限位）；
# 仅含 backlash 关节的模型使用，无回差模型自动忽略
DEFAULT_BACKLASH = (
    0.0087,    # left_hip_yaw_backlash
    0.0087,    # left_hip_roll_backlash
    0.0087,    # left_hip_pitch_backlash
    0.0087,    # left_knee_backlash
    -0.0087,   # left_foot_pitch_backlash
    -0.0087,   # left_foot_roll_backlash
    -0.0087,   # right_hip_yaw_backlash
    -0.0087,   # right_hip_roll_backlash
    -0.0087,   # right_hip_pitch_backlash
    -0.0087,   # right_knee_backlash
    0.0087,    # right_foot_pitch_backlash
    0.0087,    # right_foot_roll_backlash
)

def task_to_xml(task_name: str) -> epath.Path:
    return {
        "scene": XML_SCENE,
        "scene_backlash": XML_SCENE_BACKLASH
    }[task_name]
"""
================================================================================
 mujoco_infer.py — MuJoCo + ONNX 推理入口
================================================================================

作用：加载训练好的 ONNX 策略，在 MuJoCo 可视化器中观察机器人行为。

流程：
  1. 加载 MuJoCo 模型（XML + 资源）与 ONNX 策略
  2. 启动被动可视化器（launch_passive，物理由本脚本推进）
  3. 每个控制周期（50Hz）：
       a. 组装观测 → ONNX 推理 → 动作
       b. 动作 × action_scale + 默认站立姿态 = 电机目标
       c. 电机转速限制
       d. 仿真推进 decimation 个物理步（500Hz）
       e. 刷新可视化；摔倒则自动复位

观测必须与训练时 env_main.EnvMain._get_obs 的 "state" 完全一致（统一布局 86 维）：
  gyro(3) + accelerometer(3) + gravity(3) + command(3) + joint_angles(12)
  + joint_vel(12) + last_act(12) + last_last_act(12) + last_last_last_act(12)
  + motor_targets(12) + contact(2)

本脚本通过 obs 维度自动识别新旧布局（兼容旧 checkpoint：旧模型不含
gravity(3) 或 motor_targets(12)），见 get_obs。

用法（训练产物在 checkpoints/<时间戳>/ 下，最新一份固定叫 best.onnx）：
  uv run servo_robot/mujoco_infer.py -o servo_robot/checkpoints/<时间戳>/best.onnx
  uv run servo_robot/mujoco_infer.py -o xxx.onnx --standing   # 站立模型（指令固定为 0）
================================================================================
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import mujoco
import mujoco.viewer
import numpy as np

try:  # 包方式运行（python -m servo_robot.mujoco_infer）
    from . import constants
    from .mujoco_info_base import MJInferBase
    from .onnx_infer import OnnxInfer
except ImportError:  # 脚本方式运行（uv run servo_robot/mujoco_infer.py / mjpython ...）
    import constants
    from mujoco_info_base import MJInferBase
    from onnx_infer import OnnxInfer

# 是否启用电机转速限制（与训练配置 use_motor_speed_limits 保持一致）
USE_MOTOR_SPEED_LIMITS = True

# 周期性状态日志的间隔（控制步数）。50 步 = 1 秒（50Hz 控制周期）
LOG_EVERY_N_STEPS = 50

# GLFW 按键码（mujoco.viewer 的 key_callback 使用 GLFW 码）
KEY_UP = 265
KEY_DOWN = 264
KEY_LEFT = 263
KEY_RIGHT = 262
KEY_A = 65
KEY_D = 68
KEY_SPACE = 32
KEY_BACKSPACE = 259
KEY_R = 82


class MjInfer(MJInferBase):
    """MuJoCo + ONNX 推理器。

    继承 MJInferBase（模型加载、关节切片、传感器读取），本类负责：
      - ONNX 策略加载与观测拼装
      - 键盘指令控制
      - 可视化推理主循环
    """

    def __init__(self, model_path: str, onnx_model_path: str, standing: bool = False,
                 log_file: Optional[str] = None):
        """
        参数:
          model_path:       MuJoCo 场景 XML 路径
          onnx_model_path:  训练导出的 ONNX 策略路径
          standing:         True=站立模型（指令固定为 0，忽略键盘速度指令）
          log_file:         运行日志文件路径；默认为 None = 写到 ONNX 模型所在目录下的
                            running_log.txt（与模型文件平级，每次运行追加写入）
        """
        super().__init__(model_path)

        self.standing = standing
        self.onnx_model_path = onnx_model_path

        # ===== 运行日志（running_log.txt）：记录启动信息 + 每秒状态 + 异常事件 =====
        # 默认与本次运行的 ONNX 模型平级，方便按模型归档日志
        if log_file is None:
            log_file = Path(onnx_model_path).resolve().parent / "running_log.txt"
        self.log_path = Path(log_file)
        self._log_file = open(self.log_path, "a", buffering=1)  # 行缓冲，边跑边可 tail
        self._run_start_wall = time.monotonic()
        self._log("=" * 72)
        self._log(f"启动时间 : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self._log(f"ONNX 模型: {onnx_model_path}")

        # ===== 缩放系数（必须与训练配置一致）=====
        self.dof_vel_scale = 0.05      # 关节速度缩放
        self.action_scale = 0.25       # 动作缩放：motor_target = default + action * 0.25
        # ===== 电机最大转速（与 env_main 训练配置的 max_motor_velocity 相同）=====
        self.max_motor_velocity = 5.24  # rad/s
        self.use_motor_speed_limits = USE_MOTOR_SPEED_LIMITS  # 默认值，可被配置覆盖
        # 踝关节前馈（脚底放平补偿）：与训练端 ankle_feedforward 保持一致，
        # 默认关闭，部署配置（policy_config.json）里为 True 时启用
        self.ankle_feedforward = False
        # 前馈所需索引（按执行器顺序解析，避免硬编码位置）
        _ji = list(self.actuator_names)
        self._ankle_idx = [_ji.index(n) for n in (
            "left_foot_pitch", "left_foot_roll",
            "right_foot_pitch", "right_foot_roll")]
        self._hip_knee_idx = [_ji.index(n) for n in (
            "left_hip_pitch", "left_knee",
            "right_hip_pitch", "right_knee")]

        # ===== 键盘指令限幅范围（默认值；若模型目录有部署配置则会被覆盖）=====
        # 这只是方向键/A、D 调节指令时的上下限，服务于 walking 类模型；
        # standing 模型请加 --standing（指令固定为 0，此范围不会被用到）
        self.COMMANDS_RANGE_X = [-0.2, 0.5]       # 前后线速度 (m/s)
        self.COMMANDS_RANGE_Y = [-0.2, 0.2]       # 左右线速度 (m/s)
        self.COMMANDS_RANGE_THETA = [-1.0, 1.0]   # 偏航角速度 (rad/s)

        # ===== 加载与 ONNX 绑定的部署配置（训练时随模型导出）=====
        # 不同训练阶段（basic_walking / stable_walking / walking ...）的
        # 缩放系数、指令范围不同；如果模型目录下有 <模型名>_config.json，
        # 优先用它覆盖上面的默认值，避免用最终阶段的指令范围去驱动
        # 早期阶段的模型（超出训练分布）。
        self.policy_config = self._load_policy_config(onnx_model_path)
        if self.policy_config:
            self.dof_vel_scale = self.policy_config.get(
                "dof_vel_scale", self.dof_vel_scale)
            self.action_scale = self.policy_config.get(
                "action_scale", self.action_scale)
            self.max_motor_velocity = self.policy_config.get(
                "max_motor_velocity", self.max_motor_velocity)
            self.use_motor_speed_limits = self.policy_config.get(
                "use_motor_speed_limits", self.use_motor_speed_limits)
            self.ankle_feedforward = self.policy_config.get(
                "ankle_feedforward", self.ankle_feedforward)
            cmd = self.policy_config.get("command_ranges")
            if cmd:
                self.COMMANDS_RANGE_X = list(cmd.get(
                    "lin_vel_x", self.COMMANDS_RANGE_X))
                self.COMMANDS_RANGE_Y = list(cmd.get(
                    "lin_vel_y", self.COMMANDS_RANGE_Y))
                self.COMMANDS_RANGE_THETA = list(cmd.get(
                    "ang_vel_yaw", self.COMMANDS_RANGE_THETA))
            # 执行器顺序校验：训练端导出的顺序必须与当前 XML 完全一致
            saved_names = self.policy_config.get("actuator_names")
            if saved_names is not None:
                assert list(saved_names) == list(self.actuator_names), (
                    f"ONNX 模型的执行器顺序 {saved_names} 与当前推理模型 "
                    f"{self.actuator_names} 不一致，输出会控制错误的关节！"
                )

        # ===== 加载 ONNX 策略 =====
        # awd=True: 模型输入/输出带 batch 维度（shape = (1, obs_size) / (1, nu)）
        self.policy = OnnxInfer(onnx_model_path, awd=True)
        self.obs_size = self.policy.obs_size
        if self.obs_size is None:
            raise ValueError("无法从 ONNX 模型读取观测维度，请检查导出的模型")

        # 指令向量 [vx, vy, wz]；站立模型固定为 0
        self.commands = np.zeros(3)

        # ===== 历史动作缓存（训练的 obs 里包含最近 3 步动作）=====
        self.last_action = np.zeros(self.num_dofs)
        self.last_last_action = np.zeros(self.num_dofs)
        self.last_last_last_action = np.zeros(self.num_dofs)

        # ===== 运行统计（供周期日志 / 结束摘要）=====
        self.fall_count = 0            # 累计摔倒次数
        self.total_distance = 0.0      # 累计位移（m，按每秒采样步进累加）
        self._last_base_xy = None      # 上次采样时机身 xy 位置
        self._contact_hist = []        # 最近 1 秒的接触状态（算单脚支撑占比）

        # ===== 通过 obs 维度自动识别布局 =====
        # 统一环境（env_main.EnvMain）的观测布局（nu = num_dofs）：
        #   gyro(3)+accel(3)+gravity(3)+cmd(3) + [angles,vel,last_act×3] nu*5
        #   + [motor_targets nu] + contact(2) → 86 维
        #   actor_obs_linvel=True 时在 gravity 之后插入 linvel(3) → 89 维
        # 以下分支仅为兼容旧 checkpoint 的历史布局（旧站立模型不含 gravity/motor_targets）。
        base_old = 3 + 3 + 3 + self.num_dofs * 5 + 2       # 无 gravity
        base_new = base_old + 3                             # 含 gravity
        # 默认值：各开关逐分支覆盖
        self.use_gravity_in_obs = False
        self.use_motor_targets_in_obs = False
        self.use_linvel_in_obs = False
        if self.obs_size == base_new + self.num_dofs + 3:
            self.use_gravity_in_obs = True
            self.use_linvel_in_obs = True     # actor_obs_linvel=True 的实验模型
            self.use_motor_targets_in_obs = True
        elif self.obs_size == base_new + self.num_dofs:
            self.use_gravity_in_obs = True
            self.use_motor_targets_in_obs = True
        elif self.obs_size == base_new:
            self.use_gravity_in_obs = True
            self.use_motor_targets_in_obs = False
        elif self.obs_size == base_old + self.num_dofs:
            self.use_gravity_in_obs = False
            self.use_motor_targets_in_obs = True
        elif self.obs_size == base_old:
            self.use_gravity_in_obs = False
            self.use_motor_targets_in_obs = False
        else:
            raise ValueError(
                f"ONNX 观测维度 {self.obs_size} 与本模型不匹配："
                f"执行器数 nu={self.num_dofs}，期望 {base_old}（站立/旧）/"
                f"{base_old + self.num_dofs}（行走/旧）/"
                f"{base_new}（站立/新）/{base_new + self.num_dofs}（行走/新）/"
                f"{base_new + self.num_dofs + 3}（行走/新+linvel）"
            )

        # ===== 重置请求标志（键盘触发，主循环里执行）=====
        self._reset_requested = False

        print(f"onnx model      : {onnx_model_path}")
        print(f"obs size        : {self.obs_size} "
              f"({'含' if self.use_gravity_in_obs else '不含'} gravity, "
              f"{'含' if self.use_linvel_in_obs else '不含'} linvel, "
              f"{'含' if self.use_motor_targets_in_obs else '不含'} motor_targets)")
        print(f"action size     : {self.policy.action_size} (nu={self.num_dofs})")
        print(f"joint names     : {self.joint_names}")
        print(f"actuator names  : {self.actuator_names}")
        print(f"backlash joints : {self.backlash_joint_names}")

        # ===== 启动信息写入运行日志（与训练端可对照的关键参数）=====
        self._log(f"obs size        : {self.obs_size} "
                  f"(gravity={'Y' if self.use_gravity_in_obs else 'N'}, "
                  f"linvel={'Y' if self.use_linvel_in_obs else 'N'}, "
                  f"motor_targets={'Y' if self.use_motor_targets_in_obs else 'N'})")
        self._log(f"action size     : {self.policy.action_size} (nu={self.num_dofs})")
        self._log(f"缩放系数         : dof_vel_scale={self.dof_vel_scale}, "
                  f"action_scale={self.action_scale}, "
                  f"max_motor_velocity={self.max_motor_velocity}, "
                  f"speed_limits={'Y' if self.use_motor_speed_limits else 'N'}")
        self._log(f"键盘指令限幅（与训练配置无关）: vx={self.COMMANDS_RANGE_X}, "
                  f"vy={self.COMMANDS_RANGE_Y}, wz={self.COMMANDS_RANGE_THETA}")
        self._log(f"执行器顺序       : {self.actuator_names}")
        self._log(f"日志文件         : {self.log_path.resolve()}")

    # ===== 运行日志 =====
    def _log(self, msg: str):
        """写一行到 running_log.txt，并同步打印到终端。"""
        line = f"[{datetime.now().strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line)
        self._log_file.write(line + "\n")

    # ===== 部署配置加载 =====
    @staticmethod
    def _load_policy_config(onnx_model_path: str) -> dict:
        """查找并加载与 ONNX 模型绑定的部署配置（训练端 export_onnx 导出）。

        查找优先级：
          1. <模型文件名>_config.json（如 best_config.json / policy_123_config.json）
          2. 同目录下 policy_config.json
        找不到时返回空 dict（使用脚本内的默认硬编码值，兼容旧模型）。
        """
        model_path = Path(onnx_model_path).resolve()
        candidates = [
            model_path.parent / (model_path.stem + "_config.json"),
            model_path.parent / "policy_config.json",
            model_path.parent / "best_config.json",
        ]
        for path in candidates:
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                print(f"已加载部署配置: {path}")
                return cfg
        print("未找到 policy_config.json，使用脚本内置默认参数"
              "（旧模型兼容模式）")
        return {}

    # ===== 观测拼装 =====
    def get_obs(self, data, command) -> np.ndarray:
        """按训练时的顺序拼装观测向量（不做噪声/延迟模拟）。

        gravity 是否包含由模型 obs 维度自动判定：新训练的模型包含，
        旧模型（无 gravity）仍可加载。
        """
        gyro = self.get_gyro(data).astype(np.float64)
        accelerometer = self.get_accelerometer(data).astype(np.float64)
        joint_angles = self.get_joint_angles_with_backlash(data.qpos)
        joint_vel = self.get_actuator_joints_qvel(data.qvel).astype(np.float64)
        contacts = self.get_feet_contacts(data)

        parts = [
            gyro,                                                 # 3
            accelerometer,                                        # 3
        ]
        if self.use_gravity_in_obs:
            # 与训练端一致：世界系重力转到机身系（不能直接用 sensor_upvector，
            # 那是机身 z 轴在世界系的方向，语义不同）
            parts.append(self.get_body_frame_gravity(data).astype(np.float64))  # 3
        if self.use_linvel_in_obs:
            # 与训练端一致（env_main._get_obs 第 7 步）：linvel 紧跟在 gravity 之后
            parts.append(self.get_linvel(data).astype(np.float64))              # 3
        parts += [
            np.asarray(command, dtype=np.float64).reshape(3),     # 3
            joint_angles - self.default_actuator,                 # nu
            joint_vel * self.dof_vel_scale,                       # nu
            self.last_action,                                     # nu
            self.last_last_action,                                # nu
            self.last_last_last_action,                           # nu
        ]
        if self.use_motor_targets_in_obs:
            parts.append(self.motor_targets)                      # nu
        parts.append(contacts)                                    # 2

        obs = np.concatenate(parts).astype(np.float32)
        if obs.size != self.obs_size:
            raise ValueError(
                f"观测维度 {obs.size} 与 ONNX 期望的 {self.obs_size} 不一致"
            )
        return obs

    # ===== 键盘回调 =====
    def key_callback(self, keycode: int):
        """方向键 / A,D 微调速度指令，空格清零，R 复位。

        说明：被动可视化器只在"按键按下"时回调，因此这里用增量式调节
        （按一次加减一档），而不是按住持续运动。
        """
        if keycode == KEY_UP:
            self.commands[0] = min(
                self.commands[0] + 0.05, self.COMMANDS_RANGE_X[1]
            )
        elif keycode == KEY_DOWN:
            self.commands[0] = max(
                self.commands[0] - 0.05, self.COMMANDS_RANGE_X[0]
            )
        elif keycode == KEY_LEFT:
            self.commands[1] = min(
                self.commands[1] + 0.05, self.COMMANDS_RANGE_Y[1]
            )
        elif keycode == KEY_RIGHT:
            self.commands[1] = max(
                self.commands[1] - 0.05, self.COMMANDS_RANGE_Y[0]
            )
        elif keycode == KEY_A:
            self.commands[2] = min(
                self.commands[2] + 0.2, self.COMMANDS_RANGE_THETA[1]
            )
        elif keycode == KEY_D:
            self.commands[2] = max(
                self.commands[2] - 0.2, self.COMMANDS_RANGE_THETA[0]
            )
        elif keycode in (KEY_SPACE, KEY_BACKSPACE):
            self.commands[:] = 0.0
        elif keycode == KEY_R:
            self._reset_requested = True

        self._log(
            f"key={keycode} command=[vx={self.commands[0]:+.2f}, "
            f"vy={self.commands[1]:+.2f}, wz={self.commands[2]:+.2f}]"
        )

    # ===== 状态复位 =====
    def reset(self):
        """复位到 home 姿态，并清空历史动作 / 指令。"""
        super().reset_state()
        self.last_action[:] = 0.0
        self.last_last_action[:] = 0.0
        self.last_last_last_action[:] = 0.0
        self.commands[:] = 0.0
        self._reset_requested = False
        self._contact_hist.clear()
        self._last_base_xy = self._base_xy()

    def has_fallen(self) -> bool:
        """摔倒判定，与训练端 _get_termination（env_main）完全一致：
          1. 倾倒：机身 z 轴在世界系的 z 分量 < 0.5（倾倒超约 60°）
          2. 基座高度过低：< 0.15 m（半跪/趴地刷存活奖励也判摔）
        """
        gravity_z = self.get_gravity(self.data)[-1]
        base_height = self.data.qpos[self._floating_base_qpos_addr + 2]
        return bool(gravity_z < 0.5 or base_height < 0.15)

    # ===== 诊断辅助 =====
    def _base_xy(self) -> np.ndarray:
        """机身在 World 系下的 xy 位置（用于统计累计位移）。"""
        addr = self._floating_base_qpos_addr
        return np.asarray(self.data.qpos[addr:addr + 2]).copy()

    def _log_status(self, sim_time: float, command, action, motor_target_delta: float):
        """每秒（LOG_EVERY_N_STEPS 个控制步）记录一条运行状态，便于离线排查。

        重点看这些量：
          - vel 实际速度 vs command 指令：差距大 → 跟踪失败
          - gait 单脚支撑占比：≈0 表示双脚一直不抬 → "脚不动"的直接证据
          - |qvel| 均值：≈0 表示关节没在动
          - act 最大幅值：≈1 表示策略输出饱和（tanh 顶死）
        """
        contacts = self.get_feet_contacts(self.data)
        self._contact_hist.append(contacts)
        if len(self._contact_hist) > LOG_EVERY_N_STEPS:
            self._contact_hist.pop(0)
        hist = np.array(self._contact_hist)          # (n, 2)
        single_support = float(
            ((hist[:, 0] > 0.5) ^ (hist[:, 1] > 0.5)).mean()
        )

        # 位移统计（每秒采样一次）
        xy = self._base_xy()
        if self._last_base_xy is not None:
            self.total_distance += float(np.linalg.norm(xy - self._last_base_xy))
        self._last_base_xy = xy

        vel = self.get_linvel(self.data)             # 机体系实际线速度
        gyro = self.get_gyro(self.data)              # 机体系角速度
        qvel = self.get_actuator_joints_qvel(self.data.qvel)
        elapsed = time.monotonic() - self._run_start_wall

        self._log(
            f"t={sim_time:7.1f}s 墙钟={elapsed:6.0f}s "
            f"cmd=[{command[0]:+.2f},{command[1]:+.2f},{command[2]:+.2f}] "
            f"vel=[{vel[0]:+.2f},{vel[1]:+.2f},{gyro[2]:+.2f}] "
            f"contact[L={contacts[0]:.0f},R={contacts[1]:.0f}] "
            f"单脚支撑={single_support:.2f} "
            f"|qvel|均值={np.abs(qvel).mean():.3f} "
            f"|act|均值/最大={np.abs(action).mean():.2f}/{np.abs(action).max():.2f} "
            f"|Δmotor目标|最大={motor_target_delta:.3f} "
            f"累计位移={self.total_distance:.2f}m 摔倒={self.fall_count}"
        )

    def _log_summary(self):
        """退出前写一条总结。"""
        elapsed = time.monotonic() - self._run_start_wall
        self._log(
            f"运行结束: 总时长={elapsed/60:.1f}min, "
            f"累计位移={self.total_distance:.2f}m, 摔倒={self.fall_count} 次"
        )

    # ===== 主循环 =====
    def run(self):
        ctrl_dt = self.sim_dt * self.decimation  # 控制周期 0.02s（50Hz）

        with mujoco.viewer.launch_passive(
            self.model,
            self.data,
            show_left_ui=False,
            show_right_ui=False,
            key_callback=self.key_callback,
        ) as viewer:
            self.reset()
            print(f"control dt={ctrl_dt:.3f}s, sim dt={self.sim_dt}s")
            print("按键：↑/↓ 前后，←/→ 左右，A/D 转向，空格清零，R 复位")
            self._log(f"control dt={ctrl_dt:.3f}s, sim dt={self.sim_dt}s, "
                      f"状态日志每 {LOG_EVERY_N_STEPS} 控制步(≈1s) 一条")

            sim_time = 0.0
            ctrl_step_count = 0
            try:
                while viewer.is_running():
                    step_start = time.time()

                    if self._reset_requested:
                        self.reset()

                    # ----- 1. 观测 + 策略推理 -----
                    command = np.zeros(3) if self.standing else self.commands
                    obs = self.get_obs(self.data, command)
                    action = self.policy.infer(obs)

                    if action.size != self.num_dofs:
                        raise ValueError(
                            f"ONNX 输出动作维度 {action.size} 与执行器数 "
                            f"{self.num_dofs} 不一致"
                        )

                    # ----- 2. 滚动更新历史动作（下一帧观测将包含本步动作，
                    #         与训练端"历史在 _get_obs 之前滚动"的时序对齐）-----
                    self.last_last_last_action = self.last_last_action.copy()
                    self.last_last_action = self.last_action.copy()
                    self.last_action = action.copy()

                    # ----- 3. 动作 → 电机目标（默认姿态 + 动作 × 缩放）-----
                    motor_targets = self.default_actuator + action * self.action_scale

                    # ----- 3.5 踝关节前馈：脚底放平补偿（与训练端同一规则）-----
                    # foot_pitch_左 = knee_左 - hip_pitch_左 - body_pitch
                    # foot_pitch_右 = knee_右 - hip_pitch_右 + body_pitch
                    # foot_roll_两侧 = -body_roll
                    # 策略动作以残差形式叠加，钳制到关节限位
                    if self.ankle_feedforward:
                        up = self.get_gravity(self.data)
                        body_pitch = np.arctan2(up[0], up[2])
                        body_roll = np.arctan2(-up[1], up[2])
                        hk = motor_targets[self._hip_knee_idx]
                        ff = np.array([
                            hk[1] - hk[0] - body_pitch,   # left_foot_pitch
                            -body_roll,                   # left_foot_roll
                            hk[3] - hk[2] + body_pitch,   # right_foot_pitch
                            -body_roll,                   # right_foot_roll
                        ])
                        for k, i in enumerate(self._ankle_idx):
                            lo, hi = self.model.jnt_range[
                                self.model.joint(self.actuator_names[i]).id]
                            motor_targets[i] = np.clip(
                                ff[k] + (motor_targets[i] - self.default_actuator[i]),
                                lo, hi)
                        motor_targets = np.asarray(motor_targets)

                    # ----- 4. 电机转速限制 -----
                    # 每个控制周期目标最多变化 max_velocity * ctrl_dt
                    motor_target_delta = 0.0
                    if self.use_motor_speed_limits:
                        max_delta = self.max_motor_velocity * ctrl_dt
                        motor_target_delta = float(
                            np.abs(motor_targets - self.prev_motor_targets).max()
                        )
                        motor_targets = np.clip(
                            motor_targets,
                            self.prev_motor_targets - max_delta,
                            self.prev_motor_targets + max_delta,
                        )
                    self.motor_targets = motor_targets
                    self.prev_motor_targets = motor_targets.copy()
                    self.data.ctrl[:] = motor_targets

                    # ----- 5. 物理仿真推进（500Hz × decimation）-----
                    for _ in range(self.decimation):
                        mujoco.mj_step(self.model, self.data)
                    sim_time += ctrl_dt
                    ctrl_step_count += 1

                    # ----- 6. 摔倒自动复位 -----
                    if self.has_fallen():
                        self.fall_count += 1
                        self._log(f"t={sim_time:.1f}s 检测到摔倒（第 {self.fall_count} 次），复位机器人")
                        self.reset()

                    # ----- 7. 周期性状态日志（每 ~1 秒一条，写 running_log.txt）-----
                    if ctrl_step_count % LOG_EVERY_N_STEPS == 0:
                        self._log_status(sim_time, command, action, motor_target_delta)

                    # ----- 8. 刷新可视化 -----
                    viewer.sync()

                    # ----- 9. 实时节奏 -----
                    time_until_next_step = ctrl_dt - (time.time() - step_start)
                    if time_until_next_step > 0:
                        time.sleep(time_until_next_step)
            finally:
                self._log_summary()
                self._log_file.close()


# ===== 命令行入口 =====
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # -o / --onnx_model_path: ONNX 策略路径（必填）
    parser.add_argument("-o", "--onnx_model_path", type=str, required=True)
    # --model_path: MuJoCo 场景文件（默认与训练任务一致：带 backlash 的平地场景）
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(constants.XML_SCENE_BACKLASH),
    )
    # --standing: 站立模型（指令固定为 0）
    parser.add_argument("--standing", action="store_true", default=False)
    # --log_file: 运行日志文件路径（默认写到 ONNX 模型所在目录下的 running_log.txt，追加写入）
    parser.add_argument(
        "--log_file", type=str, default=None,
        help="运行日志输出文件（默认与 -o 指定的 ONNX 模型平级：running_log.txt）",
    )

    args = parser.parse_args()

    mjinfer = MjInfer(args.model_path, args.onnx_model_path, args.standing,
                      log_file=args.log_file)
    mjinfer.run()


"""
mjpython servo_robot/mujoco_infer.py -o checkpoints/2026_11_18_213153/best.onnx
mjpython servo_robot/mujoco_infer.py -o checkpoints/best.onnx

# 站立模型（指令固定为 0）
uv run servo_robot/mujoco_infer.py -o xxx.onnx --standing

# 想用无 backlash 场景
uv run servo_robot/mujoco_infer.py -o xxx.onnx --model_path servo_robot/xmls/scene.xml

# 运行日志（启动参数 + 每秒状态 + 摔倒/位移统计）默认写到 ONNX 模型所在目录下的
# running_log.txt（与模型文件平级，追加写入），也可指定路径：
uv run servo_robot/mujoco_infer.py -o xxx.onnx --log_file /tmp/running_log.txt
"""
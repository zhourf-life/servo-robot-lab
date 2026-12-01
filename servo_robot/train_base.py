from pathlib import Path
from abc import ABC
import argparse
import csv
import functools
import shutil
from datetime import datetime, timedelta
from flax.training import orbax_utils
from tensorboardX import SummaryWriter

import os
import time

import numpy as np
from brax.training.agents.ppo import networks as ppo_networks, train as ppo
from mujoco_playground import wrapper
from mujoco_playground.config import locomotion_params
from orbax import checkpoint as ocp
import jax

# 注意：export_onnx 顶层 import tensorflow / tf2onnx。
# 为了让"只跑 JAX/MJX 训练"的场景不必加载 TensorFlow，
# 这里改为在 policy_params_fn 内部延迟导入（见下）。

# 项目根目录（servo_robot/ 的上一级）。产物路径统一锚定到这里，
# 避免从别的目录启动训练时 checkpoint / JAX 缓存写到意外的位置。
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ===== 功耗/速度估算用的实测常数（Apple M4 Pro，JAX CPU 后端，MJX）=====
# 每"环境·控制步"的耗时（秒）。实测：num_envs=1024 为 2.2ms，2048 为 1.9ms，
# 1536/8192 约 1.4ms。批量越大单步越便宜（固定开销被摊薄）。
SEC_PER_ENV_CTRL_STEP = 0.0016
# 评测时整批并发，耗时几乎与 envs 数无关（16 envs 也要 0.36s/控制步），
# 拟合自实测：t ≈ 0.35 + 0.0012 * num_eval_envs
SEC_PER_EVAL_CTRL_STEP_BASE = 0.35
SEC_PER_EVAL_CTRL_STEP_PER_ENV = 0.0012


def estimate_training_plan(
    num_envs: int,
    num_timesteps: int,
    num_evals: int,
    num_minibatches: int,
    unroll_length: int,
    batch_size: int,
    num_eval_envs: int,
    episode_length: int,
) -> dict:
    """复刻 brax ppo.train 的步数记账，估算迭代数 / 真实采样数 / 墙钟时间。

    关键点：brax 每次 "training step"（= 一次梯度更新循环）按
        env_step_per_training_step = batch_size * unroll_length * num_minibatches
    记账，而每次迭代真正采集的样本是 num_envs * unroll_length。
    只有 batch_size * num_minibatches == num_envs 时两者才相等；
    否则 num_timesteps 的含义会与实际采样严重脱节（历史上就是这里踩的坑）。
    """
    steps_per_iter = num_envs * unroll_length
    env_step_per_training_step = batch_size * unroll_length * num_minibatches

    evals_after_init = max(num_evals - 1, 1)
    iters_per_epoch = int(
        -(-num_timesteps // (evals_after_init * env_step_per_training_step))  # ceil
    )
    iterations = evals_after_init * iters_per_epoch
    real_steps = iterations * steps_per_iter

    rollout_s = real_steps * SEC_PER_ENV_CTRL_STEP
    # 1 次初始评测 + 每 epoch 一次（brax 会先跑一次 eval 再进入循环）
    eval_step_s = (
        SEC_PER_EVAL_CTRL_STEP_BASE
        + SEC_PER_EVAL_CTRL_STEP_PER_ENV * num_eval_envs
    )
    eval_s = num_evals * episode_length * eval_step_s

    return {
        "steps_per_iter": steps_per_iter,
        "env_step_per_training_step": env_step_per_training_step,
        "iterations": iterations,
        "real_steps": real_steps,
        "rollout_hours": rollout_s / 3600,
        "eval_hours": eval_s / 3600,
        "total_hours": (rollout_s + eval_s) / 3600,
    }


class TrainBase(ABC):
    def __init__(self, args: argparse.Namespace) -> None:
        """Initialize the Runner class.

        Args:
            args (argparse.Namespace): Command line arguments.
        """
        self.args = args
        # ===== 训练计时起点 =====
        # 用 monotonic 时钟（不受系统改时间影响），训练开始时记一次，
        # 之后所有回调里都可以换算出"距开始训练已过去多久"
        self.train_start_time = time.monotonic()
        print(f"[计时] 训练开始，计时起点已记录: "
              f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

        # 锚定到项目根，避免从其它目录启动时把 checkpoint 写到 CWD 下
        self.output_dir = PROJECT_ROOT / Path(args.output_dir)

        # ===== 本次训练的产物目录：checkpoints/<年_月_日_时_分_秒>/ =====
        # 每次训练都在 output_dir 下新建一个时间戳文件夹，本次所有产物
        # （orbax checkpoint、onnx、tensorboard 日志）都放在里面，互不覆盖。
        run_name = datetime.now().strftime("%Y_%m_%d_%H%M%S")
        self.run_dir = self.output_dir / run_name
        # 同一秒内启动两次时加后缀，避免写进同一个目录
        suffix = 1
        while self.run_dir.exists():
            self.run_dir = self.output_dir / f"{run_name}_{suffix}"
            suffix += 1
        self.run_dir.mkdir(parents=True)
        print(f"本次训练输出目录: {self.run_dir}")
        # checkpoints 根目录下的 best.onnx：始终指向最新一次训练的最优模型，
        # 方便命令行/推理脚本直接用固定路径加载，免去敲时间戳目录
        self.top_best_onnx_path = self.output_dir / "best.onnx"

        self.env_config = None
        self.env = None
        self.eval_env = None
        self.randomizer = None
        # 日志也写进本次训练目录，避免污染 checkpoints 根目录
        self.writer = SummaryWriter(log_dir=str(self.run_dir))
        # ===== 训练日志文件（training_log.txt）：人类可读的全程记录 =====
        # tensorboard 记数值趋势，training_log.txt 记完整上下文（配置、每次
        # eval 的全套指标、模型导出事件、最优模型变化），便于事后翻查问题。
        self.train_log_path = self.run_dir / "training_log.txt"
        self._log_file = open(self.train_log_path, "a", buffering=1)
        # ===== training_reward.csv：每次 eval 记录一行各项奖励/惩罚的变化 =====
        # 与 training_log.txt 同目录；csv 在第一次 eval 时才创建（含表头），
        # 训练中途没有 eval 时不会留下空文件。
        self.reward_csv_path = self.run_dir / "training_reward.csv"
        self._reward_csv_file = None
        self._reward_csv_writer = None
        # 最优 eval 奖励追踪（用于"新纪录"日志与最终 best.onnx 选择）
        self.best_eval_reward = -float("inf")
        # 评测次数计数（控制台进度块里显示"第几次评测"）
        self._eval_count = 0
        # "站立不动"时的跟踪奖励基线（每个 eval 对比一次，判断是否困在站立局部最优）
        self._standing_baseline_logged = False
        self.action_size = None
        self.obs_size = None
        self.num_timesteps = args.num_timesteps
        self.restore_checkpoint_path = None

        # ===== 最优模型追踪 =====
        # brax 每个 iteration 先调 policy_params_fn 再跑 eval（拿不到当次奖励），
        # 所以这里只在 progress_callback 里记录各次 eval 指标，
        # 训练结束后把"最优"那一步的 ONNX 定格为 best.onnx。
        # ⚠️ 选择标准用 eval/episode_reward（与训练期"新最优"检测一致）：
        # reward 已计入存活时长与各项代价；曾试过按回合长度选，结果未训练的
        # 随机策略因初始抖动恰好活得最久而被选为 best（2026-11-27 实测）。
        self.eval_rewards: dict[int, float] = {}
        self.eval_avg_lengths: dict[int, float] = {}

    def _best_eval_step(self) -> int | None:
        """挑选最终 best.onnx 对应的 eval step。

        与训练期"新最优"检测（progress_callback 里的 eval/episode_reward）
        保持同一标准：reward 随存活时间单调（alive 每步累计），且已计入
        各项代价，比裸回合长度更可靠——回合长度可能让未训练的随机策略
        恰好活得最久而被选中（实测出现过）。旧日志缺失奖励时退回回合长度。
        """
        if self.eval_rewards:
            return max(self.eval_rewards, key=self.eval_rewards.get)
        if self.eval_avg_lengths:
            return max(self.eval_avg_lengths, key=self.eval_avg_lengths.get)
        return None

        # CACHE STUFF
        # 创建 .tmp 目录用于存放缓存。 exist_ok=True 表示如果目录已存在不报错。
        tmp_dir = PROJECT_ROOT / ".tmp"
        # JAX 每次遇到新形状的数组时需要编译 XLA 计算图。这个配置指定编译产物存储位置， 避免每次运行都重新编译 。
        jax.config.update("jax_compilation_cache_dir", str(tmp_dir / "jax_cache"))
        # 持久化缓存的最小条目大小（字节）。设为 -1 表示 所有编译结果都缓存 ，不做大小过滤。
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        # 持久化缓存的最小编译时间（秒）。设为 0 表示 无论编译耗时多短都缓存
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        # 这是 NVIDIA CUDA 专用配置 。XLA GPU 的 autotune 会为不同硬件配置寻找最优融合方案，这个配置缓存调优结果。 在 Apple Silicon 上无效但不会报错 。
        jax.config.update(
            "jax_persistent_cache_enable_xla_caches",
            "xla_gpu_per_fusion_autotune_cache_dir",
        )
        # 同时设置环境变量，确保 JAX 子进程也能读取到缓存路径。
        os.environ["JAX_COMPILATION_CACHE_DIR"] = str(tmp_dir / "jax_cache")

    def elapsed_time_str(self) -> str:
        """返回距训练开始已过去的时间，格式：HH小时MM分SS秒"""
        seconds = int(time.monotonic() - self.train_start_time)
        hours, rem = divmod(seconds, 3600)
        minutes, secs = divmod(rem, 60)
        return f"{hours:02d}小时{minutes:02d}分{secs:02d}秒"

    # ===== training_log.txt 日志工具 =====
    def tlog(self, msg: str, to_console: bool = True):
        """写一行到 training_log.txt（带时间戳与已训练时长前缀）。

        tensorboard 记录数值曲线，本文件记录"事件 + 全量指标"，
        事后排查时两者配合使用。
        """
        line = (f"[{datetime.now().strftime('%m-%d %H:%M:%S')} "
                f"已训练 {self.elapsed_time_str()}] {msg}")
        self._log_file.write(line + "\n")
        if to_console:
            print(line, flush=True)

    def tlog_header(self):
        """训练开始时把完整配置写进 training_log.txt（事后可复现上下文）。"""
        a = self.args
        sep = "=" * 72
        self._log_file.write(f"{sep}\n训练开始 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{sep}\n")
        self._log_file.write(f"输出目录 : {self.run_dir}\n")
        self._log_file.write(f"命令行参数: {vars(a)}\n")
        if getattr(self, "env", None) is not None:
            self._log_file.write(f"观测维度  : {self.obs_size}  动作维度: {self.action_size}\n")
            cfg = getattr(self.env, "_config", None)
            if cfg is not None:
                self._log_file.write(f"奖励权重  : {dict(cfg.reward_config.scales)}\n")
                self._log_file.write(f"tracking_sigma = {cfg.reward_config.tracking_sigma}\n")
                self._log_file.write(f"指令范围   : vx={list(cfg.lin_vel_x)} vy={list(cfg.lin_vel_y)} "
                                    f"wz={list(cfg.ang_vel_yaw)}\n")
                self._log_file.write(f"噪声配置   : level={cfg.noise_config.level} "
                                    f"动作延迟[{cfg.noise_config.action_min_delay},{cfg.noise_config.action_max_delay}] "
                                    f"IMU延迟[{cfg.noise_config.imu_min_delay},{cfg.noise_config.imu_max_delay}]\n")
                self._log_file.write(f"推力配置   : enable={cfg.push_config.enable} "
                                    f"interval={list(cfg.push_config.interval_range)}s "
                                    f"magnitude={list(cfg.push_config.magnitude_range)}\n")
                self._log_file.write(f"动力学随机化: "
                                    f"{'开启' if getattr(self, 'randomizer', None) is not None else '关闭'}\n")
                self._log_file.write(f"初始状态   : yaw±{cfg.init_yaw_noise} rad, "
                                    f"base_vel±{cfg.init_base_vel_noise}, "
                                    f"joint±{cfg.init_joint_noise}\n")
                self._log_file.write(f"回合/控制  : episode_length={cfg.episode_length} "
                                    f"ctrl_dt={cfg.ctrl_dt}s sim_dt={cfg.sim_dt}s\n")
        self._log_file.flush()

    def tlog_footer(self):
        """训练结束时写总结。"""
        sep = "=" * 72
        best_step = self._best_eval_step()
        if best_step is not None:
            best_len = self.eval_avg_lengths.get(best_step)
            self._log_file.write(
                f"\n{sep}\n训练结束 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
                f"总耗时 {self.elapsed_time_str()}\n"
                f"最优模型: step={best_step} "
                f"eval/episode_reward={self.eval_rewards.get(best_step, float('nan')):.4f} "
                + (f"avg_episode_length={best_len:.1f} " if best_len is not None else "")
                + "-> best.onnx\n"
                f"各次 eval 奖励: "
                f"{ {k: round(v, 3) for k, v in sorted(self.eval_rewards.items())} }\n"
                f"各次 eval 回合长度: "
                f"{ {k: round(v, 1) for k, v in sorted(self.eval_avg_lengths.items())} }\n{sep}\n"
            )
        else:
            self._log_file.write(f"\n{sep}\n训练结束（无 eval 记录）总耗时 {self.elapsed_time_str()}\n{sep}\n")
        self._log_file.flush()
        self._log_file.close()
        # 关闭 training_reward.csv（中途没触发过 eval 时文件为 None，跳过即可）
        if self._reward_csv_file is not None:
            self._reward_csv_file.close()
            self._reward_csv_file = None

    def _standing_tracking_baseline(self):
        """计算"原地站着不动"策略在当前指令分布下的期望跟踪得分（numpy 蒙特卡洛）。

        用途：把 eval/episode_reward 的 tracking 分量和这个基线对比——
        如果两者接近，说明策略基本没在走（本次"脚不动"问题就是靠这个发现的）。
        """
        cfg = getattr(self.env, "_config", None)
        if cfg is None:
            return None, None
        rng = np.random.default_rng(0)
        n = 50000
        cmd = np.zeros((n, 3))
        move = rng.random(n) > 0.1  # 与 sample_command 的 10% 零指令一致
        move_idx = np.nonzero(move)[0]
        cmd[move_idx, 0] = rng.uniform(cfg.lin_vel_x[0], cfg.lin_vel_x[1], size=len(move_idx))
        cmd[move_idx, 1] = rng.uniform(cfg.lin_vel_y[0], cfg.lin_vel_y[1], size=len(move_idx))
        cmd[move_idx, 2] = rng.uniform(cfg.ang_vel_yaw[0], cfg.ang_vel_yaw[1], size=len(move_idx))
        sigma = cfg.reward_config.tracking_sigma
        vel = np.zeros((n, 3))  # 站着不动 → 实际速度为 0
        err_x = np.square(cmd[:, 0] - vel[:, 0])
        # y 容差必须与 rewards.py 中 reward_tracking_lin_vel 的 y_tol=0.02 严格一致，
        # 否则 diag 基线与真实 tracking 分量不可比（历史遗留：曾用 0.1）
        err_y = np.clip(np.abs(vel[:, 1] - cmd[:, 1]) - 0.02, 0.0, None)
        lin = np.exp(-(err_x + np.square(err_y)) / sigma)
        ang = np.exp(-np.square(cmd[:, 2] - vel[:, 2]) / sigma)
        return float(lin.mean()), float(ang.mean())

    # ===== training_reward.csv 记录 =====
    def write_reward_csv(self, num_steps: int,
                         reward_components: dict[str, float],
                         cost_components: dict[str, float],
                         avg_len: float) -> None:
        """每次 eval 追加一行 training_reward.csv（与 training_log.txt 同目录）。

        每个奖励/惩罚项占三列（项名取自 reward_config.scales，顺序与之一致）：
            <name>           原始值：本次 eval 的回合累计（未乘权重）。
                             代价项为正的"惩罚大小"，即奖励函数返回值的回合累计。
            <name>_weight    该项权重（reward_config.scales，正=奖励，负=惩罚）
            <name>_weighted  原始值×权重。代价项为负，与其对总奖励的真实
                             贡献符号一致（环境里 cost/{k} 存的是正的 -(raw*w)，此处还原）
        前两列为 step 与 avg_episode_length（回合累计值与回合长度相关，看趋势时作参照），
        最后一列 sum：所有加权值之和（回合累计；乘以 ctrl_dt 后 ≈ eval/episode_reward）。
        """
        env_cfg = getattr(self.env, "_config", None)
        if env_cfg is None:
            return
        scales = dict(env_cfg.reward_config.scales)
        header = ["step", "avg_episode_length"]
        row: list = [num_steps, avg_len]
        total = 0.0
        for name, w in scales.items():
            if name in reward_components:
                # reward/{k} 在环境里存的已经是 raw*w（w>0，见 env_main.step
                # 的 metrics 更新），直接作为加权值，raw 反推回来——
                # 不能再乘一次权重，否则正奖励会被重复缩放
                weighted = reward_components[name]
                raw = weighted / w if w else 0.0
            elif name in cost_components:
                # cost/{k} 存的是 -(raw*w)（正值），还原出原始值与加权值
                raw = cost_components[name] / abs(w) if w else 0.0
                weighted = raw * w
            else:
                # 本次 eval 没有该项数据（如权重为 0 未被记录）
                raw, weighted = 0.0, 0.0
            total += weighted
            header += [name, f"{name}_weight", f"{name}_weighted"]
            row += [raw, w, weighted]
        header.append("sum")
        row.append(total)

        if self._reward_csv_file is None:
            self._reward_csv_file = open(self.reward_csv_path, "w", newline="", buffering=1)
            self._reward_csv_writer = csv.writer(self._reward_csv_file)
            self._reward_csv_writer.writerow(header)
        self._reward_csv_writer.writerow(row)
        self._reward_csv_file.flush()

    def progress_callback(self, num_steps: int, metrics: dict) -> None:
        # ===== 1. 原始指标原样写入 tensorboard（保持向后兼容）=====
        for metric_name, metric_value in metrics.items():
            # Convert to float, but watch out for 0-dim JAX arrays
            self.writer.add_scalar(metric_name, metric_value, num_steps)

        # 记录本次 eval 奖励，用于训练结束时挑选最优模型
        reward = float(metrics.get("eval/episode_reward", float("nan")))
        if "eval/episode_reward" in metrics:
            self.eval_rewards[num_steps] = reward

        # ===== 2. 派生指标（tensorboard 增强视图）=====
        # 2.1 eval 分量按"回合长度 + 权重"归一化到 [0,1]，
        #     得到真正的跟踪得分，且可与站立基线直接对比
        avg_len = float(metrics.get("eval/avg_episode_length", 0.0) or 0.0)
        # 记录回合长度：best.onnx 的选择标准（比奖励更直接地反映"能站/走多久"）
        if "eval/episode_reward" in metrics:
            self.eval_avg_lengths[num_steps] = avg_len
        scales = {}
        env_cfg = getattr(self.env, "_config", None)
        if env_cfg is not None:
            scales = dict(env_cfg.reward_config.scales)
        reward_components, cost_components = {}, {}
        for k, v in metrics.items():
            if k.startswith("eval/episode_reward/"):
                reward_components[k.split("/")[-1]] = float(v)
            elif k.startswith("eval/episode_cost/"):
                cost_components[k.split("/")[-1]] = float(v)

        # ===== 追加一行 training_reward.csv（各项原始值 / 权重 / 加权值 / 和）=====
        self.write_reward_csv(num_steps, reward_components, cost_components, avg_len)

        if avg_len > 0:
            self.writer.add_scalar("derived/eval_reward_per_step", reward / avg_len, num_steps)
            for name, v in reward_components.items():
                w = scales.get(name, 1.0)
                if w:
                    # 归一化得分 [0,1]：分量 / (回合长度 × 权重)
                    self.writer.add_scalar(f"score/reward/{name}", v / (avg_len * w), num_steps)
            for name, v in cost_components.items():
                w = abs(scales.get(name, 1.0))
                if w:
                    self.writer.add_scalar(f"score/cost/{name}", v / (avg_len * w), num_steps)
            # 奖励构成占比（看策略"靠什么拿分"）
            total_comp = sum(reward_components.values())
            if total_comp > 0:
                for name, v in reward_components.items():
                    self.writer.add_scalar(f"pct/reward/{name}", 100.0 * v / total_comp, num_steps)
                # 总代价 / 总奖励：比值越低越健康，持续上升说明策略在退步
                self.writer.add_scalar("derived/cost_over_reward",
                                       sum(cost_components.values()) / total_comp, num_steps)
            # 步态诊断：swing_peak 是脚摆动峰值高度，长期≈初始值说明脚没抬
            if "eval/episode_swing_peak" in metrics:
                self.writer.add_scalar("diag/swing_peak",
                                       float(metrics["eval/episode_swing_peak"]), num_steps)

        # 2.2 站立基线对照（每个 eval 打一条，方向：eval 分量应明显高于基线）
        lin_base, ang_base = self._standing_tracking_baseline()
        if lin_base is not None:
            self.writer.add_scalar("diag/tracking_lin_vel_score_if_standing", lin_base, num_steps)
            self.writer.add_scalar("diag/tracking_ang_vel_score_if_standing", ang_base, num_steps)

        # 2.3 训练进度 / 速度 / 预计剩余时间
        sps = float(metrics.get("training/sps", 0.0) or 0.0)
        if sps > 0 and self.num_timesteps:
            remaining_h = max(self.num_timesteps - num_steps, 0) / sps / 3600.0
            self.writer.add_scalar("progress/eta_hours", remaining_h, num_steps)
        if self.num_timesteps:
            self.writer.add_scalar("progress/percent_complete",
                                   100.0 * num_steps / self.num_timesteps, num_steps)

        # ===== 3. 新最优检测 =====
        if reward == reward and reward > self.best_eval_reward:  # reward==reward 排除 NaN
            is_first = self.best_eval_reward == -float("inf")
            self.best_eval_reward = reward
            self.writer.add_scalar("best/eval_episode_reward", reward, num_steps)
            if not is_first:
                self.tlog(f"★ 新最优模型: step={num_steps} "
                          f"eval/episode_reward={reward:.4f}")

        # ===== 4. 全量指标写入 training_log.txt =====
        self.tlog(
            f"eval step={num_steps}: reward={reward:.4f} ±{metrics.get('eval/episode_reward_std', 0):.4f} "
            f"| 回合长度={avg_len:.0f} | 每步奖励={reward / avg_len if avg_len else 0:.4f} "
            f"| 熵={metrics.get('training/entropy_loss', float('nan')):.4f} "
            f"KL={metrics.get('training/kl_mean', float('nan')):.4f} "
            f"lr={metrics.get('training/learning_rate', float('nan')):.2e} "
            f"sps={sps:.0f}"
        )
        if reward_components and avg_len > 0:
            self.tlog("  奖励分量(回合累计|归一化得分0-1): " + "  ".join(
                f"{k}={v:.1f}|{v / (avg_len * scales[k]) :.2f}" if scales.get(k) else f"{k}={v:.1f}"
                for k, v in reward_components.items()
            ))
        if cost_components:
            self.tlog("  代价分量(回合累计): " + "  ".join(
                f"{k}={v:.2f}" for k, v in cost_components.items()
            ))

        # ===== 5. 控制台进度摘要 =====
        # 所有 print 都带 flush=True：训练是长进程，且 stdout 常被重定向到
        # 文件（nohup/管道），Python 默认块缓冲会把日志积压几小时才一次性
        # 写出（已实测发生过），必须显式刷新才能实时看到。
        self._eval_count += 1
        pct = (100.0 * num_steps / self.num_timesteps
               if self.num_timesteps else 0.0)
        filled = int(round(pct * 28 / 100))
        bar = "█" * filled + "░" * (28 - filled)
        elapsed = time.monotonic() - self.train_start_time
        # ETA 用实际时钟外推（elapsed / 进度比例），比用瞬时 sps 更稳
        eta_s = 0.0
        if num_steps > 0 and self.num_timesteps:
            eta_s = max(elapsed * (self.num_timesteps - num_steps) / num_steps, 0.0)

        def _hms(sec: float) -> str:
            sec = int(sec)
            h, rem = divmod(sec, 3600)
            m, s = divmod(rem, 60)
            return f"{h:02d}:{m:02d}:{s:02d}"

        # step 0（未训练策略评测）无法外推 ETA
        eta_str = _hms(eta_s) if num_steps > 0 else "待首次有效评测"

        sep = "=" * 66
        print(sep, flush=True)
        print(f"进度 #{self._eval_count} {bar} {pct:5.1f}%", flush=True)
        print(f"  步数 : {num_steps:,} / {self.num_timesteps:,} "
              f"(剩余 {max(self.num_timesteps - num_steps, 0):,})", flush=True)
        print(f"  时间 : 已用 {_hms(elapsed)} | 预计还需 {eta_str} "
              f"| 预计完成 {(datetime.now() + timedelta(seconds=eta_s)).strftime('%H:%M:%S')} "
              f"(预计总时长 {_hms(elapsed + eta_s)})", flush=True)
        print(f"  速度 : sps={sps:,.0f} 步/秒", flush=True)
        print(f"  评测 : reward={reward:.4f}±{float(metrics.get('eval/episode_reward_std', 0) or 0):.4f} "
              f"| 回合长度={avg_len:.0f} "
              f"| 每步奖励={reward / avg_len if avg_len else 0.0:.4f}", flush=True)
        print(f"  训练 : 熵={metrics.get('training/entropy_loss', float('nan')):.4f} "
              f"KL={metrics.get('training/kl_mean', float('nan')):.4f} "
              f"lr={metrics.get('training/learning_rate', float('nan')):.2e}", flush=True)
        # 打印各代价项，便于观察惩罚项收敛情况（键不存在时静默跳过）
        costs = "  ".join(
            f"{k.split('/')[-1]}={float(v):.3f}"
            for k, v in metrics.items() if k.startswith("cost/")
        )
        if costs:
            print(f"  代价 : {costs}", flush=True)
        if reward_components and avg_len > 0:
            comps = "  ".join(
                f"{k}={v:.1f}" for k, v in reward_components.items()
            )
            print(f"  奖励分量(回合累计): {comps}", flush=True)
        print(sep, flush=True)

    '''
        这是一个 回调函数 ，在 PPO 训练过程中定期被调用，用于：

        1. 保存模型检查点
        2. 导出 ONNX 模型
    '''
    def policy_params_fn(self, current_step, make_policy, params):
        self.tlog(f"policy_params_fn 触发 (step: {current_step})，开始保存 checkpoint / 导出 ONNX")
        # 所有产物都写进本次训练的 run_dir: checkpoints/<时间戳>/
        # PyTreeCheckpointer ：Orbax 提供的检查点保存器，支持保存 JAX 的 PyTree 结构
        orbax_checkpointer = ocp.PyTreeCheckpointer()
        # 根据参数结构自动生成保存配置
        save_args = orbax_utils.save_args_from_target(params)

        # 1) orbax 原生 checkpoint（用于继续训练 / restore），按步数命名
        ckpt_path = self.run_dir / f"checkpoint_{current_step}"
        print(f"Saving checkpoint (step: {current_step}): {ckpt_path}")
        # 保存格式：Orbax 原生格式（包含参数树结构）,force=True ：强制覆盖已存在的检查点
        orbax_checkpointer.save(
            str(ckpt_path), params, force=True, save_args=save_args
        )

        # 2) 部署用 ONNX，按步数留档一份
        # 延迟导入：只有真正导出 ONNX 时才加载 TensorFlow / tf2onnx，
        # 训练环境不需要与 TF 同时初始化，降低依赖耦合。
        from export_onnx import export_onnx

        onnx_export_path = self.run_dir / f"policy_{current_step}.onnx"
        export_onnx(
            params,
            self.action_size,
            self.ppo_params,
            self.obs_size,  # may not work
            output_path=str(onnx_export_path),
            # 一致性校验：用 JAX 策略对同一批观测做推理，与导出的 TF/ONNX
            # 网络比较输出误差，超阈值直接抛异常，杜绝带错误权重静默导出
            make_policy=make_policy,
            # 随 ONNX 保存的部署配置（推理端读取，替代硬编码）
            config_info=self._build_policy_config_info(),
        )
        self.tlog(f"已保存: {ckpt_path.name}/ + {onnx_export_path.name} "
                  f"({onnx_export_path.stat().st_size / 1024:.0f} KB)")

        # 3) 训练过程中 best.onnx 始终指向"最新"一份（保证随时可部署）；
        #    训练结束后 train() 会把它替换成 eval 奖励最高的那一步
        best_onnx_path = self.run_dir / "best.onnx"
        shutil.copyfile(onnx_export_path, best_onnx_path)
        # 部署配置与 ONNX 一起同步到 best 位置
        best_cfg_src = str(onnx_export_path).rsplit(".", 1)[0] + "_config.json"
        if Path(best_cfg_src).exists():
            shutil.copyfile(best_cfg_src, self.run_dir / "best_config.json")
            shutil.copyfile(best_cfg_src,
                            Path(str(self.top_best_onnx_path).rsplit(".", 1)[0] + "_config.json"))
        print(f"Updated best model: {best_onnx_path}")
        # 同步覆盖 checkpoints 根目录的 best.onnx（每次训练直接覆盖）
        shutil.copyfile(onnx_export_path, self.top_best_onnx_path)
        print(f"Updated latest model (overwritten): {self.top_best_onnx_path}")

    def _build_policy_config_info(self) -> dict:
        """汇总随 ONNX 导出的部署配置（与训练端严格绑定的一组参数）。

        推理端 mujoco_infer 加载模型时会优先读取该文件，避免在推理脚本里
        手工维护一套可能与训练端脱节的硬编码参数。
        """
        cfg = getattr(self.env, "_config", None)
        info = {
            "stage": getattr(self.args, "env", "unknown"),
            "task": getattr(self.args, "task", "unknown"),
            "obs_size": int(self.obs_size),
            "action_size": int(self.action_size),
        }
        if cfg is not None:
            info.update({
                "action_scale": float(cfg.action_scale),
                "dof_vel_scale": float(cfg.dof_vel_scale),
                "max_motor_velocity": float(cfg.max_motor_velocity),
                "use_motor_speed_limits": bool(cfg.use_motor_speed_limits),
                "ankle_feedforward": bool(cfg.ankle_feedforward),
                "command_ranges": {
                    "lin_vel_x": list(cfg.lin_vel_x),
                    "lin_vel_y": list(cfg.lin_vel_y),
                    "ang_vel_yaw": list(cfg.ang_vel_yaw),
                },
                "actor_obs_linvel": bool(cfg.actor_obs_linvel),
                "obs_layout_version": (
                    "v2_actor_linvel" if cfg.actor_obs_linvel else "v1_86dim"
                ),
            })
        if getattr(self.env, "actuator_names", None) is not None:
            # 执行器顺序必须与部署模型一致，推理端会做断言校验
            info["actuator_names"] = list(self.env.actuator_names)
        return info

    def train(self) -> None:
        # 加载一套预调好的 PPO 标准配置；
        # 伯克利人形机器人、平地、支持摇杆操控任务的现成超参模板（学习率、批次、更新轮数、gamma、lambda 等）
        self.ppo_params = locomotion_params.brax_ppo_config(
            "BerkeleyHumanoidJoystickFlatTerrain"
        )  # TODO
        # 把参数对象转为普通字典，方便后续修改、删除键。
        self.ppo_training_params = dict(self.ppo_params)

        # 此时 env 已在 main.py 的子类 __init__ 里构造完成，把完整配置写进日志
        self.tlog_header()
        self.tlog(f"运行日志与 tensorboard 事件目录: {self.run_dir}")

        # ===== tensorboard 超参面板（HPARAMS 标签页可横向对比多次训练）=====
        try:
            self.writer.add_hparams(
                {
                    "num_envs": int(getattr(self.args, "num_envs", 0)),
                    "num_minibatches": int(getattr(self.args, "num_minibatches", 0)),
                    "num_evals": int(getattr(self.args, "num_evals", 0)),
                    "num_timesteps": self.num_timesteps,
                    "learning_rate": getattr(self.args, "learning_rate", None)
                    or self.ppo_training_params.get("learning_rate", 0.0),
                    "entropy_cost": getattr(self.args, "entropy_cost", None)
                    or self.ppo_training_params.get("entropy_cost", 0.0),
                    "discounting": getattr(self.args, "discounting", None)
                    or self.ppo_training_params.get("discounting", 0.0),
                    "unroll_length": getattr(self.args, "unroll_length", None)
                    or self.ppo_training_params.get("unroll_length", 0),
                },
                {"best/eval_episode_reward": 0.0},
            )
            # 配置快照以文本形式存进 tensorboard（TEXT 标签页）
            cfg = getattr(self.env, "_config", None)
            if cfg is not None:
                self.writer.add_text(
                    "config",
                    f"奖励权重: {dict(cfg.reward_config.scales)}<br/>"
                    f"tracking_sigma: {cfg.reward_config.tracking_sigma}<br/>"
                    f"指令范围: vx={list(cfg.lin_vel_x)} vy={list(cfg.lin_vel_y)} wz={list(cfg.ang_vel_yaw)}<br/>"
                    f"噪声: level={cfg.noise_config.level}, "
                    f"动作延迟[{cfg.noise_config.action_min_delay},{cfg.noise_config.action_max_delay}]<br/>"
                    f"推力: magnitude={list(cfg.push_config.magnitude_range)}<br/>"
                    f"PPO: {self.ppo_training_params}",
                    0,
                )
        except Exception as e:
            print(f"写入 hparams/text 失败（不影响训练）: {e}")

        if "network_factory" in self.ppo_params:
            network_factory = functools.partial(
                ppo_networks.make_ppo_networks, **self.ppo_params.network_factory
            )
            del self.ppo_training_params["network_factory"]
        else:
            network_factory = ppo_networks.make_ppo_networks

        # ===== 训练规模参数（命令行可覆盖，默认值针对 CPU-only 的 Mac 调过）=====
        num_envs = int(getattr(self.args, "num_envs", 2048))
        num_evals = int(getattr(self.args, "num_evals", 10))
        num_eval_envs = int(getattr(self.args, "num_eval_envs", 32))
        num_minibatches = int(getattr(self.args, "num_minibatches", 32))
        episode_length = int(
            getattr(self.args, "episode_length", self.ppo_params.episode_length)
        )
        unroll_length = int(
            getattr(self.args, "unroll_length", None) or self.ppo_params.unroll_length
        )

        # ===== 可选的 PPO 超参覆盖（命令行传了才覆盖模板值）=====
        for key in (
            "learning_rate",
            "num_updates_per_batch",
            "entropy_cost",
            "clipping_epsilon",
            "discounting",
        ):
            value = getattr(self.args, key, None)
            if value is not None:
                if key in self.ppo_training_params:
                    self.ppo_training_params[key] = value
                else:
                    print(f"警告: PPO 模板中没有 {key}，忽略该覆盖")

        # brax 要求：batch_size * num_minibatches 能被 num_envs 整除。
        # 这里直接取 batch_size = num_envs / num_minibatches，
        # 使 "一次梯度更新消耗 batch_size 条样本" 与 "每次迭代采集 num_envs*unroll 条"
        # 完全对齐（否则 brax 会按 8 倍的 env_step 记账，并偷偷把同一批数据多训 N 遍）
        if num_envs % num_minibatches != 0:
            raise ValueError(
                f"num_envs({num_envs}) 必须能被 num_minibatches({num_minibatches}) 整除"
            )
        batch_size = num_envs // num_minibatches

        self.ppo_training_params["num_timesteps"] = self.num_timesteps
        self.ppo_training_params["num_envs"] = num_envs
        self.ppo_training_params["batch_size"] = batch_size
        self.ppo_training_params["num_minibatches"] = num_minibatches
        self.ppo_training_params["num_evals"] = num_evals
        self.ppo_training_params["num_eval_envs"] = num_eval_envs
        self.ppo_training_params["episode_length"] = episode_length

        # 打印训练计划（迭代数 / 真实采样数 / 预估墙钟时间），避免再出现
        # "num_timesteps=150000 只够 14 次迭代、实际只采了 28 万步" 这种配置
        print(f"PPO params: {self.ppo_training_params}")
        plan = estimate_training_plan(
            num_envs=num_envs,
            num_timesteps=self.num_timesteps,
            num_evals=num_evals,
            num_minibatches=num_minibatches,
            unroll_length=unroll_length,
            batch_size=batch_size,
            num_eval_envs=num_eval_envs,
            episode_length=episode_length,
        )
        print(
            f"训练计划: 每次迭代采样 {plan['steps_per_iter']:,} 步 → "
            f"{plan['iterations']} 次迭代, 共 {plan['real_steps']:,} 真实环境步\n"
            f"          预估墙钟: rollout {plan['rollout_hours']:.1f} h + "
            f"评测 {plan['eval_hours']:.1f} h ≈ {plan['total_hours']:.1f} h"
            f"（按本机 CPU 实测吞吐估算，仅供参考）"
        )
        self.tlog(
            f"训练计划: 迭代={plan['iterations']} 每迭代采样={plan['steps_per_iter']:,} "
            f"真实环境步={plan['real_steps']:,} "
            f"预估墙钟≈{plan['total_hours']:.1f}h "
            f"(rollout {plan['rollout_hours']:.1f}h + eval {plan['eval_hours']:.1f}h)"
        )
        if plan["real_steps"] < 1_000_000:
            warn = (
                "【警告】真实采样不足 1M 步，策略基本学不会走路："
                "请把 --num_timesteps 调大（= 迭代数 × num_envs × unroll_length）"
            )
            print(warn)
            self.tlog(warn)

        train_fn = functools.partial(
            ppo.train,
            **self.ppo_training_params,
            # 随机种子：控制 PPO 采样/初始化的随机流，保证实验可复现
            # （命令行 --seed，未传时用 0，与 brax 默认一致）
            seed=int(getattr(self.args, "seed", 0) or 0),
            network_factory=network_factory,
            randomization_fn=self.randomizer,
            progress_fn=self.progress_callback,
            policy_params_fn=self.policy_params_fn,
            restore_checkpoint_path=self.restore_checkpoint_path,
        )

        '''
            Brax ppo.train 返回三元组：
                (metrics, policy_params, evaluator)
                metrics：全程训练日志（回报、损失等），代码丢弃 _
                params：训练完成的 Actor-Critic 网络权重（最重要）
                evaluator：评估器对象，代码丢弃
        '''
        _, params, _ = train_fn(
            environment=self.env, ## 主训练环境（人形平地环境，JAX 向量化环境）
            eval_env=self.eval_env, #评估环境，训练过程定期跑评估，测平均回报，不参与梯度更新
            # wrap_env_fn：环境包装函数。
            # wrap_for_brax_training 会自动添加：观测归一化、奖励标准化、自动重置等常用训练包装器。
            wrap_env_fn=wrapper.wrap_for_brax_training,
        )

        # ===== 训练结束：把最优 eval 那一步的 ONNX 定格为 best.onnx =====
        # （训练过程中 best.onnx 只是"最新"，真实的最优要到全部 eval 结束才能确定）
        # 选择标准是 _best_eval_step()：按 eval/episode_reward 选，
        # 与训练期"新最优"检测同一标准（reward 已计入存活时长与各项代价）
        best_step = self._best_eval_step()
        if best_step is not None:
            best_reward = self.eval_rewards.get(best_step, float("nan"))
            best_len = self.eval_avg_lengths.get(best_step)
            src = self.run_dir / f"policy_{best_step}.onnx"
            if src.exists():
                shutil.copyfile(src, self.run_dir / "best.onnx")
                # 用最终最优模型覆盖 checkpoints 根目录的 best.onnx
                shutil.copyfile(src, self.top_best_onnx_path)
                msg = (f"最终 best.onnx = policy_{best_step}.onnx "
                       f"(eval/episode_reward = {best_reward:.3f}"
                       + (f", avg_episode_length = {best_len:.1f}" if best_len is not None else "")
                       + f") -> {self.top_best_onnx_path}")
                print(msg)
                self.tlog(msg)
            else:
                msg = f"警告: 未找到 {src}，best.onnx 保持为最后一次导出的模型"
                print(msg)
                self.tlog(msg)
        # 对应的 orbax checkpoint 已按步数留档，续训请用该 step 的 checkpoint

        # ===== 训练结束：打印总耗时 + 写日志 footer =====
        print(f"[计时] 训练结束，总耗时: {self.elapsed_time_str()}")
        self.tlog(f"训练结束，总耗时: {self.elapsed_time_str()}")
        self.tlog_footer()
        self.writer.close()

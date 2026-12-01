import argparse
import functools
import os

import jax

try:  # 包方式运行（python -m servo_robot.main）
    from . import constants, env_config, env_main
    from .randomize import domain_randomize
    from .train_base import TrainBase
except ImportError:  # 脚本方式运行（uv run servo_robot/main.py / mjpython ...）
    import constants
    from randomize import domain_randomize
    from train_base import TrainBase
    import env_main
    import env_config

# 课程训练阶段名 → 配置函数（详见 env_config.py）
AVAILABLE_ENVS = dict(env_config.STAGE_CONFIGS)

class ServoRobotTrain(TrainBase):
    def __init__(self,args):
        super().__init__(args)
        print(f"args={args}")

        if args.env not in AVAILABLE_ENVS:
            raise ValueError(f"unknown env {args.env}, available: {list(AVAILABLE_ENVS)}")

        config_fn = AVAILABLE_ENVS[args.env]
        # 显式把同一份 config 传给训练与评估环境，保证两者配置一致；
        # 之后如需通过命令行/代码修改环境参数，只需改 env_config 即可生效
        self.env_config = config_fn()
        self.env = env_main.EnvMain(task=args.task, config=self.env_config)
        self.eval_env = env_main.EnvMain(task=args.task, config=self.env_config)
        # ===== 动力学随机化开关 =====
        # 只有阶段配置里 domain_randomization.enable=True（目前仅 sim2real）
        # 才挂接 randomize.domain_randomize；其余阶段 randomization_fn=None，
        # 在确定性动力学（固定摩擦/质量/惯量/KP）下训练，与课程设计一致。
        # 注意：观测噪声 / 延迟 / 推力由 env_config 单独控制，与此开关无关。
        if self.env_config.domain_randomization.enable:
            # floor / torso 的 ID 按名称查询后注入，避免 randomize.py 硬编码索引
            #
            # ⚠️ rng 必须在绑定阶段给出：mujoco_playground 的
            # BraxDomainRandomizationVmapWrapper 调用约定是
            # randomization_fn(mjx_model)，只传 model 一个参数；
            # 而 domain_randomize 内部 rand_dynamics 被 @jax.vmap，
            # 需要形状 (num_envs, 2) 的批量 key（key ndim=0 会报
            # "expected key_data.ndim >= 1; got ndim=0"）。
            self.randomizer = functools.partial(
                domain_randomize,
                floor_geom_id=self.env.mj_model.geom(constants.FLOOR_GEOM_NAME).id,
                torso_body_id=self.env.mj_model.body(constants.ROOT_BODY).id,
                # 脚掌碰撞 geom（TPU 鞋底）ID 同样按名称注入，
                # 用于脚掌摩擦随机化（接触有效摩擦 = 地面 μ × 脚掌 μ）
                foot_geom_ids=tuple(
                    self.env.mj_model.geom(name).id for name in constants.FEET_GEOMS
                ),
                rng=jax.random.split(
                    jax.random.PRNGKey(args.seed), args.num_envs
                ),
            )
            print("动力学随机化: 开启（sim2real 阶段）")
        else:
            self.randomizer = None
            print("动力学随机化: 关闭（确定性动力学训练）")
        self.action_size = self.env.action_size
        self.obs_size = int(self.env.observation_size["state"][0])
        # orbax 恢复时要求绝对路径，这里统一转成绝对路径
        if args.restore_checkpoint_path is not None:
            args.restore_checkpoint_path = os.path.abspath(args.restore_checkpoint_path)
        self.restore_checkpoint_path = args.restore_checkpoint_path
        print(f"Observation size :{self.obs_size}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Train servo robot")
    parser.add_argument("--output_dir",type=str,default="checkpoints",help="根目录；每次训练会在其下新建 <年_月_日_时_分_秒> 子目录，产物都在里面")
    # num_timesteps 现在等价于"真实环境步数"（batch_size*num_minibatches == num_envs 已对齐）
    # 经验值：想看到能走的策略需要 1e8 量级；本机 CPU 约 2.5M 步/小时，按能接受的时长倒推
    # 不传时默认使用当前阶段的推荐值（env_config.STAGE_TRAINING_DEFAULTS）
    parser.add_argument("--num_timesteps",type=int,default=None,help="总环境步数；不传则用该阶段推荐值（见 env_config.STAGE_TRAINING_DEFAULTS）")
    parser.add_argument("--env",type=str,default="standing",help=f"训练阶段/配置名，可选: {list(AVAILABLE_ENVS)}（课程从 standing 开始）")
    parser.add_argument("--task",type=str,default="scene_backlash",help="task to run")
    parser.add_argument("--restore_checkpoint_path",type=str,default=None,help="从 checkpoints/<时间戳>/checkpoint_<step> 恢复训练")
    # ===== 训练规模（CPU-only 机器上最影响速度的几项）=====
    parser.add_argument("--num_envs",type=int,default=2048,help="并行环境数；本机吞吐在 >=1536 后饱和，2048 是内存/速度平衡点")
    parser.add_argument("--num_minibatches",type=int,default=32,help="每次迭代切分的 minibatch 数；batch_size = num_envs // num_minibatches")
    parser.add_argument("--num_evals",type=int,default=None,help="训练中评测/存盘次数（不传则用该阶段推荐值；每次评测在 CPU 上约 5-8 分钟）")
    parser.add_argument("--num_eval_envs",type=int,default=32,help="评测并行环境数（默认模板是 128，CPU 上很浪费）")
    parser.add_argument("--episode_length",type=int,default=1000,help="每个回合的控制步数上限（1000 步 = 20s；调小可显著减少评测时间）")
    # ===== 可选 PPO 超参覆盖（不传则用 BerkeleyHumanoid 模板值）=====
    parser.add_argument("--learning_rate",type=float,default=None,help="PPO 学习率覆盖（模板默认 3e-4 量级）")
    parser.add_argument("--num_updates_per_batch",type=int,default=None,help="每次迭代对同一批数据做几轮 PPO 更新（模板默认 4）")
    parser.add_argument("--unroll_length",type=int,default=None,help="每次 rollout 的 unroll 步数（模板默认，影响每次迭代采样量 = num_envs*unroll）")
    parser.add_argument("--entropy_cost",type=float,default=None,help="熵正则系数（越大探索越多）")
    parser.add_argument("--clipping_epsilon",type=float,default=None,help="PPO clip 系数（模板默认 0.3）")
    parser.add_argument("--discounting",type=float,default=None,help="折扣因子 gamma（模板默认 0.97）")
    parser.add_argument("--seed",type=int,default=0,help="随机种子（PPO 采样/网络初始化；同种子+同参数应可复现结果）")
    args = parser.parse_args()

    # ===== 训练规模缺省值：按阶段取推荐值（显式传参永远优先）=====
    # 各阶段的任务难度差异很大（standing 2M 步就够，sim2real 需要 20M+），
    # 统一默认值要么浪费（早期阶段）、要么不够（后期阶段），故按阶段区分。
    stage_defaults = env_config.STAGE_TRAINING_DEFAULTS.get(args.env, {})
    if args.num_timesteps is None:
        args.num_timesteps = int(stage_defaults.get("num_timesteps", 8_192_000))
        print(f"[默认值] --num_timesteps 未指定，使用 {args.env} 阶段推荐值: "
              f"{args.num_timesteps:,}")
    if args.num_evals is None:
        args.num_evals = int(stage_defaults.get("num_evals", 10))
        print(f"[默认值] --num_evals 未指定，使用 {args.env} 阶段推荐值: {args.num_evals}")

    trainer = ServoRobotTrain(args)
    trainer.train()

if __name__ == "__main__":
    main()


"""
# 冒烟：10 次迭代，约 10 分钟（含编译）
mjpython servo_robot/main.py --num_envs 512 --num_timesteps 204800 --num_evals 3 --num_eval_envs 8 --episode_length 200
mjpython servo_robot/main.py --num_envs 128 --num_timesteps 204800 --num_evals 3
# 本机正式跑（默认 --env standing，课程阶段 1）
uv run servo_robot/main.py

# 课程训练：按阶段依次训练，每阶段用 --restore_checkpoint_path 继承上一阶段 checkpoint
uv run servo_robot/main.py --env standing
uv run servo_robot/main.py --env basic_walking   --restore_checkpoint_path checkpoints/2026_11_18_213153/checkpoint_8478720
uv run servo_robot/main.py --env stable_walking  --restore_checkpoint_path checkpoints/<ts2>/checkpoint_<step>

# 阶段 4 推荐拆成三个子阶段（侧移、转向逐项打开），也可用 multi_direction 一次打开
uv run servo_robot/main.py --env multi_direction_4a --restore_checkpoint_path checkpoints/<ts3>/checkpoint_<step>
uv run servo_robot/main.py --env multi_direction_4b --restore_checkpoint_path checkpoints/<ts4>/checkpoint_<step>
uv run servo_robot/main.py --env multi_direction_4c --restore_checkpoint_path checkpoints/<ts5>/checkpoint_<step>
uv run servo_robot/main.py --env walking         --restore_checkpoint_path checkpoints/<ts6>/checkpoint_<step>
uv run servo_robot/main.py --env sim2real        --restore_checkpoint_path checkpoints/<ts7>/checkpoint_<step>
# 阶段名可用: standing / basic_walking / stable_walking / multi_direction(_4a/_4b/_4c) / walking / sim2real

# 通宵跑（≈10 h，20M 真实步）
mjpython servo_robot/main.py --num_timesteps 20000000

# 续训
uv run servo_robot/main.py --restore_checkpoint_path checkpoints/<ts>/checkpoint_<step>

"""
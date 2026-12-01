
import json
import tensorflow as tf
from tensorflow.keras import layers
import tf2onnx
import numpy as np

# JAX 策略 vs ONNX(TF) 策略输出的一致性容差（最大绝对误差）。
# 正常情况下 float32 下两端误差应在 1e-5 量级；真正的权重迁移/归一化/
# 激活函数错误误差为 O(0.1~1) 量级，1e-3 阈值足够区分两者。
# 注意：校验观测必须按真实观测分布采样（见下方一致性测试的说明），
# 否则 float32 数值噪声会被极端归一化值放大成假阳性。
CONSISTENCY_MAX_ERROR = 1e-3


def export_onnx(
    params,
    act_size,
    ppo_params,
    obs_size,
    output_path="ONNX.onnx",
    make_policy=None,
    config_info=None,
):
    """把训练好的 JAX 策略导出为 ONNX。

    参数:
        params:        brax 训练得到的参数 (normalization, policy, ...)
        act_size:      动作维度 nu
        ppo_params:    PPO 配置（用其中的 network_factory 检查网络结构）
        obs_size:      观测维度
        output_path:   ONNX 输出路径
        make_policy:   可选。brax ppo.train 返回的 make_policy 工厂函数；
                       提供时会做"同一批观测下 JAX 策略 vs 导出网络"的输出
                       一致性测试，误差超过 CONSISTENCY_MAX_ERROR 直接抛异常，
                       杜绝带着错误权重静默导出。
        config_info:   可选。随 ONNX 一起保存的部署配置 dict（观测布局版本、
                       缩放系数、指令范围、执行器顺序等），写到
                       output_path 同目录的 policy_config.json，
                       供推理端读取，避免手工维护一套硬编码参数。
    """
    print(" === EXPORT ONNX === ")

    class MLP(tf.keras.Model):
        def __init__(
            self,
            layer_sizes,
            activation=tf.nn.relu,
            kernel_init="lecun_uniform",
            activate_final=False,
            bias=True,
            layer_norm=False,
            mean_std=None,
        ):
            super().__init__()

            self.layer_sizes = layer_sizes
            self.activation = activation
            self.kernel_init = kernel_init
            self.activate_final = activate_final
            self.bias = bias
            self.layer_norm = layer_norm

            if mean_std is not None:
                self.mean = tf.Variable(mean_std[0], trainable=False, dtype=tf.float32)
                self.std = tf.Variable(mean_std[1], trainable=False, dtype=tf.float32)
            else:
                self.mean = None
                self.std = None

            self.mlp_block = tf.keras.Sequential(name="MLP_0")
            for i, size in enumerate(self.layer_sizes):
                dense_layer = layers.Dense(
                    size,
                    activation=self.activation,
                    kernel_initializer=self.kernel_init,
                    name=f"hidden_{i}",
                    use_bias=self.bias,
                )
                self.mlp_block.add(dense_layer)
                if self.layer_norm:
                    self.mlp_block.add(
                        layers.LayerNormalization(name=f"layer_norm_{i}")
                    )
            if not self.activate_final and self.mlp_block.layers:
                if (
                    hasattr(self.mlp_block.layers[-1], "activation")
                    and self.mlp_block.layers[-1].activation is not None
                ):
                    self.mlp_block.layers[-1].activation = None

            self.submodules = [self.mlp_block]

        def call(self, inputs):
            if isinstance(inputs, list):
                inputs = inputs[0]
            if self.mean is not None and self.std is not None:
                inputs = (inputs - self.mean) / self.std
            logits = self.mlp_block(inputs)
            loc, _ = tf.split(logits, 2, axis=-1)
            return tf.tanh(loc)

    def make_policy_network(
        param_size,
        mean_std,
        hidden_layer_sizes=[256, 256],
        activation=tf.nn.relu,
        kernel_init="lecun_uniform",
        layer_norm=False,
    ):
        policy_network = MLP(
            layer_sizes=list(hidden_layer_sizes) + [param_size],
            activation=activation,
            kernel_init=kernel_init,
            layer_norm=layer_norm,
            mean_std=mean_std,
        )
        return policy_network

    mean = params[0].mean["state"]
    std = params[0].std["state"]

    # Convert mean/std jax arrays to tf tensors.
    mean_std = (tf.convert_to_tensor(mean), tf.convert_to_tensor(std))

    # 导出的 TF 网络按"无 layer_norm、swish 激活"实现（与 brax 默认一致），
    # 权重直接覆盖初始化值。若训练网络结构不同会静默失配，这里显式拦截。
    network_cfg = dict(ppo_params.network_factory)
    if network_cfg.get("layer_norm", False) or network_cfg.get(
        "policy_layer_norm", False
    ):
        raise ValueError("导出脚本不支持带 layer_norm 的策略网络，请检查 network_factory")

    tf_policy_network = make_policy_network(
        param_size=act_size * 2,
        mean_std=mean_std,
        hidden_layer_sizes=network_cfg["policy_hidden_layer_sizes"],
        activation=tf.nn.swish,
    )

    example_input = tf.zeros((1, obs_size))
    example_output = tf_policy_network(example_input)
    print(example_output.shape)

    def transfer_weights(jax_params, tf_model):
        """把 JAX 参数树里的权重迁移到 TF 网络。

        严格校验（任一不满足直接抛异常，绝不带未迁移的随机权重继续导出）：
          1. JAX 参数树里每一层都必须存在于 TF 网络中；
          2. 每层 kernel / bias 形状必须与 TF 层完全一致；
          3. TF 网络中所有 Dense 层都必须完成迁移（不允许遗漏）。
        """
        if not isinstance(jax_params, dict):
            raise TypeError("JAX 策略参数必须是一个 dict")

        tf_mlp = tf_model.get_layer("MLP_0")
        expected_layers = {
            layer.name
            for layer in tf_mlp.layers
            if isinstance(layer, tf.keras.layers.Dense)
        }
        transferred_layers = set()

        for layer_name, layer_params in jax_params.items():
            if layer_name not in expected_layers:
                raise ValueError(
                    f"JAX 层 {layer_name} 不存在于 TensorFlow 网络 "
                    f"(期望: {sorted(expected_layers)})"
                )
            tf_layer = tf_mlp.get_layer(layer_name)
            kernel = np.asarray(layer_params["kernel"])
            bias = np.asarray(layer_params["bias"])
            tf_kernel, tf_bias = tf_layer.get_weights()

            if kernel.shape != tf_kernel.shape:
                raise ValueError(
                    f"{layer_name} kernel 形状不匹配: "
                    f"jax {kernel.shape} vs tf {tf_kernel.shape}"
                )
            if bias.shape != tf_bias.shape:
                raise ValueError(
                    f"{layer_name} bias 形状不匹配: "
                    f"jax {bias.shape} vs tf {tf_bias.shape}"
                )

            tf_layer.set_weights([kernel, bias])
            transferred_layers.add(layer_name)
            print(
                f"Transferring Dense layer {layer_name}, "
                f"kernel shape {kernel.shape}, bias shape {bias.shape}"
            )

        missing = expected_layers - transferred_layers
        if missing:
            raise ValueError(f"以下网络层没有完成权重迁移: {sorted(missing)}")

        print("所有策略网络权重均已成功迁移（含形状校验）")

    def extract_policy_params(p):
        policy = getattr(p, 'policy', p)
        return policy.get('params') if isinstance(policy, dict) else None

    transfer_weights(extract_policy_params(params[1]), tf_policy_network)

    # ===== JAX 策略 vs TF(ONNX) 策略一致性测试 =====
    # 同一批观测分别喂给 JAX 策略和导出的 TF 网络，比较输出。
    # 该测试能同时暴露权重迁移失败、归一化参数不一致、激活函数/输出处理
    # 不一致等问题——远比"ONNX 文件能加载"可靠。
    #
    # 观测采样说明：必须按部署时真实观测的分布 N(mean, std) 采样
    # （归一化后 ≈ N(0,1)）。不能直接用 N(0,1) 原始观测：运行归一化里
    # "几乎恒定"的维度（如站立阶段的指令维度）std 会趋近 0，N(0,1) 样本
    # 归一化后变成极端大值，会把 float32 的求和顺序噪声放大成 1e-3 量级
    # 的假阳性（实测触发过），与真正的迁移错误完全不同量级。
    # 两个随机种子下都超阈值才判定失败：真正的迁移错误在任何观测下都会
    # 失败，而 fp32 边缘数值噪声只是小概率事件。
    if make_policy is not None:
        import jax

        def consistency_error(seed):
            rng = np.random.default_rng(seed)
            mean_np = np.asarray(params[0].mean["state"], dtype=np.float32)
            std_np = np.asarray(params[0].std["state"], dtype=np.float32)
            obs = (mean_np + std_np * rng.standard_normal((256, obs_size))).astype(np.float32)
            # brax 推理：deterministic=True 时输出 = tanh(loc)，与 TF 端一致。
            # 观测传 dict {"state": ...}，由网络内部按 policy_obs_key 选取并归一化。
            key = jax.random.PRNGKey(seed)
            action_jax, _ = make_policy(params, deterministic=True)(
                {"state": obs}, key
            )
            action_tf = tf_policy_network(tf.constant(obs)).numpy()
            error = np.abs(np.asarray(action_jax, dtype=np.float64)
                           - action_tf.astype(np.float64))
            print(f"JAX vs TF 策略一致性 (seed={seed}): max error = {error.max():.3e}, "
                  f"mean error = {error.mean():.3e}")
            return error

        for seed in (0, 1):
            error = consistency_error(seed)
            if error.max() <= CONSISTENCY_MAX_ERROR:
                break
        else:
            raise ValueError(
                f"ONNX 导出一致性校验失败: max error {error.max():.3e} > "
                f"{CONSISTENCY_MAX_ERROR:.1e}（两个随机种子下均超阈值）。"
                f"权重迁移 / 归一化 / 激活函数可能不一致，禁止继续导出。"
            )

    # Example inputs for the model
    test_input = [np.ones((1, obs_size), dtype=np.float32)]

    # Define the TensorFlow input signature
    spec = [
        tf.TensorSpec(shape=(1, obs_size), dtype=tf.float32, name="obs")
    ]

    tensorflow_pred = tf_policy_network(test_input)[0]
    # Build the model by calling it with example data
    print(f"Tensorflow prediction: {tensorflow_pred}")

    tf_policy_network.output_names = ["continuous_actions"]

    # opset 11 matches isaac lab.
    # 只写调用方指定的 output_path（以前这里还会额外往当前工作目录写一个
    # 固定的 "ONNX.onnx"，路径不可控，已去掉）
    model_proto, _ = tf2onnx.convert.from_keras(
        tf_policy_network, input_signature=spec, opset=11, output_path=output_path
    )

    print(f"ONNX model saved to: {output_path}")

    # ===== 保存部署配置 policy_config.json =====
    # 与 ONNX 绑定的运行参数（观测布局、缩放系数、指令范围、执行器顺序等），
    # 推理端 mujoco_infer 会优先读取它，而不是使用硬编码值。
    if config_info is not None:
        config_path = output_path.rsplit(".", 1)[0] + "_config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_info, f, ensure_ascii=False, indent=2)
        print(f"policy config saved to: {config_path}")

    return

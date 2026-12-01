# 导入 onnxruntime：ONNX 模型的官方推理引擎
# onnxruntime 是一个跨平台的高性能推理库，可以在 CPU/GPU 上运行 ONNX 模型
# 与训练时用的 JAX/Flax 不同，onnxruntime 专注于"推理"（前向计算），不需要梯度
import onnxruntime
# numpy：观测/动作数组类型转换
import numpy as np


class OnnxInfer:
    """
    ONNX 模型推理器。

    作用：
      加载一个训练好的 ONNX 策略模型，提供 infer() 方法做前向推理。
      在机器人控制循环中，每一步把观测向量喂给模型，模型输出动作向量。

    使用场景：
      1. MuJoCo 仿真推理（mujoco_infer.py 调用）
      2. 真机部署（机器人控制器调用）
      3. 性能测试（本文件底部的 __main__ 部分）

    典型流程：
      训练阶段（JAX）：  观测 → Flax MLP → 动作   (需要 GPU，可微分)
      导出阶段：         Flax 参数 → ONNX 文件
      推理阶段（本类）：  观测 → ONNX 模型 → 动作   (CPU 即可，不可微分)
    """

    def __init__(self, onnx_model_path, input_name="obs", awd=False):
        """
        初始化推理器，加载 ONNX 模型。

        参数:
          onnx_model_path (str): ONNX 模型文件的路径（如 "checkpoints/xxx.onnx"）
          input_name (str):      模型输入张量的名称（默认 "obs"）
                                 这个名字在导出 ONNX 时定义，必须与导出时一致
          awd (bool):            "add wrapper dimension" 的缩写
                                 是否给输入/输出加一层包装维度
                                 - False：输入 shape = (obs_size,)，输出 shape = (act_size,)
                                 - True：输入 shape = (1, obs_size)，输出 shape = (1, act_size)
                                 某些导出方式会在模型外层包一个 batch 维度，需要用 awd=True 匹配
        """
        # 保存模型路径（仅记录用，实际加载在下面完成）
        self.onnx_model_path = onnx_model_path

        # 创建 ONNX Runtime 推理会话（InferenceSession）
        # 这是 onnxruntime 的核心对象，负责加载模型并执行推理
        #
        # providers=["CPUExecutionProvider"]：
        #   指定使用 CPU 执行推理（不用 GPU）
        #   真机部署时通常只有 CPU，所以这里硬编码用 CPU
        #   如果有 GPU，可以改成 ["CUDAExecutionProvider"] 或 ["CoreMLExecutionProvider"]（Mac）
        self.ort_session = onnxruntime.InferenceSession(
            self.onnx_model_path, providers=["CPUExecutionProvider"]
        )

        # 保存输入张量的名称
        # ONNX 模型可能有多个输入，每个输入都有名字
        # 这里记录我们要喂的输入叫什么名字（默认 "obs"）
        model_inputs = self.ort_session.get_inputs()
        input_names = [i.name for i in model_inputs]
        # 兼容导出时输入名不是 "obs" 的情况：拿不到就退回用模型第一个输入
        self.input_name = input_name if input_name in input_names else input_names[0]

        # 保存是否需要包装维度的标志
        self.awd = awd

        # 记录模型期望的观测维度 / 输出动作维度（推理时用来校验观测拼装是否正确）
        in_shape = model_inputs[0].shape
        self.obs_size = int(in_shape[-1]) if isinstance(in_shape[-1], int) else None
        out_shape = self.ort_session.get_outputs()[0].shape
        self.action_size = (
            int(out_shape[-1]) if isinstance(out_shape[-1], int) else None
        )

    def infer(self, inputs):
        """
        执行一次前向推理。

        参数:
          inputs (np.ndarray): 观测向量
            - awd=False 时：shape = (obs_size,)，一维数组
            - awd=True 时：shape = (obs_size,)，但内部会包装成 (1, obs_size)

        返回:
          np.ndarray: 动作向量
            - awd=False 时：shape = (act_size,)
            - awd=True 时：shape = (act_size,)（已从 (1, act_size) 解包）

        性能说明:
          单次推理通常在 0.1~1 毫秒级别（CPU），满足 50Hz 控制频率（20ms/步）的要求
        """
        if self.awd:
            # ===== awd=True 分支：需要包装/解包维度 =====
            #
            # 输入处理：把一维观测包装成 (1, obs_size) 的 batch
            # 注意必须显式转成 float32：ONNX 模型的输入类型是 float32，
            # 传 float64 会报类型不匹配。
            obs = np.asarray(inputs, dtype=np.float32).reshape(1, -1)
            outputs = self.ort_session.run(None, {self.input_name: obs})
            # outputs[0] shape = (1, act_size)，取出 batch 中的第一条
            return np.asarray(outputs[0][0], dtype=np.float64)
        else:
            # ===== awd=False 分支：直接推理，不包装维度 =====
            obs = np.asarray(inputs, dtype=np.float32).reshape(-1)
            outputs = self.ort_session.run(None, {self.input_name: obs})
            return np.asarray(outputs[0], dtype=np.float64)


# ===== 命令行测试入口 =====
# 直接运行本文件（python onnx_infer.py -o xxx.onnx）会执行下面的代码
# 目的：测试 ONNX 模型的推理速度（FPS）
if __name__ == "__main__":
    # argparse：命令行参数解析库
    import argparse
    # time：计时库（测量推理耗时）
    import time

    # 创建命令行参数解析器
    parser = argparse.ArgumentParser()
    # -o / --onnx_model_path：指定 ONNX 模型路径（必填）
    parser.add_argument("-o", "--onnx_model_path", type=str, required=True)
    # 解析命令行参数
    args = parser.parse_args()

    # 创建推理器实例，启用 awd 模式
    oi = OnnxInfer(args.onnx_model_path, awd=True)

    # 观测维度直接从模型输入 shape 读取，避免手写数字与训练不一致
    obs_size = oi.obs_size
    print(f"obs_size={obs_size}, action_size={oi.action_size}")

    # times 列表：记录每次推理的耗时（秒）
    times = []

    # 跑 1000 次推理，统计平均耗时和 FPS
    for i in range(1000):
        # 生成随机观测向量（模拟传感器读数）
        inputs = np.random.uniform(size=obs_size).astype(np.float32)

        # 记录开始时间
        start = time.time()

        # 执行推理
        action = oi.infer(inputs)
        if i == 0:
            print(action)

        # 计算本次推理耗时，加入列表
        times.append(time.time() - start)

    # ===== 打印统计结果 =====
    # 平均耗时（秒）= 总耗时 / 次数
    print("Average time: ", sum(times) / len(times))
    # 平均 FPS（每秒推理次数）= 1 / 平均耗时
    print("Average fps: ", 1 / (sum(times) / len(times)))

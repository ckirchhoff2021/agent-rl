import os
from dataclasses import dataclass, field
from typing import Optional, List

@dataclass
class ModelConfig:
    teacher_model_name_or_path: str = "/data00/chenxiang/workspace/checkpoints/Qwen3.5-4B"  # 教师模型：Qwen3.5-4B
    student_model_name_or_path: str = "/data00/chenxiang/workspace/checkpoints/Qwen3-0.6B"  # 学生模型：Qwen3-0.6B
    tokenizer_name_or_path: Optional[str] = None
    model_cache_dir: str = "/data00/chenxiang/workspace/checkpoints/"
    trust_remote_code: bool = True
    use_flash_attention_2: bool = False  # Qwen3/Qwen3.5架构暂时关闭flash attention2避免兼容问题
    torch_dtype: str = "float32"  # Qwen3/Qwen3.5暂时用float32避免bfloat16下gather索引问题

@dataclass
class DataConfig:
    # 随机生成prompt配置
    num_prompts_per_epoch: int = 1000  # 每个epoch生成的prompt数量
    prompt_templates: List[str] = field(default_factory=lambda: [
        "请解释一下{concept}的概念。",
        "什么是{concept}？请用简单的语言说明。",
        "{concept}有哪些应用场景？",
        "请给出一个{concept}的例子。",
        "如何学习{concept}？",
        "{concept}和{related_concept}有什么区别？",
        "请介绍{concept}的发展历史。",
        "{concept}的优缺点是什么？",
    ])
    concepts: List[str] = field(default_factory=lambda: [
        "机器学习", "深度学习", "自然语言处理", "计算机视觉", "强化学习",
        "Transformer", "大语言模型", "神经网络", "卷积神经网络", "循环神经网络",
        "生成对抗网络", "扩散模型", "知识蒸馏", "模型量化", "参数高效微调",
        "Python编程", "数据结构", "算法", "数据库", "操作系统",
        "分布式训练", "梯度下降", "反向传播", "注意力机制", "多模态学习",
        "提示工程", "检索增强生成", "智能体", "函数调用", "思维链",
    ])
    related_concepts: List[str] = field(default_factory=lambda: [
        "传统机器学习", "统计学习", "计算机图形学", "监督学习", "无监督学习",
        "LSTM", "CNN", "小模型", "决策树", "支持向量机",
        "VAE", "流模型", "模型剪枝", "低秩分解", "全参数微调",
        "Java编程", "算法设计", "数据仓库", "计算机网络",
        "单卡训练", "随机梯度下降", "前向传播", "卷积操作", "单模态学习",
        "少样本学习", "微调", "工作流", "工具调用", "提示学习",
    ])
    max_prompt_length: int = 256
    max_response_length: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    num_responses_per_prompt: int = 4  # 每个prompt生成多少个响应用于OPD排序
    beta: float = 0.1  # DPO/OPD损失的beta参数

@dataclass
class TrainConfig:
    output_dir: str = "/data00/chenxiang/workspace/opd-train/outputs"
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-6
    weight_decay: float = 0.01
    num_train_epochs: int = 3
    max_steps: int = -1
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_strategy: str = "steps"
    save_steps: int = 200
    save_total_limit: int = 3
    eval_strategy: str = "no"
    seed: int = 42
    gradient_checkpointing: bool = True
    fp16: bool = False
    bf16: bool = True
    report_to: str = "none"
    remove_unused_columns: bool = False
    label_pad_token_id: int = -100
    max_length: int = 768  # 输入+输出最大长度
    # 教师/学生分配的GPU
    teacher_device: str = "cuda:0"  # 教师模型放在GPU0（物理GPU4，45GB空闲）
    student_devices: List[str] = field(default_factory=lambda: ["cuda:1"])  # 学生模型放在GPU1（物理GPU5）
    # 生成配置
    generate_batch_size: int = 8  # 批量生成响应的batch size

@dataclass
class LogConfig:
    log_dir: str = "/data00/chenxiang/workspace/opd-train/logs"
    log_level: str = "info"
    log_to_file: bool = True

@dataclass
class OPDConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    log: LogConfig = field(default_factory=LogConfig)

# 全局配置实例
config = OPDConfig()

# 创建必要目录
os.makedirs(config.train.output_dir, exist_ok=True)
os.makedirs(config.log.log_dir, exist_ok=True)

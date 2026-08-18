"""
Configuration classes for GRPO & OPD training.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Literal
import yaml


@dataclass
class ModelConfig:
    """Model loading configuration."""
    model_name_or_path: str = "Qwen/Qwen2.5-0.5B-Instruct"
    teacher_model_name_or_path: Optional[str] = None  # for OPD: teacher model
    tokenizer_name: Optional[str] = None
    trust_remote_code: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"])
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    bf16: bool = True
    fp16: bool = False
    use_flash_attention: bool = True
    cache_dir: Optional[str] = None


@dataclass
class DataConfig:
    """Dataset configuration."""
    dataset_name_or_path: str = "json"
    train_file: Optional[str] = None
    eval_file: Optional[str] = None
    system_prompt: Optional[str] = None
    prompt_template: str = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    response_template: str = "<|im_end|>"
    max_prompt_length: int = 512
    max_response_length: int = 1024
    max_sequence_length: int = 1536
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 4
    num_generations: int = 4  # G in GRPO: group size per prompt


@dataclass
class TrainingConfig:
    """Base training configuration shared by GRPO and OPD."""
    algorithm: Literal["grpo", "opd"] = "grpo"
    output_dir: str = "./outputs/rlhf_run"
    num_epochs: int = 3
    learning_rate: float = 5e-7
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 4
    logging_steps: int = 1
    eval_steps: int = 100
    save_steps: int = 500
    save_total_limit: int = 3
    seed: int = 42
    resume_from_checkpoint: Optional[str] = None
    report_to: List[str] = field(default_factory=lambda: ["tensorboard"])
    log_dir: str = "./outputs/logs"
    reward_fn: str = "accuracy"  # built-in: accuracy, format, length, or path to custom fn
    beta_kl: float = 0.04  # KL penalty coefficient
    gamma: float = 1.0  # discount factor
    clip_range: float = 0.2  # PPO clip range (eps)
    clip_range_value: float = 0.2
    whiten_rewards: bool = True  # normalize group rewards
    kl_estimator: Literal["k1", "k2", "k3"] = "k1"


@dataclass
class GRPOConfig(TrainingConfig):
    """GRPO-specific configuration (inherits from TrainingConfig)."""
    algorithm: str = "grpo"
    # GRPO-specific: no critic/value network needed
    # Uses group relative advantage instead of per-token value estimate


@dataclass
class OPDConfig(TrainingConfig):
    """OPD (Online Policy Distillation) specific configuration."""
    algorithm: str = "opd"
    # OPD: use teacher model for guidance
    distill_weight: float = 0.5  # weight for distillation loss (0=pure GRPO, 1=pure distill)
    distill_temperature: float = 2.0  # temperature for soft labels
    teacher_offpolicy: bool = False  # if True, teacher is frozen offline; else update online
    # Optional: mix GRPO reward loss with distillation
    use_grpo_loss: bool = True  # combine GRPO policy gradient with distillation loss


def load_config(config_path: str) -> dict:
    """Load YAML config file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_from_dict(config_dict: dict):
    """Create config dataclass instances from dictionary."""
    model_config = ModelConfig(**config_dict.get("model", {}))
    data_config = DataConfig(**config_dict.get("data", {}))
    
    algo = config_dict.get("training", {}).get("algorithm", "grpo")
    if algo == "grpo":
        train_config = GRPOConfig(**config_dict.get("training", {}))
    elif algo == "opd":
        train_config = OPDConfig(**config_dict.get("training", {}))
    else:
        raise ValueError(f"Unknown algorithm: {algo}, choose from 'grpo' or 'opd'")
    
    return model_config, data_config, train_config
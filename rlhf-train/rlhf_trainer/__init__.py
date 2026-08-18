"""
RLHF Trainer: GRPO & OPD Reinforcement Learning Training Framework
"""

__version__ = "0.1.0"
__author__ = "chenxiang.101"

from .config import GRPOConfig, OPDConfig, TrainingConfig, ModelConfig, DataConfig, config_from_dict, load_config
from .grpo import GRPOTrainer
from .opd import OPDTrainer
from .data import create_dataloader, save_dummy_data
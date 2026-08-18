#!/usr/bin/env python3
"""
Quick smoke test for the GRPO/OPD framework.
Tests that all components initialize correctly and can run a few training steps.

Usage:
    python test_framework.py
    python test_framework.py --algorithm opd
"""

import argparse
import sys
import os
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rlhf_trainer import (
    GRPOTrainer, OPDTrainer, GRPOConfig, OPDConfig,
    ModelConfig, DataConfig, config_from_dict, load_config,
    create_dataloader, save_dummy_data,
)
from rlhf_trainer.utils import (
    set_seed, get_reward_fn, compute_kl_divergence, whiten,
    AverageMeter, top_p_sample, EarlyStopping,
)


def test_imports():
    """Test that all modules import correctly."""
    print("[Test 1] Testing imports...")
    from rlhf_trainer import (
        GRPOTrainer, OPDTrainer, GRPOConfig, OPDConfig,
        ModelConfig, DataConfig, config_from_dict, load_config,
        create_dataloader, save_dummy_data,
    )
    from rlhf_trainer.utils import (
        set_seed, get_reward_fn, compute_kl_divergence, whiten,
        AverageMeter, top_p_sample, EarlyStopping,
    )
    print("  ✓ All imports successful")


def test_config():
    """Test configuration loading."""
    print("\n[Test 2] Testing config...")
    from rlhf_trainer import load_config, config_from_dict
    config_dict = load_config("configs/grpo_config.yaml")
    model_config, data_config, train_config = config_from_dict(config_dict)
    assert train_config.algorithm == "grpo"
    assert model_config.use_lora is True
    print(f"  ✓ GRPO config loaded: model={model_config.model_name_or_path}")
    
    config_dict_opd = load_config("configs/opd_config.yaml")
    model_config_opd, data_config_opd, train_config_opd = config_from_dict(config_dict_opd)
    assert train_config_opd.algorithm == "opd"
    assert hasattr(train_config_opd, "distill_weight")
    print(f"  ✓ OPD config loaded: teacher={model_config_opd.teacher_model_name_or_path}")


def test_utils():
    """Test utility functions."""
    print("\n[Test 3] Testing utility functions...")
    
    # Test reward functions
    reward_fn = get_reward_fn("accuracy")
    rewards = reward_fn(completions=["4", "Paris", "wrong"], references=["4", "Paris", "17"])
    assert rewards[0] == 1.0 and rewards[1] == 1.0 and rewards[2] == 0.0
    print("  ✓ Accuracy reward works")
    
    # Test KL divergence
    logp_pi = torch.randn(2, 10)
    logp_ref = torch.randn(2, 10)
    kl1 = compute_kl_divergence(logp_pi, logp_ref, "k1")
    kl2 = compute_kl_divergence(logp_pi, logp_ref, "k2")
    kl3 = compute_kl_divergence(logp_pi, logp_ref, "k3")
    assert kl1.shape == (2, 10)
    print("  ✓ KL divergence works")
    
    # Test whiten
    x = torch.randn(4, 8)
    x_white = whiten(x)
    assert abs(x_white.mean().item()) < 0.1
    print("  ✓ Whitening works")
    
    # Test seed
    set_seed(42)
    a = torch.randn(1)
    set_seed(42)
    b = torch.randn(1)
    assert a.item() == b.item()
    print("  ✓ Seed reproducibility works")


def test_dataloader():
    """Test data loading."""
    print("\n[Test 4] Testing dataloader...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    dummy_path = "./examples/dummy_test.jsonl"
    save_dummy_data(dummy_path, num_samples=10)
    
    dataloader = create_dataloader(
        data_path=dummy_path,
        tokenizer=tokenizer,
        batch_size=2,
        prompt_template="<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        max_prompt_length=256,
        max_response_length=128,
    )
    
    batch = next(iter(dataloader))
    assert "prompt_input_ids" in batch
    assert "references" in batch
    assert batch["prompt_input_ids"].shape[0] == 2
    print(f"  ✓ Dataloader works: batch_size={batch['prompt_input_ids'].shape[0]}")
    
    os.remove(dummy_path)


def test_grpo_trainer_single_step():
    """Test GRPO trainer can do one training step (without actually saving)."""
    print("\n[Test 5] Testing GRPO trainer single step...")
    
    from rlhf_trainer import GRPOTrainer, GRPOConfig, ModelConfig, DataConfig
    from rlhf_trainer.data import save_dummy_data, create_dataloader
    from transformers import AutoTokenizer
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model_config = ModelConfig(
        model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
        use_lora=True,
        lora_r=4,
        lora_alpha=8,
        bf16=torch.cuda.is_available(),
        use_flash_attention=False,
    )
    
    data_config = DataConfig(
        per_device_train_batch_size=1,
        num_generations=2,
        max_prompt_length=128,
        max_response_length=64,
    )
    
    train_config = GRPOConfig(
        algorithm="grpo",
        output_dir="/tmp/grpo_test",
        num_epochs=1,
        learning_rate=1e-5,
        save_steps=99999,
        logging_steps=1,
        log_dir="/tmp/grpo_test/logs",
        beta_kl=0.04,
        clip_range=0.2,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name_or_path, trust_remote_code=True, padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    dummy_path = "/tmp/grpo_dummy.jsonl"
    save_dummy_data(dummy_path, num_samples=4)
    
    dataloader = create_dataloader(
        data_path=dummy_path,
        tokenizer=tokenizer,
        batch_size=data_config.per_device_train_batch_size,
        prompt_template=data_config.prompt_template,
        max_prompt_length=data_config.max_prompt_length,
        max_response_length=data_config.max_response_length,
        system_prompt=data_config.system_prompt,
    )
    
    trainer = GRPOTrainer(
        model_config=model_config,
        data_config=data_config,
        train_config=train_config,
        tokenizer=tokenizer,
        train_dataloader=dataloader,
    )
    
    # Run 1 batch
    batch = next(iter(dataloader))
    loss, metrics, completions = trainer._compute_grpo_loss(batch)
    
    print(f"  ✓ GRPO forward pass succeeded")
    print(f"    loss = {loss.item():.4f}")
    print(f"    reward mean = {metrics['reward/mean']:.4f}")
    print(f"    KL = {metrics['loss/kl']:.4f}")
    assert not torch.isnan(loss), "Loss is NaN!"
    assert loss.item() > 0 or loss.item() < 0  # just not nan
    
    # Backward
    loss.backward()
    print("  ✓ GRPO backward pass succeeded")
    
    os.remove(dummy_path)
    import shutil
    if os.path.exists("/tmp/grpo_test"):
        shutil.rmtree("/tmp/grpo_test")


def test_opd_trainer_single_step():
    """Test OPD trainer can do one training step."""
    print("\n[Test 6] Testing OPD trainer single step...")
    
    from rlhf_trainer import OPDTrainer, OPDConfig, ModelConfig, DataConfig
    from rlhf_trainer.data import save_dummy_data, create_dataloader
    from transformers import AutoTokenizer
    
    model_config = ModelConfig(
        model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
        teacher_model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",  # same as student for quick test
        use_lora=True,
        lora_r=4,
        lora_alpha=8,
        bf16=torch.cuda.is_available(),
        use_flash_attention=False,
    )
    
    data_config = DataConfig(
        per_device_train_batch_size=1,
        num_generations=2,
        max_prompt_length=128,
        max_response_length=64,
    )
    
    train_config = OPDConfig(
        algorithm="opd",
        output_dir="/tmp/opd_test",
        num_epochs=1,
        learning_rate=1e-5,
        save_steps=99999,
        log_dir="/tmp/opd_test/logs",
        beta_kl=0.04,
        distill_weight=0.3,
        distill_temperature=2.0,
        teacher_offpolicy=True,
        use_grpo_loss=True,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name_or_path, trust_remote_code=True, padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    dummy_path = "/tmp/opd_dummy.jsonl"
    save_dummy_data(dummy_path, num_samples=4)
    
    dataloader = create_dataloader(
        data_path=dummy_path,
        tokenizer=tokenizer,
        batch_size=data_config.per_device_train_batch_size,
        prompt_template=data_config.prompt_template,
        max_prompt_length=data_config.max_prompt_length,
        max_response_length=data_config.max_response_length,
        system_prompt=data_config.system_prompt,
    )
    
    trainer = OPDTrainer(
        model_config=model_config,
        data_config=data_config,
        train_config=train_config,
        tokenizer=tokenizer,
        train_dataloader=dataloader,
    )
    
    batch = next(iter(dataloader))
    loss, metrics, completions = trainer._compute_opd_loss(batch)
    
    print(f"  ✓ OPD forward pass succeeded")
    print(f"    total loss = {loss.item():.4f}")
    print(f"    GRPO loss = {metrics['loss/grpo']:.4f}")
    print(f"    Distill loss = {metrics['loss/distill']:.4f}")
    print(f"    reward mean = {metrics['reward/mean']:.4f}")
    assert not torch.isnan(loss), "Loss is NaN!"
    
    loss.backward()
    print("  ✓ OPD backward pass succeeded")
    
    os.remove(dummy_path)
    import shutil
    if os.path.exists("/tmp/opd_test"):
        shutil.rmtree("/tmp/opd_test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", type=str, default="all", choices=["grpo", "opd", "all"])
    parser.add_argument("--skip_slow", action="store_true", help="Skip model loading tests (slow)")
    args = parser.parse_args()
    
    print("="*60)
    print("RLHF Trainer (GRPO + OPD) Framework Smoke Test")
    print("="*60)
    
    test_imports()
    test_config()
    test_utils()
    test_dataloader()
    
    if not args.skip_slow:
        if args.algorithm in ["grpo", "all"]:
            test_grpo_trainer_single_step()
        if args.algorithm in ["opd", "all"]:
            test_opd_trainer_single_step()
    
    print("\n" + "="*60)
    print("✓ ALL TESTS PASSED!")
    print("="*60)


if __name__ == "__main__":
    main()
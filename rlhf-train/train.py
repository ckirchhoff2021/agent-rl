#!/usr/bin/env python3
"""
Main training entry point for GRPO & OPD.

Usage:
    # GRPO training
    python train.py --config configs/grpo_config.yaml
    
    # OPD training
    python train.py --config configs/opd_config.yaml
    
    # Quick test with dummy data
    python train.py --config configs/grpo_config.yaml --quick_test
"""

import argparse
import os
import sys
import torch

from rlhf_trainer import (
    config_from_dict,
    load_config,
    GRPOTrainer,
    OPDTrainer,
    create_dataloader,
    save_dummy_data,
)


def parse_args():
    parser = argparse.ArgumentParser(description="GRPO / OPD RLHF Training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--quick_test", action="store_true", help="Run quick test with dummy data (50 samples, 1 epoch)")
    parser.add_argument("--device", type=str, default=None, help="Device override (cuda/cpu)")
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Load config
    print(f"Loading config from: {args.config}")
    config_dict = load_config(args.config)
    model_config, data_config, train_config = config_from_dict(config_dict)
    
    # Quick test mode
    if args.quick_test:
        print("[Quick test mode] Using dummy data, reduced parameters")
        data_config.train_file = "./examples/dummy_train.jsonl"
        save_dummy_data(data_config.train_file, num_samples=50)
        train_config.num_epochs = 1
        train_config.save_steps = 500
        train_config.max_response_length = 128
        data_config.max_response_length = 128
        data_config.num_generations = 2
        model_config.use_lora = True
        model_config.lora_r = 4
        # Use tiny model for quick test if available
        if "0.5B" not in model_config.model_name_or_path:
            model_config.model_name_or_path = "Qwen/Qwen2.5-0.5B-Instruct"
    
    # Print config summary
    print("\n" + "="*60)
    print(f"Algorithm: {train_config.algorithm}")
    print(f"Model: {model_config.model_name_or_path}")
    print(f"LoRA: {model_config.use_lora} (r={model_config.lora_r})")
    print(f"Data: {data_config.train_file}")
    print(f"Epochs: {train_config.num_epochs}")
    print(f"LR: {train_config.learning_rate}")
    print(f"Batch size: {data_config.per_device_train_batch_size}")
    print(f"Group size (G): {data_config.num_generations}")
    print(f"Output: {train_config.output_dir}")
    print("="*60 + "\n")
    
    # Check GPU
    if torch.cuda.is_available():
        print(f"GPU available: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("WARNING: No GPU detected, training on CPU will be extremely slow!")
    
    # Create output dirs
    os.makedirs(train_config.output_dir, exist_ok=True)
    
    # Create dataloader
    print("Creating dataloader...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.tokenizer_name or model_config.model_name_or_path,
        trust_remote_code=model_config.trust_remote_code,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"
    
    train_dataloader = create_dataloader(
        data_path=data_config.train_file,
        tokenizer=tokenizer,
        batch_size=data_config.per_device_train_batch_size,
        shuffle=True,
        prompt_template=data_config.prompt_template,
        max_prompt_length=data_config.max_prompt_length,
        max_response_length=data_config.max_response_length,
        system_prompt=data_config.system_prompt,
    )
    print(f"Train dataset size: {len(train_dataloader.dataset)} samples")
    
    # Create trainer
    if train_config.algorithm == "grpo":
        trainer = GRPOTrainer(
            model_config=model_config,
            data_config=data_config,
            train_config=train_config,
            tokenizer=tokenizer,
            train_dataloader=train_dataloader,
        )
    elif train_config.algorithm == "opd":
        trainer = OPDTrainer(
            model_config=model_config,
            data_config=data_config,
            train_config=train_config,
            tokenizer=tokenizer,
            train_dataloader=train_dataloader,
        )
    else:
        raise ValueError(f"Unknown algorithm: {train_config.algorithm}")
    
    # Resume from checkpoint
    if train_config.resume_from_checkpoint:
        print(f"Resuming from checkpoint: {train_config.resume_from_checkpoint}")
        trainer.load_checkpoint(train_config.resume_from_checkpoint)
    
    # Start training
    print("\nStarting training...")
    trainer.train()
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Model saved to: {train_config.output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
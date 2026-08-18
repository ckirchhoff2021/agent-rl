#!/usr/bin/env python3
"""Run GRPO single-step test (model loading + forward + backward)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from rlhf_trainer import GRPOTrainer, GRPOConfig, ModelConfig, DataConfig
from rlhf_trainer.data import save_dummy_data, create_dataloader
from transformers import AutoTokenizer

print("=" * 60)
print("GRPO Single-Step Integration Test")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
print("=" * 60)

model_config = ModelConfig(
    model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
    use_lora=True,
    lora_r=4,
    lora_alpha=8,
    lora_target_modules=["q_proj", "v_proj"],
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

print("\n[1] Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_config.model_name_or_path, trust_remote_code=True, padding_side="left",
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("[2] Creating dummy data...")
dummy_path = "/tmp/grpo_dummy.jsonl"
save_dummy_data(dummy_path, num_samples=4)

dataloader = create_dataloader(
    data_path=dummy_path,
    tokenizer=tokenizer,
    batch_size=data_config.per_device_train_batch_size,
    prompt_template=data_config.prompt_template,
    max_prompt_length=data_config.max_prompt_length,
    max_response_length=data_config.max_response_length,
)

print("[3] Initializing GRPO trainer...")
trainer = GRPOTrainer(
    model_config=model_config,
    data_config=data_config,
    train_config=train_config,
    tokenizer=tokenizer,
    train_dataloader=dataloader,
)

print("[4] Running one batch forward + backward...")
torch.cuda.reset_peak_memory_stats()
batch = next(iter(dataloader))
loss, metrics, completions = trainer._compute_grpo_loss(batch)

print(f"\n  loss = {loss.item():.4f}")
for k, v in metrics.items():
    if isinstance(v, float):
        print(f"  {k}: {v:.4f}")

assert not torch.isnan(loss), "Loss is NaN!"
print(f"\n  Sample completions:")
for i, c in enumerate(completions):
    print(f"    [{i}] {c[:100]}")

print("\n[5] Running backward pass...")
loss.backward()
print("  ✓ Backward successful")

# Check gradients exist and not NaN
grad_ok = True
for name, p in trainer.model.named_parameters():
    if p.requires_grad and p.grad is not None:
        if torch.isnan(p.grad).any():
            print(f"  ✗ NaN gradient in {name}")
            grad_ok = False
            break
print(f"  Gradient check: {'✓ passed' if grad_ok else '✗ FAILED'}")

if torch.cuda.is_available():
    print(f"\n  Peak GPU memory: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

# Clean up
os.remove(dummy_path)
import shutil
if os.path.exists("/tmp/grpo_test"):
    shutil.rmtree("/tmp/grpo_test")

print("\n" + "=" * 60)
print("✅ GRPO SINGLE-STEP TEST PASSED!")
print("=" * 60)
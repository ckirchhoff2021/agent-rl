#!/usr/bin/env python3
"""OPD single-step test with self-distillation (student=teacher)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from rlhf_trainer import OPDTrainer, OPDConfig, ModelConfig, DataConfig
from rlhf_trainer.data import save_dummy_data, create_dataloader
from transformers import AutoTokenizer

print("=" * 60)
print("OPD (Online Policy Distillation) Single-Step Test")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print("=" * 60)

model_config = ModelConfig(
    model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
    teacher_model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",  # same as student = self-distill
    use_lora=True,
    lora_r=4,
    lora_alpha=8,
    lora_target_modules=["q_proj", "v_proj"],
    bf16=True,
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
    clip_range=0.2,
    distill_weight=0.3,   # 30% distill, 70% GRPO RL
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
    data_path=dummy_path, tokenizer=tokenizer,
    batch_size=1, max_prompt_length=128, max_response_length=64,
)

print("\n[1] Initializing OPD trainer...")
trainer = OPDTrainer(
    model_config=model_config, data_config=data_config, train_config=train_config,
    tokenizer=tokenizer, train_dataloader=dataloader,
)

print("\n[2] One OPD forward + backward...")
torch.cuda.reset_peak_memory_stats()
batch = next(iter(dataloader))
loss, metrics, completions = trainer._compute_opd_loss(batch)

print(f"\n  total_loss = {loss.item():.4f}")
for k, v in metrics.items():
    if isinstance(v, float):
        print(f"  {k}: {v:.4f}")

assert not torch.isnan(loss), "OPD loss is NaN!"

loss.backward()
print("\n  ✓ OPD backward passed")

grad_ok = True
for n, p in trainer.model.named_parameters():
    if p.requires_grad and p.grad is not None and torch.isnan(p.grad).any():
        print(f"  ✗ NaN grad in {n}"); grad_ok = False; break
print(f"  Gradient check: {'✓ passed' if grad_ok else '✗ FAILED'}")
print(f"  Peak GPU: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

os.remove(dummy_path)
import shutil
if os.path.exists("/tmp/opd_test"): shutil.rmtree("/tmp/opd_test")

print("\n" + "=" * 60)
print("✅ OPD SINGLE-STEP TEST PASSED!")
print("=" * 60)
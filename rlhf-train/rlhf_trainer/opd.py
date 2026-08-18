"""
OPD (Online Policy Distillation) Trainer implementation.

OPD combines GRPO policy gradients with online knowledge distillation:
- Teacher model (larger/better) provides soft label guidance
- Student model (being trained) balances RL reward signal with distillation loss
- Supports both frozen offline teacher and periodically updated online teacher (EMA)

Loss = alpha * GRPO_loss + (1-alpha) * distillation_loss

References:
- "Knowledge Distillation with Reinforcement Learning"
- DeepSeek-R1 / Llama 4 OPD approaches
- DAPO / other distillation-augmented RL methods
"""

import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoModelForCausalLM,
    PreTrainedModel,
    get_scheduler,
)
from peft import PeftModel, prepare_model_for_kbit_training, LoraConfig, get_peft_model
from tqdm import tqdm
from typing import Optional, Dict, Any, List, Callable, Tuple

from .config import OPDConfig, ModelConfig, DataConfig
from .grpo import GRPOTrainer
from .utils import (
    set_seed,
    get_reward_fn,
    compute_kl_divergence,
    AverageMeter,
)


class OPDTrainer(GRPOTrainer):
    """
    Online Policy Distillation Trainer extends GRPOTrainer.
    
    Adds:
    - Teacher model (can be frozen offline or EMA-updated online)
    - Distillation loss (KL between student and teacher logits)
    - Blended loss: GRPO policy loss + lambda * distill loss
    """
    
    def __init__(
        self,
        model_config: ModelConfig,
        data_config: DataConfig,
        train_config: OPDConfig,
        model: Optional[PreTrainedModel] = None,
        ref_model: Optional[PreTrainedModel] = None,
        teacher_model: Optional[PreTrainedModel] = None,
        tokenizer=None,
        reward_fn: Optional[Callable] = None,
        train_dataloader: Optional[DataLoader] = None,
        eval_dataloader: Optional[DataLoader] = None,
    ):
        self.opd_config = train_config
        
        # Initialize GRPO base first (sets up student model, ref model, optimizer, etc.)
        super().__init__(
            model_config=model_config,
            data_config=data_config,
            train_config=train_config,
            model=model,
            ref_model=ref_model,
            tokenizer=tokenizer,
            reward_fn=reward_fn,
            train_dataloader=train_dataloader,
            eval_dataloader=eval_dataloader,
        )
        
        # Initialize teacher model
        if teacher_model is None:
            teacher_path = (
                model_config.teacher_model_name_or_path or model_config.model_name_or_path
            )
            print(f"[OPD] Loading teacher model from: {teacher_path}")
            self.teacher_model = self._load_teacher_model(teacher_path)
        else:
            self.teacher_model = teacher_model.to(self.device)
            self.teacher_model.eval()
            for p in self.teacher_model.parameters():
                p.requires_grad = False
        
        # EMA for online teacher update (if teacher_offpolicy=False)
        self.teacher_ema_decay = 0.99  # EMA coefficient for online teacher
        self.teacher_update_steps = 100  # Update teacher every N steps
        
        print(f"[OPD Trainer initialized]")
        print(f"  Distill weight: {train_config.distill_weight}")
        print(f"  Distill temperature: {train_config.distill_temperature}")
        print(f"  Use GRPO loss: {train_config.use_grpo_loss}")
        print(f"  Teacher off-policy (frozen): {train_config.teacher_offpolicy}")
    
    def _load_teacher_model(self, teacher_path: str) -> PreTrainedModel:
        """Load teacher model (always frozen)."""
        load_kwargs = {
            "trust_remote_code": self.model_config.trust_remote_code,
            "torch_dtype": torch.bfloat16 if self.model_config.bf16 else (
                torch.float16 if self.model_config.fp16 else torch.float32
            ),
        }
        
        if self.model_config.cache_dir:
            load_kwargs["cache_dir"] = self.model_config.cache_dir
        
        if self.model_config.use_flash_attention:
            load_kwargs["attn_implementation"] = "flash_attention_2"
        
        teacher = AutoModelForCausalLM.from_pretrained(teacher_path, **load_kwargs)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad = False
        
        return teacher.to(self.device)
    
    def _compute_distill_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        response_mask: torch.Tensor,
        temperature: float = 2.0,
    ) -> torch.Tensor:
        """
        Compute knowledge distillation loss (KL divergence between student and teacher).
        
        Args:
            student_logits: (B, S-1, V) student model logits (shifted)
            teacher_logits: (B, S-1, V) teacher model logits (shifted)
            response_mask: (B, S-1) boolean mask for response tokens
            temperature: softmax temperature for distillation
        
        Returns:
            distill_loss: scalar KL divergence loss
        """
        response_mask_float = response_mask.float()
        
        # Apply temperature scaling
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        
        # KL(teacher || student) = sum(teacher * (log(teacher) - log(student)))
        # = -teacher * log(student) + teacher * log(teacher)
        # The second term is constant w.r.t. student, so we minimize:
        kl = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction="none",
            log_target=False,
        ).sum(dim=-1)  # (B, S-1)
        
        # Temperature scaling factor (standard KD: T^2 to balance with hard label loss)
        kl = kl * (temperature ** 2)
        
        # Average over response tokens
        seq_lens = response_mask_float.sum(dim=1, keepdim=True).clamp(min=1)
        distill_loss = (kl * response_mask_float).sum(dim=1) / seq_lens.squeeze(-1)
        distill_loss = distill_loss.mean()
        
        return distill_loss
    
    def _update_teacher_ema(self):
        """Update teacher model parameters with EMA of student parameters."""
        if self.opd_config.teacher_offpolicy:
            return  # Frozen teacher, no update
        
        if self.global_step % self.teacher_update_steps != 0:
            return
        
        with torch.no_grad():
            for teacher_param, student_param in zip(
                self.teacher_model.parameters(), self.model.parameters()
            ):
                teacher_param.data.mul_(self.teacher_ema_decay).add_(
                    student_param.data, alpha=1 - self.teacher_ema_decay
                )
    
    def _compute_opd_loss(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute OPD loss = w1 * GRPO_loss + w2 * distill_loss.
        """
        num_generations = self.data_config.num_generations
        prompt_input_ids = batch["prompt_input_ids"].to(self.device)
        prompt_attention_mask = batch["prompt_attention_mask"].to(self.device)
        references = batch["references"]
        batch_size = prompt_input_ids.size(0)
        
        # Get prompt lengths
        prompt_lengths = prompt_attention_mask.sum(dim=1).long()
        
        # Step 1: Generate responses from student
        sequences, attn_mask = self._generate_responses(
            prompt_input_ids,
            prompt_attention_mask,
            num_generations=num_generations,
        )
        prompt_lengths_rep = prompt_lengths.repeat_interleave(num_generations, dim=0)
        
        # Step 2: Compute rewards (same as GRPO)
        rewards_scalar, completions = self._compute_rewards(
            sequences, prompt_lengths_rep, references, num_generations
        )
        
        # Step 3: Compute group-relative advantages (same as GRPO)
        rewards_grouped = rewards_scalar.view(batch_size, num_generations)
        if self.train_config.whiten_rewards:
            mean_r = rewards_grouped.mean(dim=1, keepdim=True)
            std_r = rewards_grouped.std(dim=1, keepdim=True)
            advantages = (rewards_grouped - mean_r) / (std_r + 1e-8)
        else:
            advantages = rewards_grouped - rewards_grouped.mean(dim=1, keepdim=True)
        advantages = advantages.flatten()
        
        # Step 4: Compute old log probs (for policy ratio)
        with torch.no_grad():
            old_logprobs, response_mask = self._compute_logprobs(
                self.model, sequences, attn_mask, prompt_lengths_rep
            )
            ref_logprobs, _ = self._compute_logprobs(
                self.ref_model, sequences, attn_mask, prompt_lengths_rep
            )
        
        # Step 5: Forward pass student (get both logprobs and full logits for distill)
        outputs_student = self.model(
            input_ids=sequences,
            attention_mask=attn_mask,
        )
        student_logits = outputs_student.logits[:, :-1, :]  # (B*G, S-1, V)
        
        new_log_probs_all = F.log_softmax(student_logits, dim=-1)
        new_logprobs = torch.gather(
            new_log_probs_all,
            dim=2,
            index=sequences[:, 1:].unsqueeze(-1),
        ).squeeze(-1)
        new_logprobs = new_logprobs * response_mask.float()
        
        # Step 6: GRPO policy loss (if enabled)
        grpo_loss = torch.tensor(0.0, device=self.device)
        kl_loss = torch.tensor(0.0, device=self.device)
        policy_loss = torch.tensor(0.0, device=self.device)
        
        if self.opd_config.use_grpo_loss:
            response_mask_float = response_mask.float()
            seq_lens = response_mask_float.sum(dim=1, keepdim=True).clamp(min=1)
            
            # Importance sampling ratio
            ratio = torch.exp(new_logprobs - old_logprobs)
            per_token_advantages = advantages.unsqueeze(1)
            
            # Clipped surrogate
            surr1 = ratio * per_token_advantages
            surr2 = torch.clamp(
                ratio,
                1 - self.train_config.clip_range,
                1 + self.train_config.clip_range,
            ) * per_token_advantages
            
            policy_loss = -torch.min(surr1, surr2)
            policy_loss = (policy_loss * response_mask_float).sum(dim=1) / seq_lens.squeeze(-1)
            policy_loss = policy_loss.mean()
            
            # KL penalty against ref model
            kl = compute_kl_divergence(
                new_logprobs, ref_logprobs, self.train_config.kl_estimator
            )
            kl_loss = (kl * response_mask_float).sum(dim=1) / seq_lens.squeeze(-1)
            kl_loss = kl_loss.mean()
            
            grpo_loss = policy_loss + self.train_config.beta_kl * kl_loss
        
        # Step 7: Distillation loss against teacher
        with torch.no_grad():
            outputs_teacher = self.teacher_model(
                input_ids=sequences,
                attention_mask=attn_mask,
            )
            teacher_logits = outputs_teacher.logits[:, :-1, :]
        
        distill_loss = self._compute_distill_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            response_mask=response_mask,
            temperature=self.opd_config.distill_temperature,
        )
        
        # Step 8: Combined loss
        w_distill = self.opd_config.distill_weight
        w_grpo = 1.0 - w_distill if self.opd_config.use_grpo_loss else 0.0
        
        total_loss = w_grpo * grpo_loss + w_distill * distill_loss
        
        # Metrics
        metrics = {
            "loss/total": total_loss.item(),
            "loss/grpo": grpo_loss.item(),
            "loss/policy": policy_loss.item(),
            "loss/kl": kl_loss.item(),
            "loss/distill": distill_loss.item(),
            "loss/w_grpo": w_grpo,
            "loss/w_distill": w_distill,
            "reward/mean": rewards_scalar.mean().item(),
            "reward/std": rewards_scalar.std().item(),
            "reward/max": rewards_scalar.max().item(),
            "reward/min": rewards_scalar.min().item(),
            "response/avg_length": response_mask.float().sum(dim=1).mean().item(),
        }
        
        return total_loss, metrics, completions
    
    def train(self):
        """Main OPD training loop (extends GRPO training with EMA teacher updates)."""
        if self.train_dataloader is None:
            raise ValueError("train_dataloader not provided!")
        
        num_update_steps_per_epoch = (
            len(self.train_dataloader) // self.train_config.gradient_accumulation_steps
        )
        total_steps = self.train_config.num_epochs * num_update_steps_per_epoch
        
        self.lr_scheduler = get_scheduler(
            name=self.train_config.lr_scheduler_type,
            optimizer=self.optimizer,
            num_warmup_steps=int(total_steps * self.train_config.warmup_ratio),
            num_training_steps=total_steps,
        )
        
        print(f"\n[Starting OPD Training]")
        print(f"  Total epochs: {self.train_config.num_epochs}")
        print(f"  Steps per epoch: {num_update_steps_per_epoch}")
        print(f"  Total steps: {total_steps}")
        print(f"  Loss: w_grpo={1-self.opd_config.distill_weight:.2f} * GRPO + w_distill={self.opd_config.distill_weight:.2f} * Distill")
        
        for epoch in range(self.train_config.num_epochs):
            self.model.train()
            epoch_meters = {k: AverageMeter() for k in [
                "loss/total", "loss/grpo", "loss/distill", "loss/policy", "loss/kl",
                "reward/mean", "reward/std", "response/avg_length",
            ]}
            
            pbar = tqdm(self.train_dataloader, desc=f"OPD Epoch {epoch+1}/{self.train_config.num_epochs}")
            
            for step, batch in enumerate(pbar):
                loss, metrics, _ = self._compute_opd_loss(batch)
                
                loss = loss / self.train_config.gradient_accumulation_steps
                loss.backward()
                
                for k, v in metrics.items():
                    if k in epoch_meters:
                        epoch_meters[k].update(v)
                
                if (step + 1) % self.train_config.gradient_accumulation_steps == 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.train_config.max_grad_norm,
                    )
                    
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1
                    
                    # Update teacher via EMA (online mode only)
                    self._update_teacher_ema()
                    
                    if self.global_step % self.train_config.logging_steps == 0:
                        for k, meter in epoch_meters.items():
                            self.writer.add_scalar(k, meter.avg, self.global_step)
                        self.writer.add_scalar("lr", self.lr_scheduler.get_last_lr()[0], self.global_step)
                        self.writer.add_scalar("grad_norm", grad_norm.item(), self.global_step)
                    
                    if self.global_step % self.train_config.save_steps == 0:
                        self.save_checkpoint(f"opd-checkpoint-{self.global_step}")
                    
                    pbar.set_postfix({
                        "loss": f"{epoch_meters['loss/total'].avg:.4f}",
                        "grpo": f"{epoch_meters['loss/grpo'].avg:.4f}",
                        "distill": f"{epoch_meters['loss/distill'].avg:.4f}",
                        "reward": f"{epoch_meters['reward/mean'].avg:.3f}",
                    })
            
            avg_reward = epoch_meters["reward/mean"].avg
            print(f"Epoch {epoch+1} done | Reward: {avg_reward:.4f} | Loss: {epoch_meters['loss/total'].avg:.4f} | Distill: {epoch_meters['loss/distill'].avg:.4f}")
            
            if avg_reward > self.best_reward:
                self.best_reward = avg_reward
                self.save_checkpoint("opd-best")
                print(f"  -> New best model saved!")
            
            if self.eval_dataloader is not None:
                eval_metrics = self.evaluate()
                for k, v in eval_metrics.items():
                    self.writer.add_scalar(f"eval/{k}", v, self.global_step)
        
        self.save_checkpoint("opd-final")
        print(f"\n[OPD Training complete!] Best reward: {self.best_reward:.4f}")
    
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluation loop for OPD."""
        self.model.eval()
        eval_meters = {k: AverageMeter() for k in ["reward/mean", "reward/max", "loss/distill", "response/avg_length"]}
        
        for batch in tqdm(self.eval_dataloader, desc="Evaluating OPD"):
            _, metrics, _ = self._compute_opd_loss(batch)
            for k in eval_meters:
                if k in metrics:
                    eval_meters[k].update(metrics[k])
        
        results = {k: v.avg for k, v in eval_meters.items()}
        print(f"[OPD Eval] Avg reward: {results['reward/mean']:.4f} | Distill loss: {results['loss/distill']:.4f}")
        self.model.train()
        return results
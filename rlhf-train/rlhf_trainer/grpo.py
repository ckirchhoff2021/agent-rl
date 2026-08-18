"""
GRPO (Group Relative Policy Optimization) Trainer implementation.

Based on: DeepSeekMath (https://arxiv.org/abs/2402.03300)

Key differences from PPO:
- No critic/value network needed
- Uses group relative advantage instead of learned value function
- Per-prompt normalization of rewards
- Simpler: one forward pass for rollout, one for policy update
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    get_scheduler,
)
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
from tqdm import tqdm
from typing import Optional, Dict, Any, List, Callable, Tuple
import copy

from .config import GRPOConfig, ModelConfig, DataConfig
from .utils import (
    set_seed,
    get_reward_fn,
    compute_kl_divergence,
    whiten,
    AverageMeter,
    get_token_logprobs,
)
from .data import create_dataloader


class GRPOTrainer:
    """
    Group Relative Policy Optimization Trainer.
    
    Algorithm steps per batch:
    1. Sample G responses per prompt from current policy
    2. Score all responses with reward function
    3. Compute advantages relative to the group baseline (mean)
    4. Compute policy gradient loss with clipped surrogate objective
    5. Add KL penalty against reference model
    6. Update policy (no critic/value network needed!)
    """
    
    def __init__(
        self,
        model_config: ModelConfig,
        data_config: DataConfig,
        train_config: GRPOConfig,
        model: Optional[PreTrainedModel] = None,
        ref_model: Optional[PreTrainedModel] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        reward_fn: Optional[Callable] = None,
        train_dataloader: Optional[DataLoader] = None,
        eval_dataloader: Optional[DataLoader] = None,
    ):
        self.model_config = model_config
        self.data_config = data_config
        self.train_config = train_config
        
        set_seed(train_config.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize tokenizer
        if tokenizer is None:
            tokenizer_name = model_config.tokenizer_name or model_config.model_name_or_path
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_name,
                trust_remote_code=model_config.trust_remote_code,
                padding_side="left",
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            self.tokenizer = tokenizer
        
        # Initialize policy model
        if model is None:
            self.model = self._load_model(model_config.model_name_or_path, is_trainable=True)
        else:
            self.model = model.to(self.device)
        
        # Initialize reference model (frozen, for KL penalty)
        if ref_model is None:
            self.ref_model = self._load_model(model_config.model_name_or_path, is_trainable=False)
        else:
            self.ref_model = ref_model.to(self.device)
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad = False
        
        # Reward function
        self.reward_fn = reward_fn or get_reward_fn(train_config.reward_fn)
        
        # Data loaders
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        
        # LR Scheduler
        self.lr_scheduler = None
        
        # Logging
        os.makedirs(train_config.log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=train_config.log_dir)
        
        # Training state
        self.global_step = 0
        self.best_reward = float('-inf')
        
        print(f"[GRPO Trainer initialized]")
        print(f"  Device: {self.device}")
        print(f"  Model: {model_config.model_name_or_path}")
        print(f"  Group size (G): {data_config.num_generations}")
        print(f"  KL beta: {train_config.beta_kl}")
        print(f"  Clip range: {train_config.clip_range}")
        print(f"  LoRA: {model_config.use_lora}")
    
    def _load_model(self, model_path: str, is_trainable: bool = True) -> PreTrainedModel:
        """Load model with optional quantization and LoRA."""
        load_kwargs = {
            "trust_remote_code": self.model_config.trust_remote_code,
            "torch_dtype": torch.bfloat16 if self.model_config.bf16 else (
                torch.float16 if self.model_config.fp16 else torch.float32
            ),
        }
        
        if self.model_config.cache_dir:
            load_kwargs["cache_dir"] = self.model_config.cache_dir
        
        if self.model_config.load_in_4bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif self.model_config.load_in_8bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
            )
        
        if self.model_config.use_flash_attention:
            load_kwargs["attn_implementation"] = "flash_attention_2"
        
        model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        
        if self.model_config.load_in_4bit or self.model_config.load_in_8bit:
            model = prepare_model_for_kbit_training(model)
        
        if self.model_config.use_lora and is_trainable:
            lora_config = LoraConfig(
                r=self.model_config.lora_r,
                lora_alpha=self.model_config.lora_alpha,
                lora_dropout=self.model_config.lora_dropout,
                target_modules=self.model_config.lora_target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
        
        if not is_trainable:
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
        
        return model.to(self.device)
    
    def _create_optimizer(self):
        """Create AdamW optimizer for trainable parameters."""
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = AdamW(
            trainable_params,
            lr=self.train_config.learning_rate,
            weight_decay=self.train_config.weight_decay,
        )
        return optimizer
    
    def _generate_responses(
        self,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        num_generations: int = 4,
        temperature: float = 0.9,
        top_p: float = 0.9,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate G responses per prompt.
        
        Returns:
            sequences: (batch * G, total_seq_len) full prompt + response tokens
            attention_mask: corresponding attention mask
        """
        batch_size = prompt_input_ids.size(0)
        prompt_len = prompt_input_ids.size(1)
        
        # Repeat prompts for multiple generations per prompt
        prompt_input_ids_rep = prompt_input_ids.repeat_interleave(num_generations, dim=0)
        prompt_attention_mask_rep = prompt_attention_mask.repeat_interleave(num_generations, dim=0)
        
        generate_kwargs = {
            "max_new_tokens": self.data_config.max_response_length,
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        
        with torch.no_grad():
            sequences = self.model.generate(
                input_ids=prompt_input_ids_rep,
                attention_mask=prompt_attention_mask_rep,
                **generate_kwargs,
            )
        
        # Create attention mask for full sequence (1 for real tokens, 0 for padding)
        attention_mask = (sequences != self.tokenizer.pad_token_id).long()
        
        return sequences, attention_mask
    
    def _compute_logprobs(
        self,
        model: PreTrainedModel,
        sequences: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute per-token log probabilities for response tokens only.
        
        Returns:
            response_logprobs: (batch*G, max_response_len) log probs for response positions
        """
        outputs = model(
            input_ids=sequences,
            attention_mask=attention_mask,
        )
        logits = outputs.logits  # (B, S, V)
        
        # Compute log probs for all positions
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        
        # Gather log probs at response positions (next token prediction)
        response_mask = torch.zeros_like(sequences[:, 1:], dtype=torch.bool)
        batch_size = sequences.size(0)
        
        for i in range(batch_size):
            prompt_len = prompt_lengths[i].item()
            # Response starts after prompt, ends at actual sequence end
            response_mask[i, prompt_len-1:] = True
        
        # Mask out padding
        response_mask = response_mask & (attention_mask[:, 1:] == 1)
        
        # Get per-token log prob for the taken token
        token_logprobs = torch.gather(
            log_probs,
            dim=2,
            index=sequences[:, 1:].unsqueeze(-1),
        ).squeeze(-1)  # (B, S-1)
        
        # Apply mask: set non-response positions to 0
        token_logprobs = token_logprobs * response_mask.float()
        
        return token_logprobs, response_mask
    
    def _compute_rewards(
        self,
        sequences: torch.Tensor,
        prompt_lengths: torch.Tensor,
        references: List[str],
        num_generations: int,
    ) -> torch.Tensor:
        """
        Compute rewards for each generated response.
        Returns per-sequence scalar rewards (batch*G,).
        """
        batch_size = sequences.size(0) // num_generations
        completions = []
        
        # Decode responses
        for i in range(sequences.size(0)):
            prompt_len = prompt_lengths[i].item()
            response_tokens = sequences[i, prompt_len:]
            # Remove padding
            response_tokens = response_tokens[response_tokens != self.tokenizer.pad_token_id]
            completion = self.tokenizer.decode(response_tokens, skip_special_tokens=True)
            completions.append(completion)
        
        # Repeat references for each generation
        repeated_refs = []
        for i in range(batch_size):
            repeated_refs.extend([references[i]] * num_generations)
        
        # Compute rewards (per-sequence scalar)
        rewards_scalar = self.reward_fn(
            completions=completions,
            references=repeated_refs,
        )
        rewards_scalar = torch.tensor(rewards_scalar, dtype=torch.float32, device=self.device)
        
        return rewards_scalar, completions
    
    def _compute_grpo_loss(
        self,
        batch: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Core GRPO loss computation for one batch.
        """
        num_generations = self.data_config.num_generations
        prompt_input_ids = batch["prompt_input_ids"].to(self.device)
        prompt_attention_mask = batch["prompt_attention_mask"].to(self.device)
        references = batch["references"]
        batch_size = prompt_input_ids.size(0)
        
        # Get prompt lengths (actual length before padding)
        prompt_lengths = prompt_attention_mask.sum(dim=1).long()
        
        # Step 1: Generate G responses per prompt
        sequences, attn_mask = self._generate_responses(
            prompt_input_ids,
            prompt_attention_mask,
            num_generations=num_generations,
        )
        
        # Repeat prompt lengths for all generations
        prompt_lengths_rep = prompt_lengths.repeat_interleave(num_generations, dim=0)
        
        # Step 2: Compute rewards
        rewards_scalar, completions = self._compute_rewards(
            sequences, prompt_lengths_rep, references, num_generations
        )
        
        # Step 3: Compute group relative advantages
        # Reshape to (batch_size, G) for per-group normalization
        rewards_grouped = rewards_scalar.view(batch_size, num_generations)
        if self.train_config.whiten_rewards:
            # Normalize within each group (per prompt)
            mean_r = rewards_grouped.mean(dim=1, keepdim=True)
            std_r = rewards_grouped.std(dim=1, keepdim=True)
            advantages = (rewards_grouped - mean_r) / (std_r + 1e-8)
        else:
            advantages = rewards_grouped - rewards_grouped.mean(dim=1, keepdim=True)
        
        advantages = advantages.flatten()  # (batch*G,)
        
        # Step 4: Compute log probs under current policy (old)
        with torch.no_grad():
            old_logprobs, response_mask = self._compute_logprobs(
                self.model, sequences, attn_mask, prompt_lengths_rep
            )
            # Log probs under reference model (for KL)
            ref_logprobs, _ = self._compute_logprobs(
                self.ref_model, sequences, attn_mask, prompt_lengths_rep
            )
        
        # Step 5: Forward pass for current policy (new)
        new_logprobs, _ = self._compute_logprobs(
            self.model, sequences, attn_mask, prompt_lengths_rep
        )
        
        # Step 6: Compute policy loss (clipped surrogate)
        # Importance sampling ratio
        response_mask_float = response_mask.float()
        # response_len per sequence
        seq_lens = response_mask_float.sum(dim=1, keepdim=True).clamp(min=1)
        
        # Per-token ratio
        ratio = torch.exp(new_logprobs - old_logprobs)
        
        # Expand advantages to per-token (same advantage for all tokens in response)
        per_token_advantages = advantages.unsqueeze(1)  # (B*G, 1)
        
        # Clipped surrogate loss
        surr1 = ratio * per_token_advantages
        surr2 = torch.clamp(
            ratio,
            1 - self.train_config.clip_range,
            1 + self.train_config.clip_range,
        ) * per_token_advantages
        
        policy_loss = -torch.min(surr1, surr2)
        # Average over response tokens
        policy_loss = (policy_loss * response_mask_float).sum(dim=1) / seq_lens.squeeze(-1)
        policy_loss = policy_loss.mean()
        
        # Step 7: KL penalty
        kl = compute_kl_divergence(
            new_logprobs,
            ref_logprobs,
            estimator=self.train_config.kl_estimator,
        )
        kl_loss = (kl * response_mask_float).sum(dim=1) / seq_lens.squeeze(-1)
        kl_loss = kl_loss.mean()
        
        # Total loss
        total_loss = policy_loss + self.train_config.beta_kl * kl_loss
        
        # Metrics
        metrics = {
            "loss/total": total_loss.item(),
            "loss/policy": policy_loss.item(),
            "loss/kl": kl_loss.item(),
            "reward/mean": rewards_scalar.mean().item(),
            "reward/std": rewards_scalar.std().item(),
            "reward/max": rewards_scalar.max().item(),
            "reward/min": rewards_scalar.min().item(),
            "advantages/mean": advantages.mean().item(),
            "advantages/std": advantages.std().item(),
            "ratio/mean": ratio.mean().item(),
            "response/avg_length": response_mask_float.sum(dim=1).mean().item(),
        }
        
        return total_loss, metrics, completions
    
    def train(self):
        """Main training loop."""
        if self.train_dataloader is None:
            raise ValueError("train_dataloader not provided!")
        
        # Calculate total steps
        num_update_steps_per_epoch = (
            len(self.train_dataloader) // self.train_config.gradient_accumulation_steps
        )
        total_steps = self.train_config.num_epochs * num_update_steps_per_epoch
        
        # Create LR scheduler
        self.lr_scheduler = get_scheduler(
            name=self.train_config.lr_scheduler_type,
            optimizer=self.optimizer,
            num_warmup_steps=int(total_steps * self.train_config.warmup_ratio),
            num_training_steps=total_steps,
        )
        
        print(f"\n[Starting GRPO Training]")
        print(f"  Total epochs: {self.train_config.num_epochs}")
        print(f"  Steps per epoch: {num_update_steps_per_epoch}")
        print(f"  Total steps: {total_steps}")
        
        for epoch in range(self.train_config.num_epochs):
            self.model.train()
            epoch_meters = {k: AverageMeter() for k in [
                "loss/total", "loss/policy", "loss/kl",
                "reward/mean", "reward/std", "ratio/mean",
                "response/avg_length",
            ]}
            
            pbar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}/{self.train_config.num_epochs}")
            
            for step, batch in enumerate(pbar):
                # Compute loss
                loss, metrics, _ = self._compute_grpo_loss(batch)
                
                # Gradient accumulation
                loss = loss / self.train_config.gradient_accumulation_steps
                loss.backward()
                
                # Update meters
                for k, v in metrics.items():
                    if k in epoch_meters:
                        epoch_meters[k].update(v)
                
                # Step optimizer
                if (step + 1) % self.train_config.gradient_accumulation_steps == 0:
                    # Gradient clipping
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.train_config.max_grad_norm,
                    )
                    
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1
                    
                    # Logging
                    if self.global_step % self.train_config.logging_steps == 0:
                        for k, meter in epoch_meters.items():
                            self.writer.add_scalar(k, meter.avg, self.global_step)
                        self.writer.add_scalar("lr", self.lr_scheduler.get_last_lr()[0], self.global_step)
                        self.writer.add_scalar("grad_norm", grad_norm.item(), self.global_step)
                    
                    # Save checkpoint
                    if self.global_step % self.train_config.save_steps == 0:
                        self.save_checkpoint(f"checkpoint-{self.global_step}")
                    
                    # Update progress bar
                    pbar.set_postfix({
                        "loss": f"{epoch_meters['loss/total'].avg:.4f}",
                        "reward": f"{epoch_meters['reward/mean'].avg:.3f}",
                        "kl": f"{epoch_meters['loss/kl'].avg:.4f}",
                        "lr": f"{self.lr_scheduler.get_last_lr()[0]:.2e}",
                    })
            
            # End of epoch
            avg_reward = epoch_meters["reward/mean"].avg
            print(f"Epoch {epoch+1} done | Avg reward: {avg_reward:.4f} | Avg loss: {epoch_meters['loss/total'].avg:.4f}")
            
            # Save best model
            if avg_reward > self.best_reward:
                self.best_reward = avg_reward
                self.save_checkpoint("best_model")
                print(f"  -> New best model saved with reward: {avg_reward:.4f}")
            
            # Eval
            if self.eval_dataloader is not None:
                eval_metrics = self.evaluate()
                for k, v in eval_metrics.items():
                    self.writer.add_scalar(f"eval/{k}", v, self.global_step)
        
        # Save final model
        self.save_checkpoint("final_model")
        print(f"\n[Training complete! Final model saved to {self.train_config.output_dir}]")
        print(f"  Best reward achieved: {self.best_reward:.4f}")
    
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluation loop."""
        self.model.eval()
        eval_meters = {k: AverageMeter() for k in ["reward/mean", "reward/max", "response/avg_length"]}
        
        for batch in tqdm(self.eval_dataloader, desc="Evaluating"):
            _, metrics, _ = self._compute_grpo_loss(batch)
            for k in eval_meters:
                if k in metrics:
                    eval_meters[k].update(metrics[k])
        
        results = {k: v.avg for k, v in eval_meters.items()}
        print(f"[Eval] Avg reward: {results['reward/mean']:.4f}")
        self.model.train()
        return results
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint."""
        save_dir = os.path.join(self.train_config.output_dir, name)
        os.makedirs(save_dir, exist_ok=True)
        
        if self.model_config.use_lora:
            self.model.save_pretrained(save_dir)
        else:
            self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        
        # Save training state
        state = {
            "global_step": self.global_step,
            "best_reward": self.best_reward,
            "optimizer_state": self.optimizer.state_dict(),
        }
        torch.save(state, os.path.join(save_dir, "trainer_state.pt"))
    
    def load_checkpoint(self, path: str):
        """Load from checkpoint."""
        if self.model_config.use_lora:
            self.model = PeftModel.from_pretrained(self.model, path)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
            self.model.to(self.device)
        
        state_path = os.path.join(path, "trainer_state.pt")
        if os.path.exists(state_path):
            state = torch.load(state_path, map_location=self.device)
            self.global_step = state["global_step"]
            self.best_reward = state["best_reward"]
            self.optimizer.load_state_dict(state["optimizer_state"])
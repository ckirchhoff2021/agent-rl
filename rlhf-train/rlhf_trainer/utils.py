"""
Utility functions: reward functions, logging, seed, helpers.
"""

import re
import torch
import numpy as np
import random
from typing import List, Callable, Dict, Any


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_reward_fn(reward_type: str) -> Callable:
    """Get built-in reward function by name."""
    reward_fns = {
        "accuracy": accuracy_reward,
        "format": format_reward,
        "length": length_reward,
        "cosine": cosine_similarity_reward,
        "math": math_reward,
    }
    if reward_type not in reward_fns:
        raise ValueError(f"Unknown reward type: {reward_type}. Available: {list(reward_fns.keys())}")
    return reward_fns[reward_type]


def accuracy_reward(completions: List[str], references: List[str], **kwargs) -> List[float]:
    """Simple exact match accuracy reward."""
    rewards = []
    for comp, ref in zip(completions, references):
        comp_clean = comp.strip().lower()
        ref_clean = ref.strip().lower()
        # Exact match gets 1.0, partial contains gets 0.3, else 0.0
        if comp_clean == ref_clean:
            rewards.append(1.0)
        elif ref_clean in comp_clean:
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


def format_reward(completions: List[str], pattern: str = r"<answer>.*</answer>", **kwargs) -> List[float]:
    """Reward for following the specified output format."""
    rewards = []
    for comp in completions:
        if re.search(pattern, comp, re.DOTALL):
            rewards.append(1.0)
        else:
            # Partial: contains opening tag
            if "<answer>" in comp:
                rewards.append(0.3)
            else:
                rewards.append(0.0)
    return rewards


def length_reward(completions: List[str], target_length: int = 512, **kwargs) -> List[float]:
    """Reward that penalizes too short or too long responses."""
    rewards = []
    for comp in completions:
        length = len(comp)
        if length == 0:
            rewards.append(-1.0)
            continue
        # Gaussian-like reward centered on target_length
        reward = np.exp(-((length - target_length) ** 2) / (2 * (target_length * 0.5) ** 2))
        rewards.append(float(reward))
    return rewards


def math_reward(completions: List[str], problems: List[str], **kwargs) -> List[float]:
    """Simple math reasoning reward: extract final answer and check."""
    rewards = []
    for comp, prob in zip(completions, problems):
        # Extract answer from boxed format (common in math datasets)
        boxed_match = re.search(r"\\boxed\{([^}]+)\}", comp)
        if boxed_match:
            extracted = boxed_match.group(1).strip()
            # Try numerical comparison
            try:
                ans_num = float(extracted)
                # Reference would be in kwargs['references']
                if 'references' in kwargs:
                    ref_num = float(kwargs['references'][len(rewards)])
                    if abs(ans_num - ref_num) < 1e-6:
                        rewards.append(1.0)
                    else:
                        rewards.append(0.1)
                else:
                    rewards.append(0.5)
            except ValueError:
                rewards.append(0.2)
        else:
            rewards.append(0.0)
    return rewards


def cosine_similarity_reward(completions: List[str], references: List[str], **kwargs) -> List[float]:
    """Cosine similarity reward (needs embeddings - placeholder)."""
    # Placeholder - in real usage use sentence-transformers
    rewards = []
    for comp, ref in zip(completions, references):
        # Simple word overlap as proxy
        comp_words = set(comp.lower().split())
        ref_words = set(ref.lower().split())
        if len(comp_words) == 0 or len(ref_words) == 0:
            rewards.append(0.0)
        else:
            jaccard = len(comp_words & ref_words) / len(comp_words | ref_words)
            rewards.append(float(jaccard))
    return rewards


def compute_kl_divergence(
    logprobs_policy: torch.Tensor,
    logprobs_ref: torch.Tensor,
    estimator: str = "k1",
) -> torch.Tensor:
    """
    Compute KL divergence between policy and reference model.
    
    Estimators:
    - k1: KL = exp(logr) - logr - 1  (low bias, low variance)
    - k2: KL = (logr) ** 2 / 2  (approximation near zero)
    - k3: KL = exp(logr) logr - logr  (unbiased estimator)
    
    Args:
        logprobs_policy: (batch_size, seq_len) log probs under current policy
        logprobs_ref: (batch_size, seq_len) log probs under reference model
        estimator: which KL estimator to use
    """
    log_ratio = logprobs_policy - logprobs_ref
    
    if estimator == "k1":
        kl = torch.exp(log_ratio) - log_ratio - 1
    elif estimator == "k2":
        kl = (log_ratio ** 2) / 2
    elif estimator == "k3":
        kl = torch.exp(log_ratio) * log_ratio - log_ratio
    else:
        raise ValueError(f"Unknown KL estimator: {estimator}")
    
    return kl


def whiten(values: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize values to zero mean, unit variance (per group)."""
    mean = values.mean()
    std = values.std()
    return (values - mean) / (std + eps)


def get_token_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor = None,
) -> torch.Tensor:
    """
    Compute per-token log probabilities.
    
    Args:
        logits: (batch_size, seq_len, vocab_size) model logits
        labels: (batch_size, seq_len) target token ids
        loss_mask: (batch_size, seq_len) mask where 1 = compute loss, 0 = ignore
    
    Returns:
        logprobs: (batch_size, seq_len) per-token log probabilities
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    # Gather log probs for the actual taken actions (labels)
    # labels are shifted: labels[i] is the next token to predict
    per_token_logprobs = torch.gather(
        log_probs[:, :-1, :],
        dim=2,
        index=labels[:, 1:].unsqueeze(-1),
    ).squeeze(-1)
    
    if loss_mask is not None:
        # Align mask with shifted logprobs
        per_token_logprobs = per_token_logprobs * loss_mask[:, 1:]
    
    return per_token_logprobs


class AverageMeter:
    """Running average meter for logging."""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0


def top_p_sample(logits: torch.Tensor, top_p: float = 0.9, temperature: float = 1.0) -> torch.Tensor:
    """Top-p (nucleus) sampling."""
    if temperature != 1.0:
        logits = logits / temperature
    
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    
    # Remove tokens with cumulative prob above top_p
    sorted_mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= top_p
    sorted_logits[sorted_mask] = float('-inf')
    
    # Sample
    probs = torch.softmax(sorted_logits, dim=-1)
    sampled_sorted = torch.multinomial(probs, num_samples=1)
    sampled = torch.gather(sorted_indices, dim=-1, index=sampled_sorted)
    return sampled


class EarlyStopping:
    """Early stopping callback."""
    def __init__(self, patience: int = 3, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.should_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop
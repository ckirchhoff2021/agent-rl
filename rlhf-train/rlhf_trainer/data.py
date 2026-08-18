"""
Data loading and preprocessing for GRPO/OPD training.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Any, Optional
from datasets import load_dataset
from transformers import PreTrainedTokenizer
import json


class RLHFDataset(Dataset):
    """Dataset for RLHF training (prompt-response pairs)."""
    
    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        prompt_template: str = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        max_prompt_length: int = 512,
        max_response_length: int = 1024,
        system_prompt: Optional[str] = None,
    ):
        self.tokenizer = tokenizer
        self.prompt_template = prompt_template
        self.max_prompt_length = max_prompt_length
        self.max_response_length = max_response_length
        self.system_prompt = system_prompt
        
        # Load data
        if data_path.endswith(".jsonl"):
            with open(data_path, "r", encoding="utf-8") as f:
                self.data = [json.loads(line) for line in f]
        elif data_path.endswith(".json"):
            with open(data_path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
        else:
            # HuggingFace dataset
            dataset = load_dataset(data_path, split="train")
            self.data = dataset.to_list()
    
    def __len__(self):
        return len(self.data)
    
    def _format_prompt(self, item: Dict[str, Any]) -> str:
        """Format prompt using template."""
        prompt = item.get("prompt", item.get("question", item.get("input", "")))
        if self.system_prompt:
            full_prompt = f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n{self.prompt_template.format(prompt=prompt)}"
        else:
            full_prompt = self.prompt_template.format(prompt=prompt)
        return full_prompt
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.data[idx]
        prompt = self._format_prompt(item)
        reference = item.get("response", item.get("answer", item.get("label", "")))
        
        # Tokenize prompt
        prompt_enc = self.tokenizer(
            prompt,
            max_length=self.max_prompt_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        
        return {
            "prompt": prompt,
            "prompt_input_ids": prompt_enc["input_ids"],
            "prompt_attention_mask": prompt_enc["attention_mask"],
            "reference": reference,
            "raw": item,
        }


class PromptCollator:
    """Collate function for batching prompts (dynamic padding)."""
    
    def __init__(self, tokenizer: PreTrainedTokenizer):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = {}
        
        # Pad prompt input_ids
        max_prompt_len = max(len(f["prompt_input_ids"]) for f in features)
        prompt_input_ids = []
        prompt_attention_mask = []
        
        for f in features:
            pad_len = max_prompt_len - len(f["prompt_input_ids"])
            prompt_input_ids.append(
                f["prompt_input_ids"] + [self.pad_token_id] * pad_len
            )
            prompt_attention_mask.append(
                f["prompt_attention_mask"] + [0] * pad_len
            )
        
        batch["prompt_input_ids"] = torch.tensor(prompt_input_ids, dtype=torch.long)
        batch["prompt_attention_mask"] = torch.tensor(prompt_attention_mask, dtype=torch.long)
        batch["prompts"] = [f["prompt"] for f in features]
        batch["references"] = [f["reference"] for f in features]
        batch["raw"] = [f["raw"] for f in features]
        
        return batch


def create_dataloader(
    data_path: str,
    tokenizer: PreTrainedTokenizer,
    batch_size: int = 2,
    shuffle: bool = True,
    prompt_template: str = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
    max_prompt_length: int = 512,
    max_response_length: int = 1024,
    system_prompt: Optional[str] = None,
    num_workers: int = 0,
) -> DataLoader:
    """Create DataLoader for RLHF training."""
    dataset = RLHFDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        prompt_template=prompt_template,
        max_prompt_length=max_prompt_length,
        max_response_length=max_response_length,
        system_prompt=system_prompt,
    )
    
    collator = PromptCollator(tokenizer=tokenizer)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return dataloader


def generate_dummy_data(num_samples: int = 100) -> List[Dict[str, str]]:
    """Generate dummy data for testing."""
    dummy_samples = []
    
    math_problems = [
        {"prompt": "What is 2 + 2?", "answer": "4"},
        {"prompt": "What is the capital of France?", "answer": "Paris"},
        {"prompt": "Solve: 5 * 3 + 2", "answer": "17"},
        {"prompt": "What color is the sky on a clear day?", "answer": "Blue"},
        {"prompt": "How many days are in a week?", "answer": "7"},
        {"prompt": "What is the square root of 16?", "answer": "4"},
        {"prompt": "Calculate: 100 / 4", "answer": "25"},
        {"prompt": "What is 7 + 8?", "answer": "15"},
        {"prompt": "How many planets are in our solar system (official count)?", "answer": "8"},
        {"prompt": "What is the boiling point of water in Celsius?", "answer": "100"},
    ]
    
    for i in range(num_samples):
        problem = math_problems[i % len(math_problems)]
        dummy_samples.append({
            "prompt": problem["prompt"],
            "response": problem["answer"],
        })
    
    return dummy_samples


def save_dummy_data(output_path: str, num_samples: int = 100):
    """Save dummy test data to jsonl file."""
    samples = generate_dummy_data(num_samples)
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    return output_path
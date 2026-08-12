import torch
from torch.utils.data import Dataset, IterableDataset
from datasets import Dataset as HFDataset
from typing import List, Dict, Any, Tuple
from transformers import PreTrainedModel, PreTrainedTokenizer
from src.utils import (
    generate_random_prompts,
    generate_responses,
    score_responses_with_teacher,
    format_chat_prompt,
    logger
)
from config.config import config

class OPDDataset(Dataset):
    """OPD偏好数据集，存储(prompt, chosen, rejected)三元组"""
    def __init__(self, data: List[Dict[str, str]]):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

class OnlineOPDIterableDataset(IterableDataset):
    """在线生成OPD数据的迭代数据集，边生成边训练"""
    def __init__(
        self,
        student_model: PreTrainedModel,
        teacher_model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        num_prompts_per_epoch: int = None,
        num_responses_per_prompt: int = None,
        beta: float = None
    ):
        super().__init__()
        self.student_model = student_model
        self.teacher_model = teacher_model
        self.tokenizer = tokenizer
        self.num_prompts_per_epoch = num_prompts_per_epoch or config.data.num_prompts_per_epoch
        self.num_responses_per_prompt = num_responses_per_prompt or config.data.num_responses_per_prompt
        self.beta = beta or config.data.beta
        
    def __iter__(self):
        while True:
            # 随机生成一批prompt
            prompts = generate_random_prompts(self.num_prompts_per_epoch)
            logger.info(f"Generated {len(prompts)} random prompts")
            
            # 用学生模型生成多个响应
            logger.info(f"Generating {self.num_responses_per_prompt} responses per prompt with student model...")
            student_responses = generate_responses(
                model=self.student_model,
                tokenizer=self.tokenizer,
                prompts=prompts,
                device=next(self.student_model.parameters()).device,
                num_return_sequences=self.num_responses_per_prompt,
                batch_size=config.train.generate_batch_size
            )
            
            # 用教师模型给所有响应打分
            logger.info("Scoring responses with teacher model...")
            scores = score_responses_with_teacher(
                teacher_model=self.teacher_model,
                tokenizer=self.tokenizer,
                prompts=prompts,
                responses_list=student_responses
            )
            
            # 选择最高分作为chosen，最低分作为rejected
            preference_data = []
            for prompt, responses, score_list in zip(prompts, student_responses, scores):
                if len(responses) < 2:
                    continue
                # 按得分排序
                sorted_pairs = sorted(zip(responses, score_list), key=lambda x: x[1], reverse=True)
                chosen = sorted_pairs[0][0]
                rejected = sorted_pairs[-1][0]
                
                # 过滤掉相同响应的情况
                if chosen == rejected:
                    continue
                
                preference_data.append({
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected
                })
            
            logger.info(f"Generated {len(preference_data)} preference pairs for training")
            
            # 逐个yield样本
            for sample in preference_data:
                yield sample

def build_preference_dataset_from_samples(
    samples: List[Dict[str, str]],
    tokenizer: PreTrainedTokenizer
) -> HFDataset:
    """将偏好样本处理成模型输入格式"""
    processed_data = []
    
    for sample in samples:
        prompt = sample["prompt"]
        chosen = sample["chosen"]
        rejected = sample["rejected"]
        
        # 处理chosen样本
        chosen_messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": chosen}
        ]
        try:
            chosen_text = tokenizer.apply_chat_template(chosen_messages, tokenize=False, enable_thinking=False)
        except TypeError:
            chosen_text = tokenizer.apply_chat_template(chosen_messages, tokenize=False)
        chosen_encodings = tokenizer(
            chosen_text,
            truncation=True,
            max_length=config.train.max_length,
            padding=False
        )
        
        # 处理rejected样本
        rejected_messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": rejected}
        ]
        try:
            rejected_text = tokenizer.apply_chat_template(rejected_messages, tokenize=False, enable_thinking=False)
        except TypeError:
            rejected_text = tokenizer.apply_chat_template(rejected_messages, tokenize=False)
        rejected_encodings = tokenizer(
            rejected_text,
            truncation=True,
            max_length=config.train.max_length,
            padding=False
        )
        
        # 构建prompt输入（仅计算response部分的loss）
        prompt_messages = [{"role": "user", "content": prompt}]
        try:
            prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        prompt_encodings = tokenizer(
            prompt_text,
            truncation=True,
            max_length=config.data.max_prompt_length,
            padding=False
        )
        prompt_len = len(prompt_encodings["input_ids"])
        
        processed_data.append({
            "prompt_input_ids": prompt_encodings["input_ids"],
            "chosen_input_ids": chosen_encodings["input_ids"],
            "chosen_attention_mask": chosen_encodings["attention_mask"],
            "rejected_input_ids": rejected_encodings["input_ids"],
            "rejected_attention_mask": rejected_encodings["attention_mask"],
            "prompt_len": prompt_len
        })
    
    return HFDataset.from_list(processed_data)

def collate_fn(batch: List[Dict], tokenizer: PreTrainedTokenizer) -> Dict[str, torch.Tensor]:
    """DPOPD数据的collate函数"""
    # 分别padding chosen和rejected
    chosen_features = []
    rejected_features = []
    prompt_lens = []
    
    for sample in batch:
        # 截断到max_length
        chosen_ids = sample["chosen_input_ids"][-config.train.max_length:]
        chosen_mask = sample["chosen_attention_mask"][-config.train.max_length:]
        rejected_ids = sample["rejected_input_ids"][-config.train.max_length:]
        rejected_mask = sample["rejected_attention_mask"][-config.train.max_length:]
        pl = min(sample["prompt_len"], len(chosen_ids), len(rejected_ids))
        
        chosen_features.append({
            "input_ids": chosen_ids,
            "attention_mask": chosen_mask
        })
        rejected_features.append({
            "input_ids": rejected_ids,
            "attention_mask": rejected_mask
        })
        prompt_lens.append(pl)
    
    # 用tokenizer进行padding，提前已经手动截断过了
    padded_chosen = tokenizer.pad(
        chosen_features,
        padding=True,
        max_length=config.train.max_length,
        return_tensors="pt"
    )
    padded_rejected = tokenizer.pad(
        rejected_features,
        padding=True,
        max_length=config.train.max_length,
        return_tensors="pt"
    )
    
    # 对齐batch中chosen和rejected的长度
    max_len = max(padded_chosen["input_ids"].shape[1], padded_rejected["input_ids"].shape[1])
    
    def pad_to_len(features, target_len):
        input_ids = features["input_ids"]
        attention_mask = features["attention_mask"]
        current_len = input_ids.shape[1]
        if current_len < target_len:
            pad_size = target_len - current_len
            input_ids = torch.cat([
                torch.full((input_ids.shape[0], pad_size), tokenizer.pad_token_id, dtype=input_ids.dtype),
                input_ids
            ], dim=1)
            attention_mask = torch.cat([
                torch.zeros((attention_mask.shape[0], pad_size), dtype=attention_mask.dtype),
                attention_mask
            ], dim=1)
        return {"input_ids": input_ids, "attention_mask": attention_mask}
    
    padded_chosen = pad_to_len(padded_chosen, max_len)
    padded_rejected = pad_to_len(padded_rejected, max_len)
    
    # 构建labels，prompt部分设为-100不计算loss
    chosen_labels = padded_chosen["input_ids"].clone()
    rejected_labels = padded_rejected["input_ids"].clone()
    
    for i, pl in enumerate(prompt_lens):
        # 重新计算对齐后的prompt长度（因为padding在左侧）
        actual_pl = pl + (max_len - len(chosen_features[i]["input_ids"]))
        chosen_labels[i, :actual_pl] = -100
        actual_pl_rej = pl + (max_len - len(rejected_features[i]["input_ids"]))
        rejected_labels[i, :actual_pl_rej] = -100
    
    # padding部分也设为-100
    chosen_labels[padded_chosen["attention_mask"] == 0] = -100
    rejected_labels[padded_rejected["attention_mask"] == 0] = -100
    
    return {
        "chosen_input_ids": padded_chosen["input_ids"],
        "chosen_attention_mask": padded_chosen["attention_mask"],
        "chosen_labels": chosen_labels,
        "rejected_input_ids": padded_rejected["input_ids"],
        "rejected_attention_mask": padded_rejected["attention_mask"],
        "rejected_labels": rejected_labels,
    }

def generate_offline_dataset(
    student_model: PreTrainedModel,
    teacher_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    num_prompts: int = None,
    save_path: str = None
) -> OPDDataset:
    """生成离线OPD数据集用于快速启动训练"""
    if num_prompts is None:
        num_prompts = config.data.num_prompts_per_epoch
    if save_path is None:
        save_path = f"{config.train.output_dir}/opd_preference_data.pt"
    
    prompts = generate_random_prompts(num_prompts)
    logger.info(f"Generating {config.data.num_responses_per_prompt} responses per prompt...")
    student_responses = generate_responses(
        model=student_model,
        tokenizer=tokenizer,
        prompts=prompts,
        device=next(student_model.parameters()).device,
        num_return_sequences=config.data.num_responses_per_prompt
    )
    
    logger.info("Scoring responses with teacher...")
    scores = score_responses_with_teacher(
        teacher_model=teacher_model,
        tokenizer=tokenizer,
        prompts=prompts,
        responses_list=student_responses
    )
    
    preference_data = []
    for prompt, responses, score_list in zip(prompts, student_responses, scores):
        sorted_pairs = sorted(zip(responses, score_list), key=lambda x: x[1], reverse=True)
        chosen = sorted_pairs[0][0]
        rejected = sorted_pairs[-1][0]
        if chosen == rejected:
            continue
        preference_data.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected
        })
    
    # 保存
    torch.save(preference_data, save_path)
    logger.info(f"Saved {len(preference_data)} preference pairs to {save_path}")
    
    return OPDDataset(preference_data)

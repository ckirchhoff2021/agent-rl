import os
import random
import torch
import numpy as np
import logging
import sys
from typing import List, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer
from config.config import config

def set_seed(seed: int = 42):
    """设置所有随机种子保证可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def setup_logging():
    """配置日志"""
    log_level = getattr(logging, config.log.log_level.upper(), logging.INFO)
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    handlers = [logging.StreamHandler(sys.stdout)]
    if config.log.log_to_file:
        import os
        os.makedirs(config.log.log_dir, exist_ok=True)
        handlers.append(logging.FileHandler(f"{config.log.log_dir}/train.log"))
    
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=handlers
    )
    return logging.getLogger(__name__)

logger = setup_logging()

def load_tokenizer(model_path: str = None):
    """加载tokenizer"""
    if model_path is None:
        model_path = config.model.student_model_name_or_path
    
    cache_dir = config.model.model_cache_dir if os.path.exists(config.model.model_cache_dir) else None
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        cache_dir=cache_dir,
        trust_remote_code=config.model.trust_remote_code,
        padding_side="left"
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    return tokenizer

def load_model(model_path: str, device: str, dtype: torch.dtype = None, is_student: bool = False):
    """加载模型到指定设备"""
    if dtype is None:
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32
        }
        dtype = dtype_map[config.model.torch_dtype]
    
    cache_dir = config.model.model_cache_dir if os.path.exists(config.model.model_cache_dir) else None
    
    logger.info(f"Loading model {model_path} to device {device}...")
    
    model_kwargs = {
        "dtype": dtype,
        "trust_remote_code": config.model.trust_remote_code,
        "cache_dir": cache_dir,
    }
    
    # 教师模型不需要梯度，学生模型需要训练
    if not is_student:
        model_kwargs["device_map"] = {"": device}
        model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
    else:
        # 学生模型单卡加载，避免多卡device_map和手动loss计算的设备不匹配问题
        model_kwargs["device_map"] = {"": device}
        if config.model.use_flash_attention_2:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        if config.train.gradient_checkpointing:
            model.gradient_checkpointing_enable()
    
    logger.info(f"Model {model_path} loaded successfully!")
    return model

def generate_random_prompts(num_prompts: int) -> List[str]:
    """随机生成prompt列表"""
    prompts = []
    for _ in range(num_prompts):
        template = random.choice(config.data.prompt_templates)
        concept = random.choice(config.data.concepts)
        related_concept = random.choice(config.data.related_concepts)
        prompt = template.format(concept=concept, related_concept=related_concept)
        prompts.append(prompt)
    return prompts

def format_chat_prompt(prompt: str, tokenizer) -> str:
    """格式化为聊天模型输入格式，兼容Qwen2/Qwen3模板"""
    messages = [
        {"role": "user", "content": prompt}
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        # 老版本tokenizer不支持enable_thinking参数
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def generate_responses(
    model,
    tokenizer,
    prompts: List[str],
    device: str = None,
    num_return_sequences: int = 1,
    batch_size: int = None
) -> List[List[str]]:
    """批量生成响应，每个prompt返回num_return_sequences个结果"""
    if device is None:
        device = config.train.teacher_device
    if batch_size is None:
        batch_size = config.train.generate_batch_size
    
    all_responses = []
    model.eval()
    
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i+batch_size]
        # 格式化prompt
        formatted_prompts = [format_chat_prompt(p, tokenizer) for p in batch_prompts]
        
        inputs = tokenizer(
            formatted_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.data.max_prompt_length
        ).to(device)
        
        with torch.no_grad():
            gen_kwargs = {
                "max_new_tokens": config.data.max_response_length,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id
            }
            if num_return_sequences > 1:
                gen_kwargs["temperature"] = config.data.temperature
                gen_kwargs["top_p"] = config.data.top_p
                gen_kwargs["do_sample"] = True
            else:
                gen_kwargs["do_sample"] = False
            outputs = model.generate(**inputs, num_return_sequences=num_return_sequences, **gen_kwargs)
        
        # 解码并提取响应部分
        input_length = inputs["input_ids"].shape[1]
        batch_responses = []
        for j in range(len(batch_prompts)):
            prompt_responses = []
            for k in range(num_return_sequences):
                idx = j * num_return_sequences + k
                response_ids = outputs[idx][input_length:]
                response = tokenizer.decode(response_ids, skip_special_tokens=True)
                prompt_responses.append(response.strip())
            batch_responses.append(prompt_responses)
        
        all_responses.extend(batch_responses)
        
        if i % (batch_size * 5) == 0:
            logger.info(f"Generated {i + len(batch_prompts)}/{len(prompts)} prompts responses")
    
    return all_responses

def score_responses_with_teacher(
    teacher_model,
    tokenizer,
    prompts: List[str],
    responses_list: List[List[str]],
    device: str = None,
    batch_size: int = None
) -> List[List[float]]:
    """用教师模型计算每个响应的对数似然得分（用于排序选择最佳/最差）"""
    if device is None:
        device = config.train.teacher_device
    if batch_size is None:
        batch_size = config.train.generate_batch_size
    
    all_scores = []
    teacher_model.eval()
    
    # 展开所有(prompt, response)对
    all_pairs = []
    pair_indices = []
    for prompt_idx, (prompt, responses) in enumerate(zip(prompts, responses_list)):
        for resp_idx, response in enumerate(responses):
            all_pairs.append((prompt, response))
            pair_indices.append((prompt_idx, resp_idx))
    
    # 批量计算得分
    all_pair_scores = []
    for i in range(0, len(all_pairs), batch_size):
        batch_pairs = all_pairs[i:i+batch_size]
        formatted_inputs = []
        for prompt, response in batch_pairs:
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response}
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False)
            formatted_inputs.append(text)
        
        inputs = tokenizer(
            formatted_inputs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.train.max_length
        ).to(device)
        
        labels = inputs["input_ids"].clone()
        labels[labels == tokenizer.pad_token_id] = -100
        
        with torch.no_grad():
            outputs = teacher_model(**inputs, labels=labels)
            # 计算每个样本的平均负对数似然作为得分
            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
            per_token_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            per_token_loss = per_token_loss.view(shift_labels.shape)
            
            # 只计算response部分的平均loss（prompt部分mask为0）
            valid_mask = (shift_labels != -100).float()
            avg_loss = (per_token_loss * valid_mask).sum(dim=1) / valid_mask.sum(dim=1)
            scores = -avg_loss  # 负loss越大越好
            
            all_pair_scores.extend(scores.cpu().numpy().tolist())
    
    # 重新组织成每个prompt对应多个得分
    all_scores = [[0.0 for _ in range(len(responses_list[0]))] for _ in range(len(prompts))]
    for (prompt_idx, resp_idx), score in zip(pair_indices, all_pair_scores):
        all_scores[prompt_idx][resp_idx] = score
    
    return all_scores

# train_opd_grpo.py OPD蒸馏 + GRPO联合训练脚本
from datasets import load_dataset
from trl import GRPOTrainer, GRPOConfig
from trl.rewards import accuracy_reward
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
import torch
import torch.nn.functional as F
import re
import wandb
import os

# ==================== 配置 ====================
STUDENT_MODEL_PATH = "/mnt/bn/ts-vllm-cpt-0/checkpoints/Qwen3.5-0.8B-sft"  # 学生模型
TEACHER_MODEL_PATH = "/mnt/bn/ts-vllm-cpt-0/tos/Qwen3.5-4B-rl"  # 教师模型
DATASET_PATH = "/mnt/bn/ts-vllm-cpt-0/datas/argos-dp/train/seed/seed-grpo.json"
OUTPUT_DIR = "/mnt/bn/ts-vllm-cpt-0/datas/argos-dp/train/seed/opd_grpo_outputs"
OPD_LAMBDA = 0.3  # OPD蒸馏损失权重
GRPO_LAMBDA = 1.0  # GRPO强化损失权重
TEMPERATURE = 1.0  # 蒸馏温度

# ==================== 加载模型和tokenizer ====================
print("=== 加载学生模型 ===")
student_model = AutoModelForCausalLM.from_pretrained(
    STUDENT_MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(STUDENT_MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token

# LoRA配置（和原GRPO脚本一致）
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
student_model = get_peft_model(student_model, lora_config)
student_model.print_trainable_parameters()

# 加载教师模型（冻结参数，仅做前向推理算logits）
print("=== 加载教师模型 ===")
teacher_model = AutoModelForCausalLM.from_pretrained(
    TEACHER_MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
teacher_model.eval()
for param in teacher_model.parameters():
    param.requires_grad = False
print("=== 模型加载完成 ===")

# ==================== 奖励函数（完全复用原GRPO奖励设计） ====================
def format_reward_func(completions, **kwargs):
    pattern = r'<reason>(.*?)</reason>\s*<result>(.*?)</result>\s*<recover>(.*?)</recover>'
    rewards = []
    for completion_group in completions:
        for content in completion_group:
            match = re.search(pattern, content['content'], re.DOTALL)
            rewards.append(0.2 if match else 0.0)
    return rewards

def extract_result(completion):
    pattern = r'<result>(.*?)</result>'
    match = re.search(pattern, completion, re.DOTALL)
    return match.group(1).strip() if match else ""

def extract_recover(completion):
    pattern = r'<recover>(.*?)</recover>'
    match = re.search(pattern, completion, re.DOTALL)
    return match.group(1).strip() if match else ""

def curve_accuracy_reward(completions, **kwargs):
    ground_truth = kwargs.get("curve_ground_truth")
    rewards = []
    for completion_group, gt in zip(completions, ground_truth):
        for completion in completion_group:
            res = extract_result(completion['content'])
            rewards.append(1.0 if res == gt else 0.0)
    return rewards

def recover_accuracy_reward(completions, **kwargs):
    ground_truth = kwargs.get("recover_ground_truth")
    rewards = []
    for completion_group, gt in zip(completions, ground_truth):
        for completion in completion_group:
            res = extract_recover(completion['content'])
            rewards.append(0.5 if res == gt else 0.0)
    return rewards

# ==================== OPD+GRPO自定义Trainer ====================
class OPDGRPOTrainer(GRPOTrainer):

    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        self._last_prompt_ids = batch["prompt_ids"]
        self._last_completion_ids = batch["completion_ids"]
        self._last_completion_mask = batch["completion_mask"]
        self._last_completions = []
        for i in range(batch["completion_ids"].shape[0]):
            valid_len = batch["completion_mask"][i].sum().item()
            comp_text = self._tokenizer.decode(batch["completion_ids"][i, :valid_len], skip_special_tokens=True)
            self._last_completions.append([{"content": comp_text}])
        return batch

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # 1. 先计算原始GRPO损失
        grpo_loss = super().compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
        
        # 2. 计算OPD在线蒸馏损失（学生和教师生成序列的KL散度）
        opd_loss = 0.0
        if hasattr(self, '_last_completions') and self._last_completions is not None:
            # 获取prompt和生成的completion


            
            encodings_input_ids = torch.cat([self._last_prompt_ids, self._last_completion_ids], dim=1).to(model.device)
            encodings_attention_mask = torch.cat([torch.ones_like(self._last_prompt_ids, device=model.device), self._last_completion_mask.to(model.device)], dim=1)
            encodings = {"input_ids": encodings_input_ids, "attention_mask": encodings_attention_mask}
            
            with torch.no_grad():
                teacher_logits = teacher_model(**encodings).logits
            student_logits = model(**encodings).logits
            
            # 只计算生成部分的KL散度（忽略prompt部分）
            prompt_len = torch.full((student_logits.size(0),), self._last_prompt_ids.size(1), device=model.device, dtype=torch.long)
            mask = torch.arange(student_logits.size(1), device=model.device)[None, :] >= prompt_len[:, None]
            
            # 温度缩放+KL散度
            student_log_probs = F.log_softmax(student_logits / TEMPERATURE, dim=-1)
            teacher_probs = F.softmax(teacher_logits / TEMPERATURE, dim=-1)
            kl_div = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(-1)
            opd_loss = (kl_div * mask).sum() / mask.sum()
        
        # 3. 联合损失 = GRPO损失 + λ*OPD蒸馏损失
        total_loss = GRPO_LAMBDA * grpo_loss + OPD_LAMBDA * opd_loss
        
        return (total_loss, {}) if return_outputs else total_loss

# ==================== 加载数据集 ====================
dataset = load_dataset("json", data_files=DATASET_PATH)["train"]
dataset = dataset.rename_column("recover_label", "recover_ground_truth")
dataset = dataset.rename_column("curve_label", "curve_ground_truth")
print("训练集样本数:", len(dataset))

# ==================== 训练配置 ====================
training_args = GRPOConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    num_train_epochs=3,
    logging_steps=5,
    logging_first_step=True,
    save_steps=100,
    report_to=[],
    bf16=True,
    learning_rate=5e-6,
    use_vllm=False,
    num_generations=4,
    max_completion_length=4096,
    remove_unused_columns=False,
)

# ==================== 训练 ====================
trainer = OPDGRPOTrainer(
    model=student_model,
    processing_class=tokenizer,
    reward_funcs=[format_reward_func, curve_accuracy_reward, recover_accuracy_reward],
    args=training_args,
    train_dataset=dataset,
)

print("=== 开始OPD+GRPO联合训练 ===")
print(f"OPD损失权重: {OPD_LAMBDA}, GRPO损失权重: {GRPO_LAMBDA}, 蒸馏温度: {TEMPERATURE}")
trainer.train()

# 保存最终模型
trainer.save_model(os.path.join(OUTPUT_DIR, "final"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final"))
print("✅ 训练完成，模型已保存到", OUTPUT_DIR)

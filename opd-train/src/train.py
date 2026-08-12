import os
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import get_scheduler
from tqdm.auto import tqdm
from functools import partial

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import config
from src.utils import (
    set_seed,
    load_model,
    load_tokenizer,
    logger,
    generate_random_prompts,
    generate_responses,
    score_responses_with_teacher
)
from src.data_generator import (
    build_preference_dataset_from_samples,
    collate_fn,
    generate_offline_dataset,
    OPDDataset
)

class OPDPolicyTrainer:
    """OPD (Online Preference Distillation) 训练器"""
    def __init__(self):
        set_seed(config.train.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 分别加载教师和学生的tokenizer，避免词表大小不匹配
        logger.info("Loading tokenizer...")
        self.teacher_tokenizer = load_tokenizer(config.model.teacher_model_name_or_path)
        self.tokenizer = load_tokenizer(config.model.student_model_name_or_path)  # 学生训练用自己的tokenizer
        logger.info(f"教师tokenizer词表大小: {self.teacher_tokenizer.vocab_size}, 学生tokenizer词表大小: {self.tokenizer.vocab_size}")
        
        # 加载教师模型（固定）
        logger.info("Loading teacher model...")
        self.teacher_model = load_model(
            config.model.teacher_model_name_or_path,
            device=config.train.teacher_device,
            is_student=False
        )
        
        # 加载学生模型（待训练），先固定单卡训练，避免多卡device_map设备不匹配问题，后续可扩展多卡
        logger.info("Loading student model...")
        self.student_model = load_model(
            config.model.student_model_name_or_path,
            device=config.train.student_devices[0],
            is_student=True
        )
        self.student_device = torch.device(config.train.student_devices[0])
        
        # 设置优化器
        self.optimizer = torch.optim.AdamW(
            self.student_model.parameters(),
            lr=config.train.learning_rate,
            weight_decay=config.train.weight_decay
        )
        
        # 混合精度训练
        self.scaler = torch.cuda.amp.GradScaler(enabled=config.train.fp16)
        
        self.beta = config.data.beta
        self.global_step = 0
        
    def compute_opd_loss(self, batch):
        """计算OPD损失（基于DPO损失，使用教师打分偏好对）"""
        # 移动到学生模型所在设备
        chosen_input_ids = batch["chosen_input_ids"].to(self.student_device)
        chosen_attention_mask = batch["chosen_attention_mask"].to(self.student_device)
        chosen_labels = batch["chosen_labels"].to(self.student_device)
        rejected_input_ids = batch["rejected_input_ids"].to(self.student_device)
        rejected_attention_mask = batch["rejected_attention_mask"].to(self.student_device)
        rejected_labels = batch["rejected_labels"].to(self.student_device)
        
        # 计算学生模型对chosen和rejected的log概率
        def get_log_probs(model, input_ids, attention_mask, labels):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # 计算每个token的log prob，先把-100替换成0避免索引越界，后面再mask掉
            valid_mask = (shift_labels != -100)
            safe_labels = shift_labels.clone()
            safe_labels[~valid_mask] = 0
            
            log_probs = F.log_softmax(shift_logits, dim=-1)
            per_token_log_probs = log_probs.gather(
                dim=-1,
                index=safe_labels.unsqueeze(-1)
            ).squeeze(-1)
            
            # 只计算有效位置的平均log prob
            per_token_log_probs[~valid_mask] = 0.0
            avg_log_prob = (per_token_log_probs * valid_mask.float()).sum(dim=-1) / valid_mask.float().sum(dim=-1).clamp(min=1e-8)
            return avg_log_prob
        
        # 学生模型的log prob
        chosen_logps = get_log_probs(self.student_model, chosen_input_ids, chosen_attention_mask, chosen_labels)
        rejected_logps = get_log_probs(self.student_model, rejected_input_ids, rejected_attention_mask, rejected_labels)
        
        # DPO/OPD损失
        logits = self.beta * (chosen_logps - rejected_logps)
        loss = -F.logsigmoid(logits).mean()
        
        # 计算准确率
        accuracy = (logits > 0).float().mean()
        
        return loss, accuracy
    
    def train_step(self, batch):
        """单步训练"""
        self.student_model.train()
        
        with torch.cuda.amp.autocast(enabled=(config.train.fp16 or config.train.bf16)):
            loss, accuracy = self.compute_opd_loss(batch)
        
        # 梯度累积
        loss = loss / config.train.gradient_accumulation_steps
        self.scaler.scale(loss).backward()
        
        if (self.global_step + 1) % config.train.gradient_accumulation_steps == 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
        
        return loss.item() * config.train.gradient_accumulation_steps, accuracy.item()
    
    def generate_preference_batch(self, num_prompts):
        """生成一批在线偏好数据，教师和学生使用各自tokenizer，中间用纯文本传递"""
        prompts = generate_random_prompts(num_prompts)
        
        # 学生生成多个响应（用学生tokenizer）
        student_responses = generate_responses(
            model=self.student_model,
            tokenizer=self.tokenizer,
            prompts=prompts,
            device=self.student_device,
            num_return_sequences=config.data.num_responses_per_prompt,
            batch_size=config.train.generate_batch_size
        )
        
        # 教师打分（用教师tokenizer）
        scores = score_responses_with_teacher(
            teacher_model=self.teacher_model,
            tokenizer=self.teacher_tokenizer,
            prompts=prompts,
            responses_list=student_responses,
            device=config.train.teacher_device
        )
        
        # 构建偏好对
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
        
        # 处理成数据集
        dataset = build_preference_dataset_from_samples(preference_data, self.tokenizer)
        return dataset
    
    def train(self, use_online=True, offline_data_path=None):
        """训练入口"""
        logger.info("Starting OPD training...")
        
        # 先验证一下生成是否正常
        logger.info("Testing generation pipeline...")
        test_prompts = generate_random_prompts(2)
        test_responses = generate_responses(
            self.teacher_model, self.teacher_tokenizer, test_prompts, 
            device=config.train.teacher_device, num_return_sequences=1, batch_size=2
        )
        logger.info(f"Teacher test response: {test_responses[0][0][:100]}...")
        
        # 学习率调度器
        num_update_steps_per_epoch = config.data.num_prompts_per_epoch // config.train.per_device_train_batch_size
        max_train_steps = config.train.num_train_epochs * num_update_steps_per_epoch
        lr_scheduler = get_scheduler(
            name=config.train.lr_scheduler_type,
            optimizer=self.optimizer,
            num_warmup_steps=int(max_train_steps * config.train.warmup_ratio),
            num_training_steps=max_train_steps
        )
        
        progress_bar = tqdm(range(max_train_steps), desc="Training")
        total_loss = 0
        total_acc = 0
        log_loss = 0
        log_acc = 0
        
        # 初始生成一批离线数据快速启动
        if use_online:
            logger.info("Generating initial offline preference dataset...")
            initial_dataset = self.generate_preference_batch(num_prompts=40)
            train_dataloader = DataLoader(
                initial_dataset,
                batch_size=config.train.per_device_train_batch_size,
                shuffle=True,
                collate_fn=partial(collate_fn, tokenizer=self.tokenizer),
                num_workers=0
            )
            data_iter = iter(train_dataloader)
        
        for epoch in range(config.train.num_train_epochs):
            logger.info(f"\n=== Epoch {epoch + 1}/{config.train.num_train_epochs} ===")
            
            if not use_online:
                # 离线模式：先固定数据集
                if offline_data_path and os.path.exists(offline_data_path):
                    pref_data = torch.load(offline_data_path)
                else:
                    pref_data = generate_offline_dataset(
                        self.student_model, self.teacher_model, self.tokenizer
                    )
                dataset = build_preference_dataset_from_samples(pref_data.data, self.tokenizer)
                train_dataloader = DataLoader(
                    dataset,
                    batch_size=config.train.per_device_train_batch_size,
                    shuffle=True,
                    collate_fn=partial(collate_fn, tokenizer=self.tokenizer),
                    num_workers=0
                )
                data_iter = iter(train_dataloader)
            
            for step in range(num_update_steps_per_epoch):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    # 迭代完了就重新生成一批新数据（在线OPD核心）
                    if use_online:
                        logger.info(f"Generating new batch of preference data...")
                        new_dataset = self.generate_preference_batch(num_prompts=40)
                        train_dataloader = DataLoader(
                            new_dataset,
                            batch_size=config.train.per_device_train_batch_size,
                            shuffle=True,
                            collate_fn=partial(collate_fn, tokenizer=self.tokenizer),
                            num_workers=0
                        )
                        data_iter = iter(train_dataloader)
                        batch = next(data_iter)
                    else:
                        break
                
                loss, acc = self.train_step(batch)
                lr_scheduler.step()
                
                total_loss += loss
                total_acc += acc
                log_loss += loss
                log_acc += acc
                self.global_step += 1
                progress_bar.update(1)
                progress_bar.set_postfix(loss=loss, acc=acc, lr=lr_scheduler.get_last_lr()[0])
                
                # 日志
                if self.global_step % config.train.logging_steps == 0:
                    avg_loss = log_loss / config.train.logging_steps
                    avg_acc = log_acc / config.train.logging_steps
                    logger.info(f"Step {self.global_step} | Loss: {avg_loss:.4f} | Acc: {avg_acc:.4f} | LR: {lr_scheduler.get_last_lr()[0]:.2e}")
                    log_loss = 0
                    log_acc = 0
                
                # 保存检查点
                if self.global_step % config.train.save_steps == 0:
                    save_path = f"{config.train.output_dir}/checkpoint-{self.global_step}"
                    logger.info(f"Saving checkpoint to {save_path}")
                    self.student_model.save_pretrained(save_path)
                    self.tokenizer.save_pretrained(save_path)
            
            # epoch结束保存
            epoch_save_path = f"{config.train.output_dir}/checkpoint-epoch-{epoch + 1}"
            self.student_model.save_pretrained(epoch_save_path)
            self.tokenizer.save_pretrained(epoch_save_path)
            logger.info(f"Epoch {epoch+1} finished. Model saved to {epoch_save_path}")
        
        # 最终保存
        final_save_path = f"{config.train.output_dir}/final"
        self.student_model.save_pretrained(final_save_path)
        self.tokenizer.save_pretrained(final_save_path)
        logger.info(f"Training completed! Final model saved to {final_save_path}")
        logger.info(f"Final average loss: {total_loss/max_train_steps:.4f}, average accuracy: {total_acc/max_train_steps:.4f}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="使用在线OPD训练模式")
    parser.add_argument("--offline_data", type=str, default=None, help="离线偏好数据路径")
    parser.add_argument("--teacher", type=str, default=None, help="教师模型路径覆盖")
    parser.add_argument("--student", type=str, default=None, help="学生模型路径覆盖")
    args = parser.parse_args()
    
    if args.teacher:
        config.model.teacher_model_name_or_path = args.teacher
    if args.student:
        config.model.student_model_name_or_path = args.student
    
    trainer = OPDPolicyTrainer()
    trainer.train(use_online=args.online, offline_data_path=args.offline_data)

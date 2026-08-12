"""
训练器模块：DPO/Agent-RL训练，支持日志记录、loss曲线绘制
"""
import os
import json
import time
import matplotlib.pyplot as plt
from trl import DPOConfig, DPOTrainer
from .data import generate_agent_preference_data

class AgentRLTrainer:
    def __init__(self, output_dir: str = "/home/chenxiang.101/agents/agent_rl/outputs"):
        self.output_dir = output_dir
        self.log_dir = os.path.join(output_dir, "logs")
        self.checkpoint_dir = os.path.join(output_dir, "checkpoints")
        self.curve_dir = os.path.join(output_dir, "curves")
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.curve_dir, exist_ok=True)
        self.train_losses = []
        self.rewards_accuracies = []
        self.steps = []
        
    def train(self, model, ref_model, tokenizer, num_epochs: int = 3, batch_size: int = 2):
        """启动DPO训练"""
        # 生成数据
        print("生成训练数据集（75%多步轨迹+25%单步，标准多轮对话格式）...")
        train_dataset = generate_agent_preference_data(num_samples=256, multi_step_ratio=0.75)
        
        # 处理多轮对话数据：用chat template格式化，自动mask user/tool部分
        print("处理对话数据，自动mask工具返回结果...")
        def process_chat_sample(sample):
            # 完整消息列表：prompt + chosen/rejected
            chosen_messages = sample["prompt"] + sample["chosen"]
            rejected_messages = sample["prompt"] + sample["rejected"]
            
            # 格式化prompt
            prompt_text = tokenizer.apply_chat_template(
                sample["prompt"], tokenize=False, add_generation_prompt=False
            )
            # 格式化chosen/rejected
            chosen_text = tokenizer.apply_chat_template(
                chosen_messages, tokenize=False, add_generation_prompt=False
            )
            rejected_text = tokenizer.apply_chat_template(
                rejected_messages, tokenize=False, add_generation_prompt=False
            )
            
            # 截掉prefix部分，只保留response部分（TRL会自动拼接prompt和response）
            chosen_response = chosen_text[len(prompt_text):]
            rejected_response = rejected_text[len(prompt_text):]
            
            return {
                "prompt": prompt_text,
                "chosen": chosen_response,
                "rejected": rejected_response
            }
        
        train_dataset = train_dataset.map(process_chat_sample, remove_columns=train_dataset.column_names)
        print(f"数据处理完成，单条样本prompt长度示例：{len(train_dataset[0]['prompt'])}字符")
        
        # 训练配置
        training_args = DPOConfig(
            output_dir=self.checkpoint_dir,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=4,
            learning_rate=5e-5,
            num_train_epochs=num_epochs,
            logging_steps=2,
            save_strategy="epoch",
            bf16=True,
            fp16=False,
            optim="paged_adamw_8bit",
            max_length=1024,  # 适配多步长序列，从512扩容到1024
            beta=0.1,
            remove_unused_columns=False,
            gradient_checkpointing=True,
            report_to="none",
            save_total_limit=3,
        )
        
        # 初始化trainer
        trainer = DPOTrainer(
            model=model,
            ref_model=ref_model,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
        )
        
        # 添加日志回调
        from transformers import TrainerCallback
        class LogCallback(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                step = state.global_step
                if logs and "loss" in logs:
                    self.trainer_ref.steps.append(step)
                    self.trainer_ref.train_losses.append(logs["loss"])
                    if "rewards/accuracies" in logs:
                        self.trainer_ref.rewards_accuracies.append(logs["rewards/accuracies"])
                    # 保存日志
                    with open(os.path.join(self.trainer_ref.log_dir, "train_log.jsonl"), "a", encoding="utf-8") as f:
                        import time as _time
                        log_entry = {"step": step, "timestamp": _time.time(), **logs}
                        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        
        log_cb = LogCallback()
        log_cb.trainer_ref = self
        trainer.add_callback(log_cb)
        
        # 开始训练
        print("开始训练...")
        trainer.train()
        
        # 保存最终模型
        final_model_path = os.path.join(self.output_dir, "final_lora")
        trainer.save_model(final_model_path)
        tokenizer.save_pretrained(final_model_path)
        print(f"训练完成，模型保存到: {final_model_path}")
        
        # 绘制loss曲线
        self.plot_loss_curve()
        
        return trainer
    
    def plot_loss_curve(self):
        """绘制训练loss和奖励准确率曲线"""
        if not self.train_losses:
            print("没有训练数据，无法绘制曲线")
            return
        
        plt.figure(figsize=(12, 5))
        # loss曲线
        plt.subplot(1, 2, 1)
        plt.plot(self.steps, self.train_losses, label="Train Loss", color="#1f77b4")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.title("DPO Training Loss Curve")
        plt.grid(alpha=0.3)
        plt.legend()
        
        # 奖励准确率曲线
        if self.rewards_accuracies:
            plt.subplot(1, 2, 2)
            plt.plot(self.steps[:len(self.rewards_accuracies)], self.rewards_accuracies, label="Reward Accuracy", color="#ff7f0e")
            plt.xlabel("Step")
            plt.ylabel("Accuracy")
            plt.title("DPO Reward Accuracy Curve")
            plt.ylim(0, 1.05)
            plt.grid(alpha=0.3)
            plt.legend()
        
        plt.tight_layout()
        curve_path = os.path.join(self.curve_dir, "training_curve.png")
        plt.savefig(curve_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"训练曲线保存到: {curve_path}")
        return curve_path

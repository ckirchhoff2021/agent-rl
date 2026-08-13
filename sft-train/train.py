"""
SFT训练入口：基于TRL SFTTrainer，4bit QLoRA训练函数调用模型
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from transformers import TrainingArguments
from trl import SFTTrainer
from src.model import load_model_and_tokenizer, MODEL_PATH
from src.data import load_and_process_func_calling_data, formatting_func

def main():
    OUTPUT_DIR = "/home/chenxiang.101/agents/agent_rl/sft-train/outputs"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*60)
    print("SFT函数调用模型训练启动")
    print(f"基础模型: {MODEL_PATH}")
    print(f"输出目录: {OUTPUT_DIR}")
    print("="*60)
    
    # 加载模型和tokenizer
    print("\n[1/3] 加载模型和Tokenizer...")
    model, tokenizer, peft_config = load_model_and_tokenizer(load_in_4bit=True)
    
    # 加载数据集
    print("\n[2/3] 加载训练数据集...")
    dataset = load_and_process_func_calling_data()
    
    # 训练配置
    print("\n[3/3] 启动3epoch SFT训练...")
    training_args = TrainingArguments(
        output_dir=os.path.join(OUTPUT_DIR, "checkpoints"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=3,
        logging_steps=5,
        save_strategy="epoch",
        bf16=True,
        fp16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        report_to="none",
        save_total_limit=2,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
    )
    
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        formatting_func=formatting_func,
    )
    
    # 开始训练
    trainer.train()
    
    # 保存最终模型
    final_model_path = os.path.join(OUTPUT_DIR, "final_lora")
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print(f"\n✅ 训练完成！模型保存到: {final_model_path}")

if __name__ == "__main__":
    main()

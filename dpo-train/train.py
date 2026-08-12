"""
Agent-RL训练框架入口
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import load_model_and_tokenizer
from src.trainer import AgentRLTrainer

def main():
    print("="*60)
    print("Agent-RL DPO训练框架启动")
    print(f"基础模型: Qwen3.5-0.8B")
    print(f"输出目录: /home/chenxiang.101/agents/agent_rl/outputs")
    print("="*60)
    
    # 加载模型
    print("\n[1/3] 加载模型和Tokenizer...")
    model, ref_model, tokenizer = load_model_and_tokenizer(load_in_4bit=True)
    
    # 初始化训练器
    print("\n[2/3] 初始化训练器...")
    trainer = AgentRLTrainer()
    
    # 启动训练（3个epoch）
    print("\n[3/3] 开始3 epoch训练...")
    trainer.train(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        num_epochs=3,
        batch_size=2
    )
    
    print("\n✅ 全部训练流程完成！")
    print(f"日志路径: {trainer.log_dir}")
    print(f"checkpoint路径: {trainer.checkpoint_dir}")
    print(f"最终模型路径: {os.path.join(trainer.output_dir, 'final_lora')}")
    print(f"训练曲线路径: {trainer.curve_dir}")

if __name__ == "__main__":
    main()

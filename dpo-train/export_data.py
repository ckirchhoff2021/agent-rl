"""
导出完整DPO训练数据（单步+多步）到本地JSONL文件
"""
import json
from src.data import generate_agent_preference_data

if __name__ == "__main__":
    # 生成完整训练数据：256条，75%多步+25%单步
    dataset = generate_agent_preference_data(num_samples=256, multi_step_ratio=0.75)
    
    # 导出路径
    output_path = "/home/chenxiang.101/agents/agent_rl/outputs/dpo_train_data.jsonl"
    
    # 写入JSONL：每行一条样本
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in dataset:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    
    # 统计单步/多步数量
    multi_step_count = sum(1 for s in dataset if "<tool_call>" in s["chosen"])
    single_step_count = len(dataset) - multi_step_count
    
    print(f"✅ 训练数据导出完成！")
    print(f"保存路径: {output_path}")
    print(f"总样本数: {len(dataset)}条")
    print(f"  - 多步轨迹样本: {multi_step_count}条（占比{round(multi_step_count/len(dataset)*100,1)}%）")
    print(f"  - 单步工具/问答样本: {single_step_count}条（占比{round(single_step_count/len(dataset)*100,1)}%）")
    print(f"\n你可以直接用文本编辑器打开查看，或者用head命令预览前几行。")

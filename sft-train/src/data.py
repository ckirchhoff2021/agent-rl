"""
SFT数据处理模块：加载hermes-function-calling-v1单轮函数调用数据，转换为Qwen对话格式
"""
import json
import os
from datasets import Dataset

# 数据集路径
DATA_PATH = "/home/chenxiang.101/workspace/datas/function-calls/hermes-function-calling-v1/func-calling-singleturn.json"

def load_and_process_func_calling_data(data_path: str = DATA_PATH) -> Dataset:
    """
    加载ShareGPT格式的单轮函数调用数据，应用chat template转换为模型输入格式
    """
    print(f"加载SFT数据: {data_path}")
    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    
    processed = []
    for sample in raw_data:
        conversations = sample["conversations"]
        messages = []
        for turn in conversations:
            role_map = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}
            role = role_map.get(turn["from"], "user")
            messages.append({"role": role, "content": turn["value"]})
        processed.append({"messages": messages})
    
    dataset = Dataset.from_list(processed)
    print(f"加载完成，总样本数: {len(dataset)}")
    print(f"样例消息数: {len(dataset[0]['messages'])}轮")
    return dataset

def formatting_func(example):
    """直接返回messages格式，TRL SFTTrainer会自动应用chat template并mask非assistant部分"""
    return example["messages"]

if __name__ == "__main__":
    dataset = load_and_process_func_calling_data()
    print(f"\n样例数据:\n{dataset[0]['messages'][2]['content'][:300]}...")

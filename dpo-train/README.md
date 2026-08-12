# Agent-RL 训练框架
基于QLoRA+DPO的轻量Agent-RL训练框架，适配Qwen3.5-0.8B模型，本地GPU即可运行。

## 目录结构
```
agent_rl/
├── src/
│   ├── data.py          # 数据生成模块（自动生成工具调用偏好对）
│   ├── model.py         # 模型加载模块（4bit QLoRA支持）
│   └── trainer.py       # 训练器模块（DPO训练、日志、loss曲线绘制）
├── tests/
│   └── test_all.py      # 单元测试用例
├── outputs/
│   ├── logs/            # 训练日志（JSONL格式）
│   ├── checkpoints/     # 训练中间checkpoint
│   ├── curves/          # 训练loss/准确率曲线图片
│   └── final_lora/      # 最终训练好的LoRA权重
├── train.py             # 训练入口脚本
└── README.md
```

## 使用方法
```bash
# 运行单元测试
/home/chenxiang.101/agents/envs/.venv/bin/python tests/test_all.py

# 启动3 epoch训练
/home/chenxiang.101/agents/envs/.venv/bin/python train.py
```

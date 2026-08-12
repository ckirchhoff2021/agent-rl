# Agent-RL 轻量训练框架
基于QLoRA+DPO的端侧小模型Agent强化学习训练框架，本地单GPU即可运行，支持单步工具调用、多步对话Agent轨迹训练。

---
## 🎯 框架特性
- ✅ **轻量高效**：4bit QLoRA量化训练，0.8B模型单卡8GB显存即可跑，训练3epoch仅需7分钟左右
- ✅ **原生多轮对话支持**：适配Qwen系列模型原生对话格式，自动区分user/assistant/tool角色，tool返回结果自动mask不计算loss，模型不会学习生成工具返回内容
- ✅ **多步轨迹支持**：支持训练长程多步Agent任务（代码生成&修复、信息搜索总结、文件操作处理等多步交互场景）
- ✅ **完整训练闭环**：自动数据生成、训练、日志记录、loss曲线绘制、checkpoint保存、模型推理验证全链路打通
- ✅ **训练即所得**：训练完成的LoRA权重可以直接加载用于推理，无需额外合并处理

---
## 📁 目录结构
```
agent_rl/
├── dpo-train/                # DPO离线偏好训练模块（当前稳定版本）
│   ├── src/
│   │   ├── data.py           # 数据生成模块：自动生成单步工具、多步对话Agent偏好数据集
│   │   ├── model.py          # 模型加载模块：Qwen模型加载、4bit量化、LoRA配置
│   │   └── trainer.py        # 训练器模块：DPO训练、日志回调、loss曲线绘制
│   ├── tests/
│   │   └── test_all.py       # 单元测试：验证数据、模型、训练器模块功能正常
│   ├── outputs/              # 训练产物自动保存目录
│   │   ├── logs/             # JSONL格式训练日志（每步loss/奖励/准确率等指标）
│   │   ├── checkpoints/      # 每个epoch自动保存的中间checkpoint
│   │   ├── curves/           # 训练loss+奖励准确率曲线图
│   │   └── final_lora/       # 最终训练完成的LoRA权重
│   ├── train.py              # 训练入口脚本
│   ├── test_inference.py     # 推理测试脚本：加载训练好的LoRA权重验证效果
│   ├── export_data.py        # 数据导出脚本：将训练数据导出为JSONL格式
│   └── README.md
└── opd-train/                # 待开发：在线偏好/在线RL训练模块（PPO/GRPO）
```

---
## 🚀 快速开始
### 环境依赖
- Python 3.10+
- PyTorch 2.0+
- 核心依赖：transformers, peft, trl, accelerate, bitsandbytes, datasets, matplotlib
> 依赖已在 `/home/chenxiang.101/agents/envs/.venv` 环境中预装完成

### 1. 运行单元测试（验证环境正常）
```bash
cd dpo-train
/home/chenxiang.101/agents/envs/.venv/bin/python tests/test_all.py
```
所有测试通过后再启动训练。

### 2. 启动3epoch DPO训练
```bash
/home/chenxiang.101/agents/envs/.venv/bin/python train.py
```
训练完成后产物自动保存到 `outputs/` 目录下。

### 3. 推理测试
```bash
/home/chenxiang.101/agents/envs/.venv/bin/python test_inference.py
```

### 4. 导出训练数据查看
```bash
/home/chenxiang.101/agents/envs/.venv/bin/python export_data.py
# 导出路径：outputs/dpo_train_data.jsonl
```

---
## ⚙️ 配置说明
所有配置可以直接在 `src/` 下对应模块修改：
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| 基础模型路径 | `/home/chenxiang.101/workspace/checkpoints/Qwen3.5-0.8B` | 可修改为其他Qwen系列模型路径 |
| 训练样本量 | 256条，75%多步轨迹+25%单步 | 可在`trainer.py`中修改`num_samples`和`multi_step_ratio` |
| 训练epoch | 3 | 可在`train.py`中修改`num_epochs`参数 |
| batch size | 2 | 可根据显存大小调整，显存不足可以调小或增大`gradient_accumulation_steps` |
| 最大序列长度 | 1024 | 长轨迹任务可适当调大，注意显存占用 |
| DPO beta | 0.1 | DPO KL惩罚系数，默认0.1通用 |
| LoRA参数 | r=8, alpha=16, dropout=0.05 | 可在`src/model.py`中调整LoRA配置 |

---
## 📊 训练效果（默认配置）
| 指标 | 数值 |
|------|------|
| 训练耗时 | ~7分钟（0.8B模型，3epoch，单GPU） |
| 显存占用 | ~8GB |
| 最终训练loss | ~0.027 |
| 奖励准确率 | 100%（正确轨迹奖励始终高于错误轨迹） |
| LoRA参数量 | 3.2M（占总参数0.42%） |
| 支持场景 | 单步工具调用、多步代码任务、多步搜索任务、多步文件操作任务 |

---
## 📝 数据格式说明
训练数据采用标准多轮对话格式，自动适配Qwen原生chat template，角色定义：
- `user`：用户任务/指令，自动mask不计算loss
- `assistant`：模型输出（思考、工具调用、最终回答），是训练目标
- `tool`：工具/环境返回结果/报错信息，自动mask不计算loss，模型不会学习生成工具返回内容

样例数据：
```json
{
  "prompt": [{"role": "user", "content": "搜索2026年北京AI大会举办时间地点"}],
  "chosen": [
    {"role": "assistant", "content": "\n"},
    {"role": "tool", "content": "2026世界人工智能大会北京峰会将于2026年9月15日-17日在北京国家会议中心举办"},
    {"role": "assistant", "content": "<final>2026北京AI大会举办时间：2026年9月15-17日，地点：国家会议中心</final>"}
  ],
  "rejected": [
    {"role": "assistant", "content": "\n"},
    {"role": "tool", "content": "无相关结果"},
    {"role": "assistant", "content": "<final>找不到相关信息</final>"}
  ]
}
```
可以直接在`src/data.py`中扩展自己的业务场景轨迹数据，不需要修改训练代码直接训练。

---
## 🔮 后续规划
- [ ] Step-DPO支持：每步单独打偏好分，提升长程多步任务效果
- [ ] KTO/IPO/ORPO等其他离线RL算法支持
- [ ] 轨迹收集SDK对接：自动收集真实Agent交互轨迹生成训练数据
- [ ] 在线RL（GRPO/PPO）支持：对接终端/网页沙箱环境实现在线交互训练
- [ ] 奖励模型（RM）训练支持

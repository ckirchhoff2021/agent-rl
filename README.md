# Agent-RL 轻量Agent强化学习训练框架
基于QLoRA+DPO/在线偏好优化的端侧小模型Agent强化学习训练框架，本地单GPU即可运行，支持单步工具调用、多步对话Agent轨迹训练，适配Qwen系列大模型原生对话格式。

---
## 🎯 框架特性
### SFT监督微调模块（当前稳定版本）
- ✅ **轻量高效**：4bit QLoRA量化微调，0.8B模型单卡8GB显存即可运行，训练1epoch仅需10分钟左右
- ✅ **原生多轮对话支持**：适配Qwen系列模型原生对话格式，自动区分user/assistant角色，支持工具调用格式训练
- ✅ **完整微调闭环**：自动数据加载、训练、日志记录、准确率评估、checkpoint保存、模型推理验证全链路打通
- ✅ **训练即所得**：训练完成的LoRA权重可以直接加载用于推理，无需额外合并处理
- ✅ **效果验证工具**：内置准确率测试脚本和推理测试脚本，可直接验证微调后模型效果

### DPO离线偏好训练模块（当前稳定版本）
- ✅ **轻量高效**：4bit QLoRA量化训练，0.8B模型单卡8GB显存即可运行，训练3epoch仅需7分钟左右
- ✅ **原生多轮对话支持**：适配Qwen系列模型原生对话格式，自动区分user/assistant/tool角色，tool返回结果自动mask不计算loss，模型不会学习生成工具返回内容
- ✅ **多步轨迹支持**：支持训练长程多步Agent任务（代码生成&修复、信息搜索总结、文件操作处理等多步交互场景）
- ✅ **完整训练闭环**：自动数据生成、训练、日志记录、loss曲线绘制、checkpoint保存、模型推理验证全链路打通
- ✅ **训练即所得**：训练完成的LoRA权重可以直接加载用于推理，无需额外合并处理

### OPD在线偏好训练模块（开发中）
- ✅ 在线轨迹生成与偏好打分
- ✅ 支持GRPO/PPO等在线RL算法
- ✅ 对接沙箱环境实时代码执行反馈
- ✅ 迭代式训练闭环

### RLHF统一训练框架（rlhf-train，稳定可用）
- ✅ **全流程覆盖**：统一实现SFT、DPO、OPD、GRPO全阶段RLHF训练算法
- ✅ **模块化设计**：配置、数据加载、模型加载、训练逻辑、工具函数完全解耦，易于扩展新算法
- ✅ **内置评估**：支持数学推理DeepMath基准测试，自动评估模型训练后效果
- ✅ **低显存优化**：支持4bit/8bit量化、梯度检查点、梯度累积，单卡24GB显存即可训练7B模型
- ✅ **全链路工具**：内置训练脚本、推理脚本、评估脚本、单元测试、示例配置全链路工具
- ✅ **详细文档**：完整API文档和使用示例，快速上手自定义训练流程

---
## 📁 目录结构
```
agent_rl/
├── sft-train/                # SFT监督微调模块（稳定可用）
│   ├── src/
│   │   ├── data.py           # 数据加载模块：加载SFT训练数据集，适配对话格式
│   │   └── model.py          # 模型加载模块：Qwen模型加载、4bit量化、LoRA配置
│   ├── tests/                # 单元测试目录
│   ├── outputs/              # 训练产物自动保存目录（git忽略）
│   │   ├── checkpoints/      # 训练中间checkpoint
│   │   └── final_lora/       # 最终训练完成的LoRA权重
│   ├── logs/                 # 运行日志目录（git忽略）
│   ├── train.py              # 训练入口脚本
│   ├── test_inference.py     # 推理测试脚本：加载训练好的LoRA权重验证效果
│   └── test_accuracy.py      # 准确率测试脚本：批量测试微调后模型准确率
├── dpo-train/                # DPO离线偏好训练模块（稳定可用）
│   ├── src/
│   │   ├── data.py           # 数据生成模块：自动生成单步工具、多步对话Agent偏好数据集
│   │   ├── model.py          # 模型加载模块：Qwen模型加载、4bit量化、LoRA配置
│   │   └── trainer.py        # 训练器模块：DPO训练、日志回调、loss曲线绘制
│   ├── tests/
│   │   └── test_all.py       # 单元测试：验证数据、模型、训练器模块功能正常
│   ├── outputs/              # 训练产物自动保存目录（git忽略）
│   │   ├── logs/             # JSONL格式训练日志（每步loss/奖励/准确率等指标）
│   │   ├── checkpoints/      # 每个epoch自动保存的中间checkpoint
│   │   ├── curves/           # 训练loss+奖励准确率曲线图
│   │   └── final_lora/       # 最终训练完成的LoRA权重
│   ├── logs/                 # 运行日志目录（git忽略）
│   ├── train.py              # 训练入口脚本
│   ├── test_inference.py     # 推理测试脚本：加载训练好的LoRA权重验证效果
│   ├── export_data.py        # 数据导出脚本：将训练数据导出为JSONL格式
│   └── README.md
├── opd-train/                # OPD在线偏好/在线RL训练模块（开发中）
│   ├── config/
│   │   └── config.py         # 训练配置文件
│   ├── src/
│   │   ├── data_generator.py # 在线轨迹生成与偏好打标
│   │   ├── train.py          # 在线RL训练器（GRPO/PPO）
│   │   └── utils.py          # 工具函数
│   ├── scripts/
│   │   └── run_train.sh      # 训练启动脚本
│   ├── outputs/              # 训练产物目录（git忽略）
│   ├── logs/                 # 运行日志目录（git忽略）
│   └── requirements.txt      # OPD模块额外依赖
├── rlhf-train/               # 统一RLHF训练框架（稳定可用）
│   ├── rlhf_trainer/         # 核心代码目录
│   │   ├── config.py         # 配置管理模块
│   │   ├── data.py           # 数据加载与预处理模块
│   │   ├── grpo.py           # GRPO在线强化学习算法实现
│   │   ├── opd.py            # OPD在线策略蒸馏算法实现
│   │   └── utils.py          # 通用工具函数（模型加载、量化、日志等）
│   ├── configs/              # 训练配置文件目录
│   ├── scripts/              # 训练/评估启动脚本
│   ├── examples/             # 示例配置和使用示例
│   ├── tests/                # 单元测试目录
│   ├── outputs/              # 训练产物目录（git忽略，仅保留.gitkeep）
│   ├── train.py              # 统一训练入口脚本
│   ├── infer.py              # 模型推理脚本
│   ├── evaluate_deepmath.py  # DeepMath数学推理基准评估脚本
│   ├── test_*.py             # 算法单元测试脚本
│   ├── DOCUMENTATION.md      # 完整API文档与使用说明
│   ├── requirements.txt      # 依赖列表
│   └── pyproject.toml        # 项目配置
├── .gitignore                # Git忽略规则
└── README.md
```

---
## 🚀 快速开始
### 环境依赖
- Python 3.10+
- PyTorch 2.0+（建议CUDA 11.8+）
- 核心依赖安装：
```bash
pip install transformers>=4.40.0 peft>=0.10.0 trl>=0.9.0 accelerate bitsandbytes datasets matplotlib
# 在线训练模块额外依赖
pip install -r opd-train/requirements.txt
```

### SFT监督微调流程
#### 1. 准备训练数据
将SFT训练数据整理为JSONL格式，每行一个对话样本，格式参考：
```json
{"messages": [{"role": "user", "content": "用户指令"}, {"role": "assistant", "content": "模型回复"}]}
```
修改`src/data.py`中的数据路径为你的数据集路径。

#### 2. 启动SFT训练
```bash
cd sft-train
python train.py
```
训练完成后LoRA权重自动保存到`outputs/final_lora/`目录。

#### 3. 推理测试
```bash
python test_inference.py
```

#### 4. 准确率测试
```bash
python test_accuracy.py
# 自动批量测试测试集样本，输出准确率指标
```

### DPO离线训练流程
#### 1. 运行单元测试（验证环境正常）
```bash
cd dpo-train
python tests/test_all.py
```
所有测试通过后再启动训练。

#### 2. 启动3epoch DPO训练
```bash
python train.py
```
训练完成后产物自动保存到 `outputs/` 目录下。

#### 3. 推理测试
```bash
python test_inference.py
```

#### 4. 导出训练数据查看
```bash
python export_data.py
# 导出路径：outputs/dpo_train_data.jsonl
```

### OPD在线训练（开发中）
```bash
cd opd-train
bash scripts/run_train.sh
```

### RLHF统一框架使用
```bash
cd rlhf-train
# 安装依赖
pip install -r requirements.txt
# SFT/DPO/OPD/GRPO训练示例参考examples/目录
# 启动训练
python train.py --config configs/your_config.yaml
# 推理测试
python infer.py --model_path outputs/final_model
# DeepMath基准评估
python evaluate_deepmath.py --model_path outputs/final_model
```

---
## ⚙️ 配置说明
所有配置可以直接在对应模块修改：
| 模块 | 配置项 | 默认值 | 说明 |
|------|--------|--------|------|
| SFT | 基础模型路径 | `Qwen/Qwen2.5-0.8B-Instruct` | 可修改为本地Qwen系列模型路径 |
| SFT | 训练epoch | 1 | 可在`train.py`中修改`num_epochs`参数 |
| SFT | batch size | 2 | 可根据显存大小调整，显存不足可以调小或增大`gradient_accumulation_steps` |
| SFT | 最大序列长度 | 2048 | 长对话任务可适当调大，注意显存占用 |
| SFT | LoRA参数 | r=8, alpha=16, dropout=0.05 | 可在`src/model.py`中调整LoRA配置 |
| SFT | 学习率 | 2e-4 | SFT默认学习率，可根据数据集大小调整 |
| DPO | 基础模型路径 | `Qwen/Qwen2.5-0.8B-Instruct` | 可修改为本地Qwen系列模型路径 |
| DPO | 训练样本量 | 256条，75%多步轨迹+25%单步 | 可在`trainer.py`中修改`num_samples`和`multi_step_ratio` |
| DPO | 训练epoch | 3 | 可在`train.py`中修改`num_epochs`参数 |
| DPO | batch size | 2 | 可根据显存大小调整，显存不足可以调小或增大`gradient_accumulation_steps` |
| DPO | 最大序列长度 | 1024 | 长轨迹任务可适当调大，注意显存占用 |
| DPO | DPO beta | 0.1 | DPO KL惩罚系数，默认0.1通用 |
| DPO | LoRA参数 | r=8, alpha=16, dropout=0.05 | 可在`src/model.py`中调整LoRA配置 |
| OPD | 在线迭代轮次 | 5 | 在线训练迭代轮次 |
| OPD | 每轮样本量 | 128条 | 每轮在线生成的轨迹数量 |

---
## 📊 训练效果（默认DPO配置）
| 指标 | 数值 |
|------|------|
| 训练耗时 | ~7分钟（0.8B模型，3epoch，单L4 GPU） |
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
    {"role": "assistant", "content": "<think>我需要搜索相关信息</think>\n<tool_call>search(query=\"2026年北京AI大会时间地点\")</tool_call>"},
    {"role": "tool", "content": "2026世界人工智能大会北京峰会将于2026年9月15日-17日在北京国家会议中心举办"},
    {"role": "assistant", "content": "<final>2026北京AI大会举办时间：2026年9月15-17日，地点：国家会议中心</final>"}
  ],
  "rejected": [
    {"role": "assistant", "content": "<final>找不到相关信息</final>"}
  ]
}
```
可以直接在`src/data.py`中扩展自己的业务场景轨迹数据，不需要修改训练代码直接训练。

---
## 🔀 分支规范
本仓库采用main/dev/merge三分支架构：
| 分支 | 用途 | 权限 |
|------|------|------|
| main | 稳定发布分支，保护分支，仅接受合并请求 | 仅管理员可推送，代码经过完整测试 |
| dev | 开发分支，日常功能开发、bug修复提交到此分支 | 所有开发者可推送 |
| merge | 合并测试分支，用于dev→main合并前的集成测试 | 合并前测试使用 |

合并流程：`dev` → `merge` → `main`，冲突时优先保留来源分支内容。

---
## ⚠️ 注意事项
1. **模型兼容性**：当前版本仅适配Qwen2/Qwen2.5系列Instruct模型，其他模型需要自行修改对话模板适配逻辑
2. **显存优化**：显存不足时可减小batch size、增大`gradient_accumulation_steps`，或关闭`gradient_checkpointing`（不推荐，会增加显存占用）
3. **数据格式**：自定义数据必须严格遵循三角色（user/assistant/tool）格式，tool返回内容不要包含在assistant回复中，否则会导致模型学习生成工具返回结果
4. **训练产物**：所有训练输出（日志、checkpoint、LoRA权重）均已加入gitignore，不会提交到仓库
5. **环境变量**：敏感配置（API密钥、内部地址等）请放在`.env`文件中，`.env.example`仅保留变量名和注释，禁止提交真实敏感信息

---
## 🔮 后续规划
- [ ] Step-DPO支持：每步单独打偏好分，提升长程多步任务效果
- [ ] KTO/IPO/ORPO等其他离线RL算法支持
- [ ] 轨迹收集SDK对接：自动收集真实Agent交互轨迹生成训练数据
- [ ] 在线RL（GRPO/PPO）完善：对接终端/网页沙箱环境实现在线交互训练
- [ ] 奖励模型（RM）训练支持
- [ ] 多模型适配（Llama3、GLM4等开源模型）

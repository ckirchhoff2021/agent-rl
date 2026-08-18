# RLHF Trainer: GRPO & OPD Training Framework

一个完整、可单卡运行的 **GRPO (Group Relative Policy Optimization)** 和 **OPD (Online Policy Distillation)** 强化学习训练框架，专为大语言模型 RLHF 训练设计。

## ✨ 特性

### 核心算法
- **GRPO**：DeepSeek 提出的 Group Relative Policy Optimization，无需 critic/value 网络，训练稳定
- **OPD**：在线策略蒸馏，将教师模型知识蒸馏与 GRPO 强化学习结合，提升训练稳定性和最终效果
  - 支持离线冻结教师（Frozen Teacher）
  - 支持在线 EMA 教师（Online EMA Teacher）
  - 可调节蒸馏损失与 GRPO 损失权重

### 工程特性
- ✅ **单卡可跑**：最小配置仅需 4GB 显存（0.5B模型 + LoRA）
- ✅ **LoRA/QLoRA** 原生支持，支持 4bit/8bit 量化
- ✅ **bf16/fp16** 混合精度训练
- ✅ **梯度累积**、梯度裁剪、余弦学习率调度
- ✅ **TensorBoard** 日志，checkpoint 保存/恢复
- ✅ **内置奖励函数**：准确率、格式、长度、数学推理（可自定义）
- ✅ **KL 散度估计器**：三种主流实现（k1/k2/k3）
- ✅ 组内奖励归一化（per-group whitening）
- ✅ 自动早停、最佳模型保存

---

## 📁 项目结构

```
rlhf_trainer/
├── rlhf_trainer/           # 核心代码库
│   ├── __init__.py         # 模块导出
│   ├── config.py           # 配置类 (GRPOConfig, OPDConfig, ModelConfig, DataConfig)
│   ├── grpo.py             # GRPO 训练器实现
│   ├── opd.py              # OPD 训练器实现 (继承GRPO)
│   ├── data.py             # 数据集、DataLoader、数据预处理
│   └── utils.py            # 奖励函数、KL计算、工具函数
├── configs/
│   ├── grpo_config.yaml    # GRPO 训练配置示例
│   └── opd_config.yaml     # OPD 训练配置示例
├── examples/
│   └── train.jsonl         # 示例训练数据 (50条QA)
├── outputs/                # 训练输出目录 (自动创建)
├── train.py                # 训练主入口
├── infer.py                # 推理脚本
├── test_framework.py       # 框架冒烟测试
├── requirements.txt        # Python依赖
└── README.md               # 本文件
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
cd rlhf_trainer

# 使用 uv (推荐，环境已有)
cd /home/chenxiang.101/agents/envs && uv pip install -r /home/chenxiang.101/agents/outputs/rlhf_trainer/requirements.txt

# 或者使用 pip
pip install -r requirements.txt
```

核心依赖版本要求：
- PyTorch >= 2.1
- Transformers >= 4.45
- PEFT >= 0.10
- Accelerate >= 0.30
- TRL >= 0.11 (参考对比)

### 2. 快速测试（验证框架可运行）

```bash
# 运行冒烟测试（检查所有模块 + 单步前向反向传播）
python test_framework.py

# 仅测试GRPO
python test_framework.py --algorithm grpo

# 跳过模型加载（快速单元测试）
python test_framework.py --skip_slow
```

### 3. 快速训练（使用 dummy 数据 + 小模型）

```bash
# GRPO 快速测试训练 (50条数据，1 epoch，约5-10分钟在单GPU上)
python train.py --config configs/grpo_config.yaml --quick_test

# OPD 快速测试训练
python train.py --config configs/opd_config.yaml --quick_test
```

### 4. 正式训练

准备你的数据为 jsonl 格式，每行一个样本：
```json
{"prompt": "你的问题", "response": "参考答案"}
```

然后修改 config 中的 `train_file` 路径，运行：
```bash
# GRPO训练
python train.py --config configs/grpo_config.yaml

# OPD训练 (需要设置教师模型路径)
python train.py --config configs/opd_config.yaml
```

### 5. 推理

训练完成后，使用训练好的模型推理：
```bash
python infer.py \
  --model_path ./outputs/grpo_qwen0.5b/best_model \
  --prompt "What is 2+2?" \
  --temperature 0.7 \
  --num_samples 3
```

---

## 🧠 算法原理

### GRPO (Group Relative Policy Optimization)

**核心思想**：对每个 prompt 采样 G 个回答，用组内相对排名计算优势函数，无需价值网络。

**算法流程**（每 batch）：

1. **采样**：对 batch 中每个 prompt，从当前策略 πθ 采样 G 个回复 {y1, y2, ..., yG}
2. **评分**：用奖励函数 r(y) 给每个回复打分，得到 {r1, r2, ..., rG}
3. **归一化**：在组内计算相对优势：
   ```
   A_i = (r_i - mean(r)) / (std(r) + ε)
   ```
4. **策略更新**：最大化 clipped surrogate objective：
   ```
   L_policy = -E[ min( ratio * A, clip(ratio, 1-ε, 1+ε) * A ) ]
   ```
   其中 `ratio = πθ_new(y|x) / πθ_old(y|x)`
5. **KL 惩罚**：加入与参考模型（初始模型）的 KL 散度，防止策略崩溃：
   ```
   L_total = L_policy + β * KL(πθ || π_ref)
   ```

**为什么不用 Critic？**
- 去掉了价值网络，大幅减少显存和计算量
- 同 prompt 内 G 个回答的相对对比已经提供了足够的优势信号
- 训练更稳定，超参数更少

---

### OPD (Online Policy Distillation)

**核心思想**：在 GRPO RL 训练中引入教师模型的知识蒸馏，既利用奖励信号探索，又通过教师模型保证输出质量，缓解 RL 训练的不稳定性。

**损失函数**：
```
L_total = (1 - α) * L_GRPO + α * L_distill

L_distill = T² * KL( softmax(z_teacher / T) || softmax(z_student / T) )
```

- `α = distill_weight`：蒸馏权重，0=纯GRPO，1=纯蒸馏
- `T = distill_temperature`：蒸馏温度（通常1-5）
- 支持教师在线更新（EMA学生参数）或离线冻结

**适用场景**：
1. 大模型蒸馏到小模型（大教师 → 小学生）
2. RL训练初期稳定训练（用SFT模型做教师）
3. 自蒸馏提升（自己作为EMA教师）

---

## ⚙️ 配置说明

### 关键超参数

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `learning_rate` | 1e-6 ~ 1e-5 | RL训练学习率比SFT小一个量级 |
| `beta_kl` | 0.02 ~ 0.1 | KL惩罚系数，太小策略漂移快，太大学不到东西 |
| `clip_range` | 0.1 ~ 0.3 | PPO clip 范围，通常0.2 |
| `num_generations (G)` | 4 ~ 16 | 每个prompt采样数，越大优势估计越准但计算越慢 |
| `distill_weight` | 0.2 ~ 0.5 | OPD蒸馏权重，建议RL初期大一些后期衰减 |
| `gradient_accumulation_steps` | 2 ~ 8 | 有效batch大小 = batch_size * G * accum |
| `whiten_rewards` | true | 是否组内归一化奖励，建议开启 |

### 显存参考

| 模型 | LoRA | 量化 | 最小显存 |
|------|------|------|----------|
| Qwen2.5-0.5B | ✓ | bf16 | ~4 GB |
| Qwen2.5-1.5B | ✓ | bf16 | ~8 GB |
| Qwen2.5-7B | ✓ | 4bit | ~12 GB |
| Qwen2.5-7B | ✓ | bf16 | ~24 GB |
| Qwen2.5-14B | ✓ | 4bit | ~24 GB |

---

## 🎯 自定义奖励函数

框架内置了几个奖励函数，你可以轻松添加自定义奖励：

```python
from rlhf_trainer.utils import get_reward_fn

# 自定义奖励函数
def my_reward_fn(completions, references, **kwargs):
    rewards = []
    for comp, ref in zip(completions, references):
        # 你的打分逻辑
        reward = ... # float in [0, 1] typically
        rewards.append(reward)
    return rewards

# 传入trainer
trainer = GRPOTrainer(
    ...
    reward_fn=my_reward_fn,
)
```

多奖励组合：
```python
def combined_reward(completions, references, **kwargs):
    acc_rewards = accuracy_reward(completions, references)
    fmt_rewards = format_reward(completions)
    len_rewards = length_reward(completions)
    # 加权组合
    return [0.7*a + 0.2*f + 0.1*l for a,f,l in zip(acc_rewards, fmt_rewards, len_rewards)]
```

---

## 📊 监控训练

TensorBoard 日志默认保存在 `output_dir/logs/`：

```bash
tensorboard --logdir ./outputs/grpo_qwen0.5b/logs
```

主要监控指标：
- `loss/total`: 总损失
- `loss/policy`: 策略梯度损失
- `loss/kl`: KL散度（应该稳定在小值，比如0.01-0.1）
- `reward/mean`: 平均奖励（应该稳步上升）
- `reward/max`, `reward/min`: 组内最高最低奖励
- `response/avg_length`: 回复平均长度（监控长度崩溃）
- `grad_norm`: 梯度范数（监控梯度爆炸）

**训练正常的标志**：
- ✅ `reward/mean` 逐步上升
- ✅ `loss/kl` 稳定不大幅波动
- ✅ `response/avg_length` 不会崩到很短/很长
- ✅ `grad_norm` 维持在1左右（被裁剪到max_grad_norm）

---

## ❓ 常见问题

### Q: 为什么奖励不上升？
1. 检查学习率是否太小/太大
2. β_kl 是否过大，模型不敢探索
3. num_generations 太小，组内比较信号不足
4. 奖励函数是否合理（打印几个样本看打分）

### Q: 训练不稳定，loss震荡？
1. 降低 learning_rate
2. 增大 beta_kl
3. 增大 gradient_accumulation_steps（用更大的有效batch）
4. 使用OPD，打开蒸馏损失辅助稳定

### Q: 长度崩溃（输出越来越短/只输出eos）
1. 在奖励函数中加入长度惩罚项
2. 增加 KL 系数 beta，不要离 reference 太远
3. 检查 eos token 的奖励是否有异常

### Q: OPD中教师模型和学生模型用同一个？
这叫自蒸馏/EMA蒸馏，教师初始和学生一样，然后通过EMA慢慢更新，有助于稳定RL训练，是常用技巧。

---

## 📚 参考

1. **GRPO** - DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models [arXiv:2402.03300]
2. **PPO** - Proximal Policy Optimization Algorithms [Schulman et al., 2017]
3. **KD** - Distilling the Knowledge in a Neural Network [Hinton et al., 2015]
4. **DAPO** - DAPO: Open-Source LLM RL Training System
5. **TRL** - HuggingFace TRL Library (参考实现对比)

---

## 📝 TODO

- [ ] 支持vLLM加速生成（rollout阶段）
- [ ] 支持多卡DDP训练
- [ ] 集成wandb日志
- [ ] 添加更多内置奖励函数（代码执行、数学验证等）
- [ ] 支持GRPO的ref模型定期刷新（而非固定SFT模型）
- [ ] 添加reward model支持（除了rule-based奖励）

---

## License

MIT
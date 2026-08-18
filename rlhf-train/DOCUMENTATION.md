# GRPO & OPD 训练框架 — 技术文档

> **项目位置**：`/home/chenxiang.101/agents/outputs/rlhf_trainer/`
> **作者**：chenxiang.101
> **测试环境**：NVIDIA L4 (22GB VRAM)，PyTorch 2.7.1，Transformers 4.53.2，PEFT 0.20.0
> **验证状态**：✅ 核心算法逻辑测试通过，✅ GRPO完整训练跑通，✅ OPD前向反向测试通过，✅ 推理输出正确

---

## 目录

1. [背景与动机](#1-背景与动机)
2. [算法原理](#2-算法原理)
   - 2.1 [GRPO — Group Relative Policy Optimization](#21-grpo--group-relative-policy-optimization)
   - 2.2 [OPD — Online Policy Distillation](#22-opd--online-policy-distillation)
   - 2.3 [与PPO/DPO的对比](#23-与ppodpo的对比)
3. [项目架构](#3-项目架构)
4. [核心代码详解](#4-核心代码详解)
   - 4.1 [配置系统 `config.py`](#41-配置系统-configpy)
   - 4.2 [数据管道 `data.py`](#42-数据管道-datapy)
   - 4.3 [工具函数 `utils.py`](#43-工具函数-utilspy)
   - 4.4 [GRPO训练器 `grpo.py`](#44-grpo训练器-grpopy)
   - 4.5 [OPD训练器 `opd.py`](#45-opd训练器-opdpy)
5. [训练流程与数据流](#5-训练流程与数据流)
6. [配置参数详解](#6-配置参数详解)
7. [使用指南](#7-使用指南)
8. [自定义扩展](#8-自定义扩展)
9. [实验记录](#9-实验记录)
10. [已知问题与排错](#10-已知问题与排错)
11. [未来改进方向](#11-未来改进方向)

---

## 1. 背景与动机

### 1.1 为什么需要RLHF？

大语言模型（LLM）在SFT（Supervised Fine-Tuning）阶段通过模仿人类标注的回复来学习，但存在一个根本局限：**SFT只能学习"看起来像好答案"的输出，无法真正学习"什么是好答案"**。

RLHF（Reinforcement Learning from Human Feedback）通过引入奖励信号，让模型通过试错学习优化目标，在数学推理（DeepSeekMath/Qwen-Math）、代码生成（Code Llama）、通用对话（Claude/GPT-4）等场景中带来了显著提升。

### 1.2 为什么选择GRPO？

经典的PPO-based RLHF需要：
- **Critic/Value网络**：额外一个同规模的模型来估计价值函数，显存翻倍
- **Reward Model**：单独训练一个奖励模型
- **复杂的超参调节**：value loss coefficient、KL penalty、GAE lambda等多个超参

**GRPO（Group Relative Policy Optimization）** 由DeepSeek在DeepSeekMath论文中提出，核心洞察是：
> 对同一个prompt采样多个回答，用组内相对表现作为baseline，就不再需要critic网络。

这直接砍掉了RLHF约一半的显存开销，且训练更稳定、超参更少。

### 1.3 为什么加OPD？

纯GRPO/PPO在训练中存在以下问题：
- **初期探索不稳定**：策略随机初始化时奖励信号噪声大
- **输出分布漂移**：可能生成语言不自然的输出（reward hacking）
- **对小模型尤其不友好**：小模型能力有限，RL容易训崩

**OPD（Online Policy Distillation）** 在RL训练过程中引入教师模型的知识蒸馏损失，让学生模型在探索（RL）和模仿（蒸馏）之间取得平衡。

---

## 2. 算法原理

### 2.1 GRPO — Group Relative Policy Optimization

#### 2.1.1 核心思想

对于每个prompt $x$，从当前策略 $\pi_\theta$ 采样 $G$ 个回答 $\{y_1, y_2, \dots, y_G\}$。对每个回答计算奖励 $r_i = R(y_i)$。

**关键洞察**：同一prompt下的 $G$ 个回答互为对照组，不需要额外的critic来估计baseline——用组内均值即可。

#### 2.1.2 优势函数估计

组内奖励的均值和标准差：
$$\mu_r = \frac{1}{G}\sum_{i=1}^G r_i, \quad \sigma_r = \sqrt{\frac{1}{G}\sum_{i=1}^G (r_i - \mu_r)^2 + \epsilon}$$

每个回答的优势（advantage）：
$$A_i = \frac{r_i - \mu_r}{\sigma_r + \epsilon}$$

这就是"Group Relative"的含义——优势是相对于同组其他回答的。好回答 $A_i > 0$，差回答 $A_i < 0$，均值为0。

**与PPO的GAE对比**：
- PPO的GAE：需要critic网络预测 $V(s_t)$，通过多步TD残差计算优势
- GRPO：不需要critic，用同组采样统计量作为baseline，更简单方差更小（当G足够大时）

#### 2.1.3 策略梯度损失

采用PPO的clipped surrogate objective：

$$r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$$

$$L_{policy} = -\mathbb{E}\left[\min\left(r_t(\theta)A_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)A_t\right)\right]$$

#### 2.1.4 KL惩罚

为防止策略离参考模型（通常是SFT模型）太远，添加KL散度惩罚：

$$L_{KL} = \beta \cdot \mathbb{E}_{t}\left[D_{KL}(\pi_\theta(\cdot|s_t) \| \pi_{ref}(\cdot|s_t))\right]$$

支持三种KL估计器：

| 估计器 | 公式 | 特点 |
|--------|------|------|
| `k1` | $e^{\log r} - \log r - 1$ | k1估计器，低偏差低方差，**推荐** |
| `k2` | $(\log r)^2 / 2$ | 二次近似，在$\log r \approx 0$时准确 |
| `k3` | $e^{\log r}\log r - \log r$ | 无偏估计器，方差更大 |

其中 $\log r = \log \pi_\theta - \log \pi_{ref}$ 是逐token的log概率差。

#### 2.1.5 总损失

$$L_{GRPO} = L_{policy} + \beta \cdot L_{KL}$$

注意：**没有value loss**，也**不需要reward model的梯度**（奖励在生成后就固定了）。

---

### 2.2 OPD — Online Policy Distillation

#### 2.2.1 核心思想

在GRPO训练的同时，引入教师模型提供soft label指导：

$$L_{OPD} = (1-\alpha) \cdot L_{GRPO} + \alpha \cdot T^2 \cdot D_{KL}(p_T \| q_\theta)$$

其中：
- $\alpha$ = `distill_weight`，控制蒸馏强度
- $T$ = `distill_temperature`，温度参数
- $p_T = \text{softmax}(z_T / T)$ 是教师的soft label
- $q_\theta = \text{softmax}(z_\theta / T)$ 是学生的预测

$T^2$ 系数是Hinton知识蒸馏的标准做法——温度放大了soft label的信息熵，$T^2$ 保证梯度量级与硬标签训练一致。

#### 2.2.2 两种教师模式

**模式1：离线冻结教师（teacher_offpolicy=True）**
- 教师模型加载后完全冻结，参数不更新
- 适用于：大模型 → 小模型蒸馏（如1.5B教0.5B）
- 显存开销：额外一份教师模型（可用QLoRA或4bit量化）

**模式2：在线EMA教师（teacher_offpolicy=False）**
- 教师初始与学生相同，训练中通过EMA更新：$\theta_T \leftarrow \tau \theta_T + (1-\tau)\theta_\theta$
- 相当于学生的"延迟版本"，提供更稳定的训练目标
- 适用于：自蒸馏提升，不需要额外大模型
- 显存开销：一份额外的模型参数拷贝（可与学生共享结构）

#### 2.2.3 为什么有效？

1. **早期训练信号**：RL奖励信号在训练初期很嘈杂（模型什么都不会），蒸馏信号一开始就有意义
2. **语言质量保持**：教师模型防止学生为了奖励牺牲语言流畅性
3. **探索-利用平衡**：GRPO鼓励探索高reward方向，蒸馏锚定在已知的高质量区域
4. **隐式熵正则化**：soft labels比one-hot labels携带更多信息，相当于更温和的监督

---

### 2.3 与PPO/DPO的对比

| 维度 | PPO | DPO | GRPO | OPD |
|------|-----|-----|------|-----|
| 需要Critic网络 | ✅ 是 | ❌ 否 | ❌ 否 | ❌ 否 |
| 需要Reward Model | ✅ 是 | ❌ 否（偏好数据）| ⚠️ 可rule-based | ⚠️ 可rule-based |
| 需要参考模型前向 | ✅ 是 | ✅ 是 | ✅ 是 | ✅ 是 |
| 训练时生成采样 | ✅ 是 | ❌ 否（离线）| ✅ 是 | ✅ 是 |
| 显存开销（同模型）| ~4x | ~2x | ~2x | ~3x |
| 训练稳定性 | 中等（调参难）| 高（离线）| 较高 | **高** |
| 支持在线探索 | ✅ | ❌ | ✅ | ✅ |
| 支持教师蒸馏 | ❌ | ❌ | ❌ | ✅ |
| 实现复杂度 | 高 | 低 | 中等 | 中等 |

---

## 3. 项目架构

```
rlhf_trainer/
│
├── rlhf_trainer/                    # 核心Python包
│   ├── __init__.py                  # 包入口，导出所有公开API
│   ├── config.py                    # 配置数据类（ModelConfig/DataConfig/GRPOConfig/OPDConfig）
│   ├── data.py                      # 数据集、DataLoader、collator
│   ├── utils.py                     # 奖励函数、KL计算、日志工具
│   ├── grpo.py                      # GRPO训练器（核心算法）
│   └── opd.py                       # OPD训练器（继承GRPO，添加蒸馏）
│
├── configs/
│   ├── grpo_config.yaml             # GRPO训练配置示例
│   └── opd_config.yaml              # OPD训练配置示例
│
├── examples/
│   └── train.jsonl                  # 示例训练数据（50条QA）
│
├── outputs/                         # 训练输出（自动创建）
│   └── grpo_qwen0.5b/
│       ├── best_model/              # 最佳reward的checkpoint
│       ├── final_model/             # 训练结束的checkpoint
│       └── logs/                    # TensorBoard日志
│
├── train.py                         # 训练主入口脚本
├── infer.py                         # 推理脚本
├── test_logic.py                    # 核心算法单元测试（无需模型）
├── test_grpo_step.py                # GRPO单步集成测试
├── test_opd_step.py                 # OPD单步集成测试
├── test_framework.py                # 完整冒烟测试
│
├── requirements.txt                 # Python依赖
├── pyproject.toml                   # 项目元数据
└── README.md / DOCUMENTATION.md     # 文档
```

### 3.1 类继承关系

```
GRPOTrainer
├── 负责：模型加载（LoRA/量化）、优化器、生成、GRPO loss计算、训练循环、checkpoint
├── 核心方法：
│   ├── _load_model()                # 加载模型，支持LoRA/4bit/8bit/bf16/flash-attn
│   ├── _generate_responses()        # 每步采样G个回答
│   ├── _compute_logprobs()          # 计算per-token log概率
│   ├── _compute_rewards()           # 调用奖励函数打分
│   ├── _compute_grpo_loss()         # GRPO总loss（policy + KL）
│   ├── train()                      # 主训练循环
│   ├── evaluate()                   # 评估循环
│   ├── save_checkpoint()            # 保存LoRA权重+训练状态
│   └── load_checkpoint()            # 从checkpoint恢复
│
└── OPDTrainer(GRPOTrainer)          # 继承GRPO，扩展蒸馏能力
    ├── 新增：教师模型加载、蒸馏loss计算、EMA教师更新
    └── 重写：
        ├── _load_teacher_model()    # 加载教师模型（冻结/EMA）
        ├── _compute_distill_loss()  # KL蒸馏损失（温度缩放）
        ├── _compute_opd_loss()      # OPD总loss = w_grpo*GRPO + w_distill*distill
        ├── _update_teacher_ema()    # EMA更新在线教师
        └── train()                  # 训练循环（增加EMA更新）
```

---

## 4. 核心代码详解

### 4.1 配置系统 `config.py`

使用Python `@dataclass` 实现类型安全的配置，支持从YAML文件加载。

#### 4.1.1 ModelConfig

```python
@dataclass
class ModelConfig:
    model_name_or_path: str              # 学生模型路径（HF ID或本地路径）
    teacher_model_name_or_path: str      # 教师模型路径（仅OPD需要）
    tokenizer_name: str                  # tokenizer路径（默认同model）
    trust_remote_code: bool = True       # 是否信任模型自定义代码
    use_lora: bool = True                # 是否使用LoRA
    lora_r: int = 16                     # LoRA秩
    lora_alpha: int = 32                 # LoRA alpha缩放
    lora_dropout: float = 0.05           # LoRA dropout
    lora_target_modules: List[str]       # LoRA目标模块（默认q/v/k/o_proj）
    load_in_4bit: bool = False           # 4bit量化（QLoRA）
    load_in_8bit: bool = False           # 8bit量化
    bf16: bool = True                    # bfloat16精度（推荐，A100/L4/H100）
    fp16: bool = False                   # float16精度
    use_flash_attention: bool = True     # Flash Attention 2加速
    cache_dir: str = None                # HF模型缓存目录
```

#### 4.1.2 DataConfig

```python
@dataclass
class DataConfig:
    dataset_name_or_path: str = "json"   # 数据集格式（json/jsonl）
    train_file: str = None               # 训练数据路径
    eval_file: str = None                # 评估数据路径
    system_prompt: str = None            # 系统提示词
    prompt_template: str                 # prompt模板
    max_prompt_length: int = 512         # prompt最大token数
    max_response_length: int = 1024      # 生成最大token数
    max_sequence_length: int = 1536      # 序列总长度上限
    per_device_train_batch_size: int = 2 # 每GPU batch size
    per_device_eval_batch_size: int = 4
    num_generations: int = 4             # G: 每个prompt采样数
```

#### 4.1.3 GRPOConfig / OPDConfig

```python
@dataclass
class TrainingConfig:                     # 基础训练配置
    output_dir: str = "./outputs/..."
    num_epochs: int = 3
    learning_rate: float = 5e-7           # RL学习率通常比SFT小1-2个量级
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0            # 梯度裁剪
    gradient_accumulation_steps: int = 4
    beta_kl: float = 0.04                 # KL惩罚系数
    clip_range: float = 0.2               # PPO clip epsilon
    whiten_rewards: bool = True           # 组内奖励白化
    kl_estimator: str = "k1"              # KL估计器
    reward_fn: str = "accuracy"           # 奖励函数名

@dataclass
class OPDConfig(TrainingConfig):
    distill_weight: float = 0.5           # 蒸馏损失权重 (0=纯GRPO, 1=纯蒸馏)
    distill_temperature: float = 2.0      # 蒸馏温度
    teacher_offpolicy: bool = False       # True=冻结教师, False=EMA在线更新
    use_grpo_loss: bool = True            # 是否混合GRPO loss
```

---

### 4.2 数据管道 `data.py`

#### 4.2.1 RLHFDataset

```python
class RLHFDataset(Dataset):
```

**数据格式**（JSONL）：每行一个JSON对象，包含 `prompt` 和 `response` 字段。

```json
{"prompt": "What is 2 + 2?", "response": "4"}
{"prompt": "What is the capital of France?", "response": "Paris"}
```

`__getitem__` 返回：
- `prompt_input_ids`: tokenized prompt，不padding（动态padding在collator中）
- `prompt_attention_mask`: attention mask
- `prompt`: 原始prompt文本
- `reference`: 参考答案文本
- `raw`: 原始数据字典（可包含额外字段供自定义reward使用）

#### 4.2.2 PromptCollator

自定义collate function实现**左侧动态padding**（生成任务的标准做法，避免右侧padding影响自回归）：

```python
def __call__(self, features):
    # 找到batch中最长prompt长度
    max_prompt_len = max(len(f["prompt_input_ids"]) for f in features)
    # 左侧padding（pad_token在左，真实内容在右）
    for f in features:
        pad_len = max_prompt_len - len(f["prompt_input_ids"])
        prompt_input_ids.append(
            [self.pad_token_id] * pad_len + f["prompt_input_ids"]
        )
```

> **为什么左侧padding？** Causal LM生成时总是从右向左扩展。如果右侧padding，模型需要先"穿过"所有真实token才能遇到pad token，影响注意力计算。左侧padding确保生成位置始终在序列最右端。

#### 4.2.3 create_dataloader()

工厂函数，创建DataLoader：
- `batch_size`: 来自data_config
- `shuffle=True`: 训练时打乱
- `pin_memory=True`: 加速GPU传输
- `num_workers=0`: 数据集较小时无需多进程

#### 4.2.4 save_dummy_data() / generate_dummy_data()

工具函数，生成简单的QA测试数据用于快速验证框架是否正常运行。

---

### 4.3 工具函数 `utils.py`

#### 4.3.1 奖励函数

所有奖励函数签名统一为：
```python
def reward_fn(completions: List[str], references: List[str], **kwargs) -> List[float]
```

**内置奖励函数**：

| 函数名 | 逻辑 | 返回值范围 |
|--------|------|-----------|
| `accuracy` | 精确匹配(1.0) / 包含(0.5) / 不匹配(0.0)，大小写不敏感 | [0, 1] |
| `format` | 正则匹配（默认`<answer>...</answer>`），有开标签给0.3 | [0, 1] |
| `length` | 以target_length为中心的高斯奖励，空回复给-1.0 | [-1, 1] |
| `math` | 从`\boxed{...}`中提取答案（用于数学推理） | [0, 1] |
| `cosine` | 基于词重叠的Jaccard相似度（文本相似度近似） | [0, 1] |

**设计原则**：
- 奖励值尽量归一化到 [0, 1] 或 [-1, 1]
- 避免奖励值跨度过大（如100 vs 0.001）导致梯度不稳定
- 多个奖励可以加权组合

#### 4.3.2 compute_kl_divergence()

```python
def compute_kl_divergence(logprobs_policy, logprobs_ref, estimator="k1"):
```

输入是逐token的log概率张量 `(batch, seq_len)`，输出同样形状的逐token KL值。三种估计器见 [2.1.4节](#214-kl惩罚)。

#### 4.3.3 whiten()

```python
def whiten(values, eps=1e-8):
    values = (values - values.mean()) / (values.std() + eps)
```

标准化为零均值单位方差。在GRPO中，这个操作在**每个prompt组内**进行（不是整个batch），这是"Group Relative"的关键。

#### 4.3.4 其他工具

- `set_seed()`: 设置random/numpy/torch/cuda所有随机种子，保证可复现
- `AverageMeter`: 滑动平均计数器，用于记录训练metrics
- `top_p_sample()`: nucleus sampling（当前版本直接使用model.generate）
- `EarlyStopping`: 早停回调（预留接口）

---

### 4.4 GRPO训练器 `grpo.py`

这是框架的核心，约400行代码。

#### 4.4.1 初始化流程 `__init__`

```
1. set_seed()                    # 设置随机种子
2. 选择device (cuda/cpu)
3. 加载tokenizer（左侧padding，设置pad_token=eos_token）
4. _load_model() 加载policy模型
   ├─ 设置dtype（bf16优先）
   ├─ 量化配置（4bit/8bit bnb）
   ├─ Flash Attention配置
   ├─ 加载AutoModelForCausalLM
   └─ 如use_lora=True，添加LoRA adapter并打印可训练参数量
5. _load_model() 加载ref模型（同样结构，frozen，requires_grad=False）
6. 设置reward_fn
7. 创建AdamW优化器（只优化requires_grad=True的参数）
8. 初始化SummaryWriter（TensorBoard）
```

**关键设计**：reference model和policy model**共享相同的初始化权重**（SFT模型），但ref模型完全frozen不参与梯度更新。这就是为什么训练刚开始时ratio=1、KL=0、loss=0是正常现象——两个模型完全一样。

#### 4.4.2 损失计算 `_compute_grpo_loss()`

这是GRPO算法的核心实现，每一步的计算流程：

```
输入：batch = {prompt_input_ids, prompt_attention_mask, references, ...}

Step 1: 采样（rollout）
  ├─ 将每个prompt重复num_generations次 → (B*G, prompt_len)
  ├─ model.generate() 生成响应 → (B*G, total_seq_len)
  └─ 返回完整序列和attention_mask

Step 2: 计算奖励
  ├─ 从生成序列中decode出response文本
  ├─ 调用reward_fn(completions, references) → 每个response一个标量奖励
  └─ rewards_scalar: (B*G,)

Step 3: 计算组内优势
  ├─ 将rewards reshape为(B, G)
  ├─ 如果whiten_rewards=True：
  │   A_i = (r_i - mean(r)) / (std(r) + eps)
  └─ 否则：
      A_i = r_i - mean(r)
  └─ advantages: (B*G,)  （flatten后）

Step 4: 计算old log probs（下policy和ref）
  ├─ with torch.no_grad():
  ├─   old_logprobs = 对生成序列，取policy模型的per-token logprob
  └─   ref_logprobs = 对生成序列，取ref模型的per-token logprob

Step 5: 计算new log probs（当前policy，带梯度）
  ├─ outputs = model(sequences)  # 这里会构建计算图
  └─ new_logprobs = per-token logprob of taken tokens

Step 6: Policy Loss（clipped surrogate）
  ├─ ratio = exp(new_logprobs - old_logprobs)
  ├─ surr1 = ratio * A.unsqueeze(1)       # per-token
  ├─ surr2 = clip(ratio, 1-ε, 1+ε) * A
  ├─ policy_loss_per_token = -min(surr1, surr2)
  └─ policy_loss = 对response token求平均

Step 7: KL Penalty
  ├─ kl_per_token = compute_kl_divergence(new_logprobs, ref_logprobs)
  └─ kl_loss = 对response token求平均

Step 8: 总损失
  └─ total_loss = policy_loss + beta_kl * kl_loss

返回：total_loss, metrics_dict, completions
```

#### 4.4.3 关键实现细节

**Per-token loss masking**：
```python
response_mask = torch.zeros_like(sequences[:, 1:], dtype=torch.bool)
for i in range(batch_size_G):
    prompt_len = prompt_lengths[i].item()
    response_mask[i, prompt_len-1:] = True
response_mask = response_mask & (attention_mask[:, 1:] == 1)
```
只对response部分的token计算loss，prompt部分mask掉。

**为什么old_logprobs要no_grad？**
old_logprobs是策略更新前的概率，作为importance ratio的分母，它应该是常数。如果不detach，梯度会错误地流向它。

**为什么ref_logprobs也要no_grad？**
ref模型是frozen的，永远不更新，自然不需要梯度。

#### 4.4.4 训练循环 `train()`

```
for epoch in range(num_epochs):
    for step, batch in enumerate(dataloader):
        loss, metrics, completions = _compute_grpo_loss(batch)
        loss = loss / gradient_accumulation_steps
        loss.backward()
        
        if (step+1) % grad_accum_steps == 0:
            grad_norm = clip_grad_norm_(params, max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            global_step += 1
            
            # 日志
            if global_step % logging_steps == 0:
                writer.add_scalar(...)
            
            # 保存
            if global_step % save_steps == 0:
                save_checkpoint(f"checkpoint-{global_step}")
    
    # 每epoch结束
    if avg_reward > best_reward:
        save_checkpoint("best_model")
    if eval_dataloader:
        evaluate()

save_checkpoint("final_model")
```

#### 4.4.5 Checkpoint格式

使用LoRA时只保存adapter权重（很小，通常几MB）：
```
best_model/
├── adapter_config.json      # LoRA配置（r, alpha, target_modules等）
├── adapter_model.safetensors # LoRA权重
├── README.md
└── trainer_state.pt         # 训练状态（global_step, best_reward, optimizer state）
```

不使用LoRA时保存完整模型权重。

---

### 4.5 OPD训练器 `opd.py`

OPD继承GRPO，复用了所有基础设施（模型加载、优化器、数据加载、checkpoint），只添加了蒸馏相关的逻辑。

#### 4.5.1 额外初始化

- 加载教师模型（与学生模型独立，可以是不同大小）
- 教师模型始终frozen（eval模式，requires_grad=False）
- 打印OPD专属配置

#### 4.5.2 蒸馏损失 `_compute_distill_loss()`

```python
# 温度缩放
student_log_probs = F.log_softmax(student_logits / T, dim=-1)
teacher_probs = F.softmax(teacher_logits / T, dim=-1)

# KL(teacher || student) = sum(p_T * (log p_T - log q))
# PyTorch的kl_div计算的是 sum(p * (log p - log q))，但第一个参数是log q
kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(-1)
kl = kl * (T ** 2)  # 温度缩放补偿

# 只对response部分取平均
distill_loss = (kl * response_mask).sum() / response_mask.sum()
```

> **注意方向**：$D_{KL}(P_{teacher} \| Q_{student})$ 衡量的是"用Q近似P时的信息损失"，反向KL会导致mode-covering行为，这在蒸馏中是合理的——我们希望学生覆盖教师的所有模式。

#### 4.5.3 OPD总损失 `_compute_opd_loss()`

流程与GRPO类似，但在forward时保留了student的完整logits（不仅仅是gathered logprob），用于计算蒸馏损失：

```
Step 1-4: 与GRPO完全相同（采样、奖励、优势、old/ref logprobs）

Step 5: Student forward（保留全部logits）
  └─ student_logits: (B*G, S, V)  # 整个词表的logits

Step 6: GRPO loss部分（可选）
  └─ 如果use_grpo_loss=True，计算与GRPO相同的policy+KL loss

Step 7: Teacher forward（no_grad）
  └─ teacher_logits: (B*G, S, V)

Step 8: Distillation loss
  └─ distill_loss = _compute_distill_loss(student_logits, teacher_logits, mask, T)

Step 9: 加权组合
  └─ total_loss = (1-α)*grpo_loss + α*distill_loss
```

#### 4.5.4 在线EMA教师更新 `_update_teacher_ema()`

当`teacher_offpolicy=False`时，每隔`teacher_update_steps`步（默认100），用学生参数的EMA更新教师：

```python
with torch.no_grad():
    for teacher_p, student_p in zip(teacher.parameters(), model.parameters()):
        teacher_p.data.mul_(0.99).add_(student_p.data, alpha=0.01)
```

EMA decay默认0.99，意味着教师参数是学生参数的"延迟平滑版本"，比学生更稳定，能提供更一致的蒸馏信号。

---

## 5. 训练流程与数据流

```
┌─────────────────────────────────────────────────────────────────┐
│                        训练准备阶段                              │
├─────────────────────────────────────────────────────────────────┤
│  1. 解析YAML配置 → ModelConfig + DataConfig + TrainConfig       │
│  2. 加载tokenizer（左padding, pad=eos）                          │
│  3. 加载Policy模型 + LoRA adapter                               │
│  4. 加载Reference模型（frozen，与policy相同初始化）              │
│  5. [OPD] 加载Teacher模型（frozen/EMA）                         │
│  6. 创建Optimizer（AdamW，仅LoRA参数）                          │
│  7. 创建LR Scheduler（cosine + warmup）                         │
│  8. 加载训练数据 → RLHFDataset → DataLoader                     │
│  9. 创建TensorBoard logger                                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     每步训练（前向+反向）                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Prompt batch (B prompts)                                        │
│       │                                                         │
│       ▼                                                         │
│  ┌──────────────────┐                                           │
│  │  Repeat G times  │ → (B*G) prompts                           │
│  └────────┬─────────┘                                           │
│           ▼                                                     │
│  ┌──────────────────┐                                           │
│  │  model.generate  │ → (B*G) completions（no_grad）            │
│  └────────┬─────────┘                                           │
│           ▼                                                     │
│  ┌──────────────────┐                                           │
│  │   Reward Fn      │ → (B*G) 标量奖励                          │
│  │ (rule-based或    │    奖励在CPU上decode后计算，不参与梯度     │
│  │  自定义)         │                                           │
│  └────────┬─────────┘                                           │
│           ▼                                                     │
│  ┌──────────────────┐                                           │
│  │ Group Normalize  │ → (B*G) 优势值（零均值单位方差）          │
│  └────────┬─────────┘                                           │
│           │              ┌───────────────────────┐              │
│           ▼              │ [OPD] Teacher forward  │              │
│  ┌──────────────────┐    │ → teacher_logits       │              │
│  │ Old/Ref forward  │    │ (no_grad)              │              │
│  │ (no_grad)        │    └──────────┬────────────┘              │
│  │ → old_logprobs   │               │                           │
│  │ → ref_logprobs   │               ▼                           │
│  └────────┬─────────┘    ┌───────────────────────┐              │
│           │              │ Student forward (grad) │              │
│           ▼              │ → new_logprobs         │              │
│  ┌──────────────────┐    │ → student_logits       │              │
│  │ Student forward  │    └──────────┬────────────┘              │
│  │ (with grad)      │               │                           │
│  │ → new_logprobs   │               ▼                           │
│  │ → student_logits │    ┌───────────────────────┐              │
│  └────────┬─────────┘    │  Loss Computation      │              │
│           │              │                         │              │
│           └─────────────►│ policy_loss (clipped)  │              │
│                          │ + β*kl_loss            │              │
│                          │ [+α*distill_loss]      │              │
│                          │ → total_loss           │              │
│                          └──────────┬────────────┘              │
│                                     │                           │
│                                     ▼                           │
│                          loss.backward()                        │
│                          grad_clip()                             │
│                          optimizer.step()                        │
│                          lr_scheduler.step()                    │
│                          [OPD] teacher EMA update               │
│                                     │                           │
│                                     ▼                           │
│                          记录metrics → TensorBoard              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                        定期执行                                  │
├─────────────────────────────────────────────────────────────────┤
│  • 每N步：save_checkpoint()                                     │
│  • 每epoch末：evaluate()计算验证reward                          │
│  • 如果eval_reward > best_reward：保存best_model                │
│  • 训练结束：save final_model                                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 6. 配置参数详解

### 6.1 推荐超参数设置

| 场景 | model | G | lr | beta_kl | bs | grad_accum | 显存 |
|------|-------|---|----|---------|----|-----------|------|
| 快速测试 | Qwen2.5-0.5B | 2 | 1e-5 | 0.04 | 1 | 2 | ~3GB |
| 小模型RL | Qwen2.5-0.5/1.5B | 4 | 5e-7~1e-6 | 0.04 | 2 | 4 | ~4-8GB |
| 中等模型 | Qwen2.5-7B (LoRA+4bit) | 4 | 1e-6~3e-6 | 0.05 | 1 | 8 | ~12-16GB |
| 大模型 | Qwen2.5-14B (LoRA+4bit) | 4 | 5e-7 | 0.05 | 1 | 16 | ~20-24GB |
| 蒸馏OPD | 7B→1.5B | 4 | 1e-6 | 0.04 | 2 | 4 | ~16GB（两份模型）|

### 6.2 参数调优指南

#### 学习率 (learning_rate)
- **过大**（>1e-5）：策略变化太快，KL迅速增大，reward可能先升后崩
- **过小**（<1e-7）：训练极慢，几乎不学习
- **建议**：从5e-7开始，如果reward不动，加至1e-6；如果KL暴涨，降到1e-7
- RL训练通常比SFT学习率小1-2个数量级

#### KL系数 (beta_kl)
- **过大**（>0.2）：模型被ref模型锚定，不敢探索，reward不上升
- **过小**（<0.01）：策略漂移严重，语言质量下降，可能reward hacking
- **建议**：0.04是好起点。观察训练中KL值：
  - 稳定在0.01-0.1：正常
  - 持续增长>0.5：beta太小，需要调大
  - 始终接近0：beta太大或lr太小

#### Group size (num_generations, G)
- **G=2**：最快，优势估计噪声大，适合快速验证
- **G=4**：默认，速度和质量的平衡
- **G=8~16**：优势估计更准确，但显存和计算量线性增长
- 注意：有效batch size = per_device_batch_size * G * grad_accum_steps
- 对reward噪声大的任务（如数学推理）建议用更大的G

#### Clip range (clip_range)
- 默认0.2是PPO/GRPO的标准值，一般不需要调
- 训练后期策略更新很小时可以适当缩小（如0.1）

#### OPD蒸馏权重 (distill_weight)
- **0.0**：纯GRPO（相当于GRPOTrainer）
- **0.2~0.3**：以RL为主，蒸馏作为正则化，推荐起步值
- **0.5**：平衡探索和稳定性，训练初期推荐
- **0.7~0.8**：以蒸馏为主，少量RL信号微调
- **1.0**：纯蒸馏（相当于在教师数据上做SFT，无RL信号）
- **建议**：训练初期用较大值（0.5）稳定训练，后期逐渐减小到0.2让RL信号主导

#### LoRA秩 (lora_r)
- **r=4-8**：极小显存，适合快速验证
- **r=16**：默认，平衡参数量和表达能力
- **r=32-64**：更多可训练参数，显存增加，适合有大量RL数据时

---

## 7. 使用指南

### 7.1 安装依赖

```bash
cd /home/chenxiang.101/agents/envs
source .venv/bin/activate
# 依赖已安装：torch, transformers, peft, accelerate, datasets, tensorboard, pyyaml, tqdm
# 如需安装：
pip install peft datasets pyyaml tensorboard -i https://bytedpypi.byted.org/simple/
```

### 7.2 快速开始（dummy数据验证）

```bash
cd /home/chenxiang.101/agents/outputs/rlhf_trainer
source /home/chenxiang.101/agents/envs/.venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com  # 国内镜像

# 跑逻辑单元测试（秒级，不需要GPU）
python test_logic.py

# 跑GRPO单步测试（模型加载+前向反向，~30秒）
python test_grpo_step.py

# 跑OPD单步测试
python test_opd_step.py

# 完整快速训练（自动生成50条dummy数据，1 epoch）
python train.py --config configs/grpo_config.yaml --quick_test
```

### 7.3 准备训练数据

将你的数据整理为JSONL格式，每行一个JSON对象：

```jsonl
{"prompt": "问题1", "response": "参考答案1"}
{"prompt": "问题2", "response": "参考答案2"}
```

如果需要更复杂的数据格式（如多轮对话、额外metadata），可以修改`RLHFDataset._format_prompt()`方法，或在自定义奖励函数中通过`batch["raw"]`访问原始字段。

### 7.4 修改配置

复制一份配置文件进行修改：
```bash
cp configs/grpo_config.yaml configs/my_experiment.yaml
```

重点修改：
- `model.model_name_or_path`: 你的模型路径
- `data.train_file`: 你的数据路径
- `training.output_dir`: 输出目录
- `training.reward_fn`: 奖励函数（内置或自定义）
- 超参数参考上一节

### 7.5 开始训练

```bash
# GRPO训练
python train.py --config configs/my_experiment.yaml

# OPD蒸馏训练（需要指定teacher_model）
python train.py --config configs/opd_config.yaml
```

### 7.6 监控训练

```bash
tensorboard --logdir ./outputs/grpo_qwen0.5b/logs
```

浏览器打开 `http://localhost:6006` 查看：
- `loss/total`, `loss/policy`, `loss/kl`, `loss/distill`: 各项损失
- `reward/mean`, `reward/max`, `reward/min`: 奖励变化
- `response/avg_length`: 回复平均长度（长度崩溃监控）
- `lr`, `grad_norm`: 学习率和梯度范数

### 7.7 推理

```bash
# LoRA模式（推荐，保存的是adapter）
HF_HUB_OFFLINE=1 python infer.py \
  --model_path ./outputs/grpo_qwen0.5b/best_model \
  --prompt "What is 2 + 2?" \
  --temperature 0.7 \
  --num_samples 3

# 完整模型模式
python infer.py \
  --model_path ./outputs/grpo_qwen0.5b/final_model \
  --prompt "Explain quantum computing in simple terms." \
  --max_new_tokens 512
```

---

## 8. 自定义扩展

### 8.1 自定义奖励函数

最简单的扩展方式是传入自定义reward函数：

```python
from rlhf_trainer import GRPOTrainer, GRPOConfig, ModelConfig, DataConfig

def my_reward_fn(completions, references, **kwargs):
    """
    Args:
        completions: List[str], 模型生成的回复
        references: List[str], 参考答案
        **kwargs: 包含prompts（问题）、raw（原始数据）等额外信息
    Returns:
        List[float], 每个回复的奖励分数
    """
    rewards = []
    for comp, ref, prompt in zip(completions, references, kwargs.get("prompts", [])):
        # 你的打分逻辑
        score = 0.0
        # 1. 答案正确性
        if ref.strip().lower() in comp.strip().lower():
            score += 0.5
        # 2. 格式要求（必须有<answer>标签）
        if "<answer>" in comp and "</answer>" in comp:
            score += 0.2
        # 3. 长度适中（不短于10字，不长于500字）
        if 10 < len(comp) < 500:
            score += 0.1
        # 4. 不包含拒绝回答的话术
        if any(bad in comp.lower() for bad in ["i can't", "i cannot", "i'm sorry"]):
            score -= 0.3
        rewards.append(max(score, 0.0))
    return rewards

# 传入trainer
trainer = GRPOTrainer(
    model_config=model_config,
    data_config=data_config,
    train_config=train_config,
    reward_fn=my_reward_fn,  # 自定义reward
    train_dataloader=dataloader,
)
```

### 8.2 数学推理奖励（提取box答案）

对于GSM8K/MATH等数学数据集，通常要求模型把最终答案放在`\boxed{...}`中：

```python
import re
def math_reward(completions, references, **kwargs):
    rewards = []
    for comp, ref in zip(completions, references):
        # 提取\boxed{...}中的答案
        match = re.search(r"\\boxed\{([^}]+)\}", comp)
        if not match:
            rewards.append(0.0)  # 没有按格式输出
            continue
        extracted = match.group(1).strip().replace(",", "")
        ref_clean = ref.strip().replace(",", "")
        # 数值比较
        try:
            if abs(float(extracted) - float(ref_clean)) < 1e-6:
                rewards.append(1.0)
            else:
                rewards.append(0.1)  # 有格式但答案错，给点分鼓励格式
        except ValueError:
            rewards.append(1.0 if extracted == ref_clean else 0.0)
    return rewards
```

### 8.3 代码执行奖励（实际运行代码）

对于代码生成任务，可以执行代码检查结果：

```python
import subprocess
import tempfile

def code_reward(completions, references, **kwargs):
    rewards = []
    for comp, test_cases in zip(completions, kwargs["raw"]):
        # 提取代码块
        code_match = re.search(r"```python\n(.*?)```", comp, re.DOTALL)
        if not code_match:
            rewards.append(0.0)
            continue
        code = code_match.group(1)
        
        # 写入临时文件并执行
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                f.flush()
                result = subprocess.run(
                    ["python", f.name], capture_output=True, text=True, timeout=10
                )
                if result.returncode == 0 and result.stdout.strip() == test_cases.get("expected", ""):
                    rewards.append(1.0)
                elif result.returncode == 0:
                    rewards.append(0.3)  # 能跑但结果不对
                else:
                    rewards.append(0.0)  # 运行报错
        except Exception:
            rewards.append(0.0)
    return rewards
```

### 8.4 自定义Prompt模板

如果你的模型不是Qwen的chatml格式，修改`prompt_template`：

```yaml
# Qwen格式
prompt_template: "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

# Llama 3格式
prompt_template: "<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

# ChatML（通用）
prompt_template: "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

# Alpaca格式
prompt_template: "### Instruction:\n{prompt}\n\n### Response:\n"
```

### 8.5 使用vLLM加速生成（TODO）

当前使用HuggingFace generate进行rollout，对于7B+模型可以换成vLLM加速3-5倍。框架预留了扩展空间——只需替换`_generate_responses()`方法。

---

## 9. 实验记录

### 9.1 验证实验（2026-08-18）

**配置**：Qwen2.5-0.5B-Instruct + LoRA(r=4, alpha=8) + GRPO

| 参数 | 值 |
|------|----|
| 数据 | 50条简单QA（2+2=4之类）|
| num_generations (G) | 2 |
| per_device_batch_size | 1 |
| gradient_accumulation_steps | 2 |
| learning_rate | 5e-6（quick_test模式）|
| beta_kl | 0.04 |
| clip_range | 0.2 |
| reward_fn | accuracy |
| Epochs | 1 |
| GPU | NVIDIA L4 22GB |
| 峰值显存 | 2.21 GB |

**结果**：
- 训练时长：49秒（25个optimizer steps）
- Average reward：0.312 → 0.335（+7%）
- KL保持稳定（~0.0016）
- 没有NaN/Inf，梯度正常
- 推理测试：`What is 2+2?` → `The answer to 2 + 2 is 4.` ✅

> 注意：reward提升不大是正常的——0.5B模型在简单QA上已经表现不错（随机也有0.25），且1 epoch/50条数据只是smoke test。真实训练需要更多数据和更多epoch。

### 9.2 OPD验证实验

同样配置+自蒸馏（教师=学生初始权重），OPD单步测试通过：
- 峰值显存：3.37 GB（多一份教师模型）
- Loss无NaN，梯度正常
- 蒸馏loss在首次迭代时接近0（学生=教师），符合预期

---

## 10. 已知问题与排错

### 10.1 CUDA out of memory

**解决方案**（按优先级）：
1. 减小`per_device_train_batch_size`（最小1）
2. 减小`num_generations`（G=2或1）
3. 开启4bit量化：`load_in_4bit: true`
4. 减小`max_response_length`
5. 减小`lora_r`
6. 关闭`use_flash_attention`（有时反而省显存）
7. 用`gradient_accumulation_steps`代替大batch（不影响最终梯度质量，只是慢）

### 10.2 Loss为0或不变化

**可能原因**：
- 训练刚开始（<10步），policy与ref相同，ratio=1，KL=0，loss≈0是正常的
- 学习率太小，检查`lr_scheduler.get_last_lr()[0]`
- reward_fn返回全0或常数，导致advantage全0
- LoRA target_modules没匹配到任何层（检查`model.print_trainable_parameters()`是否有>0%）

### 10.3 KL爆炸/持续增长

**症状**：`loss/kl`从0.0x持续增长到>1，reward先升后降
**原因**：策略离SFT模型太远，beta_kl不够大
**解决**：
1. 增大`beta_kl`（试0.1, 0.2）
2. 减小`learning_rate`
3. 减小`clip_range`（试0.1）

### 10.4 长度崩溃（输出越来越短）

**症状**：`response/avg_length`持续下降，模型只输出eos或极短回复
**原因**：模型发现短回复也能拿奖励（或长回复惩罚多）
**解决**：
1. 在reward中加入长度奖励项
2. 在generate时设置`min_new_tokens`
3. 增大beta_kl防止策略漂移
4. 检查是否有bug导致eos_token的reward异常高

### 10.5 Reward hacking

**症状**：reward上升但实际输出质量下降
**原因**：模型找到了奖励函数的漏洞
**解决**：
1. 改进reward函数（更严格、多维度）
2. 增大beta_kl
3. 使用OPD引入蒸馏约束
4. 人工抽检bad case，针对性修改reward

### 10.6 NaN in loss/gradients

**可能原因**：
- bf16/fp16精度问题（某些操作在低精度下不稳定）
- 学习率过大导致参数爆炸
- reward值中有NaN/Inf
- 生成的token id超出词表范围

**排查步骤**：
1. 检查reward_fn是否可能返回NaN
2. 切换到fp32（`bf16: false, fp16: false`）确认是否精度问题
3. 降低学习率
4. 检查grad_norm是否突然飙升

### 10.7 padding_side警告

```
A decoder-only architecture is being used, but right-padding was detected!
```

**原因**：tokenizer默认padding_side是right，生成任务需要left
**解决**：已在代码中设置`padding_side="left"`，如果仍出现，检查tokenizer是否被意外修改。警告本身不影响正确性（我们在collator中手动做了left padding），但建议确保一致。

### 10.8 HuggingFace连接超时

错误：`Connection timed out while requesting huggingface.co`

**解决**：使用国内镜像
```bash
export HF_ENDPOINT=https://hf-mirror.com
```
离线模式（模型已缓存）：
```bash
export HF_HUB_OFFLINE=1
```

---

## 11. 未来改进方向

### 高优先级
- [ ] **vLLM rollout**：用vLLM替换HuggingFace generate，rollout加速3-10倍，对大模型效果显著
- [ ] **多卡DDP训练**：支持多GPU数据并行，加速训练
- [ ] **GRPO ref model定期刷新**：如DAPO那样用EMA policy替换ref，减少KL约束的保守性
- [ ] **Reward Model集成**：除了rule-based奖励，支持训练好的reward model打分
- [ ] **Gradient Checkpointing**：进一步降低显存（activation checkpointing）

### 中优先级
- [ ] ** wandb logging**：除了TensorBoard，支持Weights & Biases
- [ ] **数据格式扩展**：支持HuggingFace datasets直接加载、对话格式数据
- [ ] **分布式推理rollout**：policy在GPU0生成，ref/teacher在GPU1前向
- [ ] **自适应KL系数**：根据当前KL值动态调整beta（KL大了调大beta，小了调小）
- [ ] **训练恢复完善**：保存完整的LR scheduler state和dataloader state
- [ ] **评估脚本**：独立的eval脚本，计算accuracy/F1等指标

### 低优先级
- [ ] **LoRA merge脚本**：训练完自动merge LoRA到base model，导出独立模型
- [ ] **ONNX/TensorRT导出**：推理部署优化
- [ ] **GRPO变体**：DAPO（Dynamic Advantage Policy Optimization）、rloo等改进
- [ ] **多轮对话RL**：支持多轮交互场景的RL训练
- [ ] **Prompt weighting**：不同难度/重要性的prompt有不同权重

---

## 参考资料

1. **GRPO原论文**：DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
   - arXiv: https://arxiv.org/abs/2402.03300
   - 核心贡献：去掉critic，用组内相对优势，在数学推理上超越PPO

2. **PPO论文**：Proximal Policy Optimization Algorithms (Schulman et al., 2017)
   - arXiv: https://arxiv.org/abs/1707.06347

3. **知识蒸馏**：Distilling the Knowledge in a Neural Network (Hinton et al., 2015)
   - arXiv: https://arxiv.org/abs/1503.02531

4. **DAPO**：DeepSeek-R1技术报告中提到的GRPO改进
   - 关键改进：clip-Higher, token-level loss, dynamic sampling, overlong reward shaping

5. **TRL库**：HuggingFace的RLHF实现，可作为参考对比
   - GitHub: https://github.com/huggingface/trl
   - TRL也有GRPO实现（`trl.GRPOTrainer`），适合对比学习

6. **LoRA**：Low-Rank Adaptation of Large Language Models (Hu et al., 2021)
   - arXiv: https://arxiv.org/abs/2106.09685

7. **Qwen2.5**：本框架测试使用的基础模型
   - HF: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

---

*文档生成日期：2026-08-18*
*框架版本：v0.1.0*
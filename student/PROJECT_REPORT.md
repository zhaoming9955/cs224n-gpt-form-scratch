# CS224N Assignment 4: GPT Language Model from Scratch

## 项目概述

本项目实现了一个基于 Transformer Decoder 的小型 GPT（Generative Pre-trained Transformer）语言模型。代码框架基于 Andrej Karpathy 的 minGPT，我在其上完成了以下核心模块：

1. **预训练数据管道**：Span Corruption 自监督预训练数据集
2. **GPT 模型搭建与训练**：从零构建并预训练一个 4 层、8 头的 Transformer 模型
3. **微调（Fine-tuning）**：将预训练模型适配到出生地预测任务
4. **Rotary Position Embedding (RoPE)**：实现旋转位置编码替代可学习位置编码

最终任务：给定一个人名，预测其出生地（如 "London", "Paris" 等），这是一个 knowledge-intensive 的 NLP 任务。

---

## 项目架构

```
src/
├── attention.py      # 注意力机制：CausalSelfAttention, CausalCrossAttention, RoPE
├── models.py         # GPT 模型定义：GPTConfig, Block, GPT
├── dataset.py        # 数据集：CharCorruptionDataset (预训练), NameDataset (微调)
├── trainer.py        # 训练循环：Trainer, TrainerConfig
├── run.py            # 主入口：pretrain / finetune / evaluate
├── utils.py          # 工具：采样、评估
└── london_baseline.py # 基线：始终预测 "London"
```

### 模型架构概览

```
输入: 字符序列 (B, T)
  │
  ├── Token Embedding (nn.Embedding)
  ├── Position Embedding (可学习 或 RoPE)
  │
  ├── Transformer Block × 4
  │     ├── LayerNorm
  │     ├── CausalSelfAttention (多头掩码自注意力)
  │     ├── Residual Connection
  │     ├── LayerNorm
  │     ├── MLP (Linear→GELU→Linear→Dropout, 4x expansion)
  │     └── Residual Connection
  │
  ├── LayerNorm
  ├── Linear Head (vocab_size)
  │
输出: Logits (B, T, vocab_size)
```

关键超参数：
- `n_layer=4`, `n_head=8`, `n_embd=256`（~8M 参数量）
- `block_size=128`（上下文窗口 128 个字符）
- 字符级（character-level）语言模型

---

## 各模块详细实现

### Part D: London Baseline（伦敦基线）

**文件**: `src/london_baseline.py`

**目的**: 建立一个最朴素的基线——对所有样本都预测 "London"，衡量任务的难度下限。

**实现逻辑**:
1. 读取 `birth_dev.tsv` 开发集，统计样本数量
2. 生成同等数量的 "London" 预测列表
3. 调用 `utils.evaluate_places()` 计算准确率

**关键发现**: 如果真实数据中 London 占比为 X%，则基线准确率就是 X%。任何有意义的模型必须显著超越这个数字。

---

### Part C & F: 模型创建与训练流程

**文件**: `src/run.py`

#### C1: 创建 Vanilla 模型

```python
model = models.GPT(mconf)
```

使用 GPTConfig 中默认的 `rope=False`，采用**可学习的位置编码**（Learned Positional Embedding）。每个位置 [0, 127] 有一个独立的可学习向量，与 token embedding 相加后输入 Transformer。

#### C2: 无预训练直接微调

在 `birth_places_train.tsv` 上直接训练，超参数：
- `max_epochs=75`, `batch_size=256`
- 学习率 `6e-4`，cosine 衰减 + linear warmup

由于没有预训练的先验知识，模型需要从零学习语言的统计规律和世界知识，效果通常较差。

#### F1: 预训练（Pretraining）

在 `wiki.txt`（维基百科文本）上进行自监督预训练：
- `max_epochs=650`, `batch_size=128`
- 学习率 `6e-3`（比微调高一个数量级）
- Warmup: 前 `512*20` tokens 线性增加学习率
- Cosine decay: 之后余弦衰减至初始学习率的 10%

预训练使用 Span Corruption 目标（见 Part E），让模型学习字符级的语言模式和世界知识。

#### F2: 加载预训练权重微调

```python
model.load_state_dict(torch.load(args.reading_params_path))
```

仅需 `max_epochs=10` 即可快速适配到下游任务。预训练-微调范式相比从头训练有显著优势：
- 更少的微调 epoch（10 vs 75）
- 更高的下游准确率
- 模型已内化了语言结构和事实知识

---

### Part E: Span Corruption 预训练目标

**文件**: `src/dataset.py` → `CharCorruptionDataset.__getitem__()`

这是预训练的核心数据构建逻辑。与 BERT 的 Masked Language Modeling 不同，这里使用的是 **Span Corruption**（片段破坏）目标，灵感来自 T5。

#### 算法流程

```
原始文档: "Khatchig Mouradian is a journalist and translator"

Step 1 - 随机截断:
  截断到 [4, 112] 的随机长度 (block_size=128, 7/8×128=112)
  → "Khatchig Mouradian is a journalist and tr"

Step 2 - 切分为三段:
  [prefix] = "K"
  [masked_content] = "nalist and"   (随机长度, 期望为总长的 1/4)
  [suffix] = "hatchig Mouradian is a jour"

Step 3 - 重排:
  "[K]⁇[hatchig...jour]⁇[nalist and][padding...]"
  = prefix + MASK_CHAR + suffix + MASK_CHAR + masked_content + PAD_CHAR*
  总长度 = block_size + 1 = 129

Step 4 - 构建输入输出对:
  x = masked_string[:-1]  (前 128 个字符)
  y = masked_string[1:]   (后 128 个字符 → 每个位置预测下一个字符)
```

#### 设计要点

1. **随机截断长度**: `random.randint(4, 112)`，确保变长输入，增强鲁棒性
2. **Mask 长度随机**: `random.randint(0, truncated_len//2)`，数学期望恰好为总长的 1/4
3. **Mask 位置随机**: 从文档中随机选取起始位置
4. **特殊字符**: `⁇` (⁇) 作为 MASK token，`□` (□) 作为 PAD token

#### 为什么 Span Corruption 有效？

- 模型必须从上下文中**推理缺失内容**，而非简单记忆
- MASK_CHAR 后的 [masked_content] 迫使模型理解**全局结构**：第二个 MASK 之后是被移除的内容，模型需要学会"复制"或"重建"
- 这比传统 Next Token Prediction 要求更强的**上下文理解能力**

---

### Part G: Rotary Position Embedding (RoPE)

**文件**: `src/attention.py`

这是本作业最具技术深度的部分。RoPE 是近年来 Transformer 位置编码的重大创新，被用于 LLaMA、Qwen、Gemma 等主流开源大模型。

#### 数学原理

RoPE 的核心思想：通过**旋转变换**将位置信息编码到 attention 的 query 和 key 中。

**频率计算**:
$$\theta_i = 10000^{-2i/d}, \quad i = 0, 1, ..., d/2-1$$

其中 $d$ 是每个 attention head 的维度。不同维度对应不同频率，低频编码长程依赖，高频编码短程依赖。

**旋转角度**: 对于位置 $t$ 和第 $i$ 对维度，旋转角为 $t \cdot \theta_i$。

**编码方式**:
将 hidden state 的每两个相邻维度视为复数的实部和虚部：
$$z = x_{2i} + i \cdot x_{2i+1}$$
乘以旋转因子：
$$z' = z \cdot e^{i \cdot t \cdot \theta_i} = z \cdot (\cos(t\theta_i) + i \cdot \sin(t\theta_i))$$

展开为实数运算：
$$x'_{2i} = x_{2i}\cos(t\theta_i) - x_{2i+1}\sin(t\theta_i)$$
$$x'_{2i+1} = x_{2i}\sin(t\theta_i) + x_{2i+1}\cos(t\theta_i)$$

#### 为什么使用复数技巧

PyTorch 提供了 `torch.view_as_complex` / `torch.view_as_real`，可以直接用复数乘法完成旋转变换，代码更简洁，且可以利用 GPU 的优化。

#### 三个关键函数

**1. `precompute_rotary_emb(dim, max_positions)`**

预计算所有位置的 cos 和 sin 值，避免训练时重复计算：

```python
i = torch.arange(0, dim // 2)
theta = 1.0 / (10000 ** (2 * i / dim))
positions = torch.arange(max_positions)
freqs = torch.outer(positions, theta)  # (max_pos, dim/2)
rope_cache = torch.stack([cos(freqs), sin(freqs)], dim=-1)  # (max_pos, dim/2, 2)
```

返回 shape 为 `(max_positions, dim/2, 2)` 的张量，最后一维存 [cos, sin]。

**2. `apply_rotary_emb(x, rope_cache)`**

```python
# x: (B, nh, T, hs)
x_reshape = x.reshape(B, nh, T, hs//2, 2)     # 两两配对
x_complex = torch.view_as_complex(x_reshape)    # 视为复数
rope_complex = cos + i*sin                      # e^(i*theta)
rotated = x_complex * rope_complex              # 复数乘法 = 旋转
x_out = torch.view_as_real(rotated).reshape(B, nh, T, hs)
```

注意：推理时序列长度可能小于 `max_positions`，需要截断 `rope_cache[:T]`。

**3. 集成到 `CausalSelfAttention`**

在 `__init__` 中预计算并注册 `rope_cache`（`register_buffer` 确保它随模型移动到 GPU）。

在 `forward` 中，对 query 和 key（不是 value！）应用 RoPE：
```python
q = apply_rotary_emb(q, self.rope_cache)
k = apply_rotary_emb(k, self.rope_cache)
```

#### RoPE vs 可学习位置编码

| 特性 | 可学习 Position Embedding | RoPE |
|------|--------------------------|------|
| 外推能力 | 差（固定 max_len） | 好（理论上可外推） |
| 相对位置 | 隐式学习 | 天然编码相对位置 |
| 参数数量 | 有额外参数 | 零参数 |
| 长序列 | 需要插值 | 直接外推或 NTK 缩放 |

关键性质：RoPE 使得 attention score $q_m^T k_n$ 只依赖于相对位置 $(m-n)$，而非绝对位置。这赋予了模型**平移不变性**。

---

## 训练与评估流程

### 完整训练管线

```bash
# Step 1: 预训练 (在 wiki.txt 上)
python src/run.py pretrain vanilla wiki.txt \
  --writing_params_path=vanilla.pretrain.params

# Step 2: 微调 (在 birth_places_train.tsv 上)
python src/run.py finetune vanilla wiki.txt \
  --reading_params_path=vanilla.pretrain.params \
  --writing_params_path=vanilla.finetune.params \
  --finetune_corpus_path=birth_places_train.tsv

# Step 3: 评估 (在 birth_dev.tsv 上)
python src/run.py evaluate vanilla wiki.txt \
  --reading_params_path=vanilla.finetune.params \
  --eval_corpus_path=birth_dev.tsv \
  --outputs_path=vanilla.out

# 使用 RoPE 变体
python src/run.py pretrain rope wiki.txt \
  --writing_params_path=rope.pretrain.params
python src/run.py finetune rope wiki.txt \
  --reading_params_path=rope.pretrain.params \
  --writing_params_path=rope.finetune.params \
  --finetune_corpus_path=birth_places_train.tsv
```

### 评估方式

模型接收 `"Where was [Name] born?⁇"`，自回归生成 32 个字符，取第一个 `⁇` 之后的内容作为预测的出生地。计算与真实标签的精确匹配准确率。

---

## 面试高频考点与回答策略

### Q1: 请简单介绍这个项目

> "我实现了一个基于 Transformer Decoder 的小型 GPT 模型，用于出生地预测任务。核心工作包括：(1) 实现了 Span Corruption 自监督预训练目标；(2) 从零搭建了多头因果自注意力机制和完整的 Transformer Block；(3) 实现了 Rotary Position Embedding (RoPE)，这是 LLaMA 等现代大模型使用的核心技术；(4) 完成了预训练-微调的全流程管线。模型在 wiki 文本上预训练 650 个 epoch，然后在下游任务上微调 10 个 epoch 即可获得不错的准确率。"

### Q2: 为什么用 RoPE 而不是可学习位置编码？

> "三个核心优势：第一，RoPE 天然编码相对位置关系——两个 token 的 attention score 只依赖于它们的位置差，这让模型可以更好地泛化到训练时未见过的序列长度。第二，RoPE 不引入额外参数，而可学习位置编码需要 `block_size × n_embd` 个参数。第三，RoPE 有更好的长度外推能力——配合 NTK-aware scaling 等技术，可以将上下文窗口从 4K 扩展到 32K 甚至更长。这在 LLaMA、Qwen 等模型中得到广泛验证。"

### Q3: Span Corruption 和 BERT 的 MLM 有什么区别？

> "BERT 的 MLM 是随机遮盖 15% 的 token，用 [MASK] 替换，模型预测被遮盖的 token。Span Corruption 则不同：它移除一个连续的文本片段，将文档重排为 [prefix] + [MASK] + [suffix] + [MASK] + [removed_content]，然后让模型自回归地预测下一个字符。关键区别在于：(1) Span Corruption 掩盖的是连续片段而非独立 token，迫使模型理解更大的语义单元；(2) 被移除的内容被附加在末尾，模型需要在看到第二个 MASK 后'重建'缺失内容，这比 MLM 的点预测更难；(3) 这个设计源自 T5 的预训练思路。"

### Q4: Causal Attention 的 mask 是怎么实现的？

> "使用一个下三角矩阵作为 mask。具体来说，我们创建一个 `(T, T)` 的矩阵，上三角部分（即位置 i 的 query 关注位置 j 的 key，其中 j > i）被设为 -1e10，经过 softmax 后这些位置的权重趋近于 0。这确保了每个 token 只能关注它之前的 token，实现了自回归的因果约束。代码中用 `torch.tril` 生成下三角全 1 矩阵，然后用 `masked_fill` 将 0 的位置填充为负无穷。"

### Q5: Multi-Head Attention 的实现细节

> "将 `n_embd=256` 的向量投影为 Q、K、V，然后 reshape 为 `(B, n_head, T, head_dim)`，其中 `head_dim = 256/8 = 32`。每个 head 独立计算 scaled dot-product attention：`softmax(QK^T / sqrt(d_k)) × V`。除以 `sqrt(d_k)` 是为了防止点积过大导致 softmax 梯度消失。最后将所有 head 的输出 concat 起来，通过一个线性层投影回原始维度。"

### Q6: 为什么预训练后只需 10 个 epoch 微调？

> "预训练阶段，模型在大量 wiki 文本上学到了字符级的语言规律、语法结构、实体名称等通用知识。这些知识编码在模型的权重中。微调时，模型不需要从头学习语言——它已经知道如何组合字符、理解名称格式等。它只需要调整权重以适应具体的问答格式（'Where was X born?'）和事实关联（将人名映射到出生地）。这就是迁移学习的核心价值：预训练提供通用语言理解，微调做任务特定的适配。"

### Q7: Learning Rate Scheduling 的设计

> "我们使用了 Warmup + Cosine Decay 的策略。Warmup 阶段学习率从 0 线性增加到目标值——这避免了训练初期梯度不稳定导致参数被破坏。之后用 Cosine Decay 将学习率平滑衰减到初始值的 10%——余弦曲线在初期衰减慢（给模型更多探索空间），末期衰减快（帮助收敛到局部最优）。这个设计参考了 GPT-3 的训练策略。"

### Q8: 训练中遇到的挑战和解决方案

> "主要有几个挑战：(1) 字符级模型训练慢——每个 token 是一个字符而非子词，信息密度低。解决：增大 batch size 到 128/256，并使用 AdamW 优化器。(2) 预训练-微调的数据分布差异——预训练是任意文本，微调是固定格式的问答。解决：微调时使用 NameDataset 的特殊格式化（在 y 中将问题部分的 target 设为 PAD，让模型只学习预测答案部分）。(3) 过拟合——微调数据量较小。解决：使用较低的微调学习率（6e-4 vs 6e-3），较少的 epoch（10），以及 Dropout 正则化（embd_pdrop=0.1, attn_pdrop=0.1, resid_pdrop=0.1）。"

### Q9: 如果要把这个模型扩展到 GPT-2 级别，需要改什么？

> "主要有五个方面：(1) 模型规模：GPT-2 Small 有 12 层、12 头、768 维嵌入，约 124M 参数——需要在 GPTConfig 中调整 n_layer、n_head、n_embd。(2) LayerNorm 位置：我们用的是 Post-LN（在 attention/MLP 之后），现代大模型多用 Pre-LN（在 attention/MLP 之前），训练更稳定。(3) Tokenization：字符级 tokenizer 效率低，需要换成 BPE（如 GPT-2 用的 Byte-Pair Encoding），vocab_size 从几百扩展到 50K+。(4) 训练数据：需要从几 MB 的 wiki 文本扩展到数百 GB 的多样化语料（CommonCrawl, Books, Wikipedia 等）。(5) 分布式训练：需要实现模型并行（tensor parallelism）和数据并行（data parallelism），使用混合精度训练（FP16/BF16）。"

### Q10: 为什么 Attention 中 QK^T 要除以 sqrt(d_k)？

> "这是一个数值稳定性技巧。假设 Q 和 K 的每个元素独立同分布，均值为 0，方差为 1，那么 QK^T 的每个元素的方差就是 d_k。当 d_k 较大时（比如 64 或 128），点积的值可能很大，导致 softmax 输出极度尖锐（接近于 one-hot），梯度趋近于 0。除以 sqrt(d_k) 将方差缩放回 1，保持 softmax 在合理的梯度范围内。"

---

## 技术栈与工具

| 组件 | 技术 |
|------|------|
| 深度学习框架 | PyTorch |
| 模型架构 | Transformer Decoder (GPT-style) |
| 位置编码 | Learned Positional Embedding / RoPE |
| 优化器 | AdamW (weight decay=0.1, β=(0.9, 0.95)) |
| 学习率调度 | Linear Warmup + Cosine Decay |
| 正则化 | Dropout (0.1), Weight Decay |
| 监控 | TensorBoard |
| 自监督目标 | Span Corruption |
| 评估指标 | Exact Match Accuracy |

---

## 项目结构速查

```
关键 TODO 分布:
├── src/london_baseline.py   → [Part D] 基线计算
├── src/dataset.py            → [Part E] Span Corruption __getitem__
├── src/run.py                → [Part C] 模型创建 + 微调
│                             → [Part F] 预训练 + 加载微调
│                             → [Part G] RoPE 模型配置
└── src/attention.py          → [Part G] precompute_rotary_emb
                              → [Part G] apply_rotary_emb
                              → [Part G] CausalSelfAttention 集成

数据文件:
├── wiki.txt                  → 预训练语料 (Wikipedia)
├── birth_places_train.tsv    → 微调训练集 (人名→出生地)
├── birth_dev.tsv             → 开发集
└── birth_test_inputs.tsv     → 测试集 (无标签)

运行脚本:
├── scripts/run_vanilla.sh    → Vanilla 模型训练脚本
├── scripts/run_rope.sh       → RoPE 模型训练脚本
└── scripts/run_vanilla_no_pretraining.sh → 无预训练对照实验
```

---

## 总结与收获

通过本项目，我深入理解了以下核心 NLP / 大模型概念：

1. **Transformer Decoder 架构**：从 attention 计算到残差连接，完整掌握 GPT 类模型的每个组件
2. **自监督预训练**：Span Corruption 作为一种预训练目标的设计哲学
3. **预训练-微调范式**：迁移学习在 NLP 中的具体实践
4. **位置编码演进**：从可学习编码到 RoPE，理解现代大模型的位置编码方案
5. **训练工程**：学习率调度、优化器选择、正则化策略等实用技巧
6. **PyTorch 实践**：`register_buffer`、`view_as_complex`、`DataLoader` 等 API 的熟练使用

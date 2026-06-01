# CS224N Assignment 4: 从零实现 GPT 语言模型

斯坦福 CS224N (2023-24) 第 4 次作业。从零构建一个小型 GPT 模型，实现 Rotary Position Embedding (RoPE)，在维基百科文本上进行 Span Corruption 预训练，并微调完成出生地预测任务。

## 项目简介

本项目基于 Andrej Karpathy 的 [minGPT](https://github.com/karpathy/minGPT)，完成了以下核心模块：

1. **Span Corruption 预训练** — 自监督预训练目标：随机移除文本片段，模型从上下文中重建被移除内容
2. **GPT 模型搭建** — 4 层、8 头 Transformer Decoder，约 8M 参数量
3. **预训练-微调管线** — 在 Wiki 文本上预训练后，适配到人名→出生地预测任务
4. **RoPE 旋转位置编码** — LLaMA、Qwen 等主流大模型采用的位置编码方案

最终任务：给定一个人名（如 "Alan Turing"），预测其出生地（如 "London"）。

## 项目结构

```
a4/
├── README.md
└── student/
    ├── PROJECT_REPORT.md              # 详细项目报告（含面试问答）
    ├── WORKFLOW_WALKTHROUGH.md        # 逐行代码走读（数据流全解析）
    ├── wiki.txt                       # 预训练语料 (~420KB Wikipedia)
    ├── birth_places_train.tsv         # 训练集：人名→出生地 (2000条)
    ├── birth_dev.tsv                  # 验证集：带标签 (500条)
    ├── birth_test_inputs.tsv          # 测试集：仅人名
    ├── scripts/
    │   ├── run_vanilla.sh             # Vanilla 模型完整管线
    │   ├── run_rope.sh                # RoPE 模型完整管线
    │   └── run_vanilla_no_pretraining.sh
    └── src/
        ├── attention.py               # CausalSelfAttention + RoPE 实现
        ├── models.py                  # GPT 模型定义 (GPTConfig, Block, GPT)
        ├── dataset.py                 # CharCorruptionDataset + NameDataset
        ├── trainer.py                 # 训练循环 + AdamW + Warmup/CosineDecay
        ├── run.py                     # 主入口：pretrain / finetune / evaluate
        ├── utils.py                   # 采样、评估工具
        └── london_baseline.py         # 基线：始终预测 "London"
```

## 模型架构

```
输入: 字符序列 (B, T)
  │
  ├── Token Embedding
  ├── 位置编码: 可学习 Embedding (Vanilla) 或 RoPE
  │
  ├── Transformer Block × 4
  │     ├── LayerNorm → CausalSelfAttention → 残差连接
  │     └── LayerNorm → MLP (256→1024→256, GELU) → 残差连接
  │
  ├── LayerNorm → Linear Head (vocab_size)
  │
输出: Logits (B, T, vocab_size)
```

**超参数**: `n_layer=4`, `n_head=8`, `n_embd=256`, `block_size=128`

## 快速开始

### 环境要求

```bash
pip install torch tqdm numpy tensorboard
```

### 训练与评估

**Vanilla 模型（可学习位置编码）：**

```bash
# 预训练
python src/run.py pretrain vanilla wiki.txt --writing_params_path vanilla.pretrain.params

# 微调
python src/run.py finetune vanilla wiki.txt \
    --reading_params_path vanilla.pretrain.params \
    --writing_params_path vanilla.finetune.params \
    --finetune_corpus_path birth_places_train.tsv

# 评估
python src/run.py evaluate vanilla wiki.txt \
    --reading_params_path vanilla.finetune.params \
    --eval_corpus_path birth_dev.tsv \
    --outputs_path vanilla.dev.predictions
```

**RoPE 模型（旋转位置编码）：**

```bash
python src/run.py pretrain rope wiki.txt --writing_params_path rope.pretrain.params
python src/run.py finetune rope wiki.txt \
    --reading_params_path rope.pretrain.params \
    --writing_params_path rope.finetune.params \
    --finetune_corpus_path birth_places_train.tsv
python src/run.py evaluate rope wiki.txt \
    --reading_params_path rope.finetune.params \
    --eval_corpus_path birth_dev.tsv \
    --outputs_path rope.dev.predictions
```

或直接运行脚本：

```bash
bash scripts/run_vanilla.sh
bash scripts/run_rope.sh
```

## 训练配置

| 阶段 | Epochs | Batch Size | 学习率 | 调度策略 |
|------|--------|------------|--------|----------|
| 预训练 | 650 | 128 | 6e-3 | Warmup + Cosine Decay |
| 微调（有预训练） | 10 | 256 | 6e-4 | Warmup + Cosine Decay |
| 微调（无预训练） | 75 | 256 | 6e-4 | Warmup + Cosine Decay |

- **优化器**: AdamW (β₁=0.9, β₂=0.95, weight_decay=0.1)
- **正则化**: Dropout (0.1), Gradient Clipping (1.0)

## 核心技术点

### Span Corruption（Part E）

与 BERT 的 MLM 不同，Span Corruption 移除**连续文本片段**并重排：

```
[prefix] + ⁇ + [suffix] + ⁇ + [被移除内容] + □□□...
```

模型必须从上下文中推理缺失内容，学习更深层的语言理解能力。

### RoPE 旋转位置编码（Part G）

通过 2D 旋转变换将位置信息编码到 Q 和 K 中：

$$\theta_i = 10000^{-2i/d}$$

用复数乘法优雅实现：

$$z' = z \cdot e^{i \cdot pos \cdot \theta}$$

核心性质：attention score 只依赖于**相对位置** (m−n)，天然支持长度外推。仅对 Q 和 K 施加旋转，V 保持不变。

### 预训练-微调范式

预训练阶段模型在 Wiki 文本上学习通用语言知识（字符规律、实体名称等）；微调阶段仅需 10 个 epoch 即可适配到问答格式和事实关联。相比从零训练（75 epoch），预训练-微调显著提升了样本效率和下游准确率。

## 面试要点速览

本项目的深度足以应对以下面试问题：

- Transformer Decoder 架构与 GPT 系列模型的演进
- Multi-Head Causal Self-Attention 的计算细节与 mask 机制
- RoPE vs 可学习位置编码 vs 正弦位置编码的优劣
- Span Corruption vs BERT MLM 的设计哲学差异
- 预训练-微调范式中学习率、epoch 数等超参数的选择理由
- AdamW 优化器的 weight decay 分离策略
- Warmup + Cosine Decay 学习率调度的原理

详细解答见 `student/PROJECT_REPORT.md` 第 282-323 行。

## 致谢

- 原始 minGPT 框架: [Andrej Karpathy](https://github.com/karpathy/minGPT)
- 作业设计: John Hewitt, Ansh Khurana, Soumya Chatterjee (Stanford CS224N 2023-24)

## License

本项目仅用于教育目的，属于斯坦福 CS224N 课程作业。

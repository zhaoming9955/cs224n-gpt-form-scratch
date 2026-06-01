# 项目全流程讲解：从第一行代码到最终评估

本讲解按照一条完整的执行命令链，逐步拆解每一行代码的执行过程和设计意图。你需要像调试器一样，跟着数据流走一遍。

---

## 前置：两条执行路线

本项目支持两种模型变体，对应两条完整的执行路线：

```bash
# 路线 A：Vanilla 模型（可学习位置编码）
python src/run.py pretrain vanilla wiki.txt --writing_params_path=vanilla.pretrain.params
python src/run.py finetune vanilla wiki.txt --reading_params_path=vanilla.pretrain.params \
  --writing_params_path=vanilla.finetune.params --finetune_corpus_path=birth_places_train.tsv
python src/run.py evaluate vanilla wiki.txt --reading_params_path=vanilla.finetune.params \
  --eval_corpus_path=birth_dev.tsv --outputs_path=vanilla.out

# 路线 B：RoPE 模型（旋转位置编码）
python src/run.py pretrain rope wiki.txt --writing_params_path=rope.pretrain.params
python src/run.py finetune rope wiki.txt --reading_params_path=rope.pretrain.params \
  --writing_params_path=rope.finetune.params --finetune_corpus_path=birth_places_train.tsv
python src/run.py evaluate rope wiki.txt --reading_params_path=rope.finetune.params \
  --eval_corpus_path=birth_dev.tsv --outputs_path=rope.out
```

下面以 **路线 A（Vanilla）** 为主线，在 Part 4 中专门讲解 RoPE 的差异。

---

# 第一阶段：预训练（Pretrain）

## 执行的命令

```bash
python src/run.py pretrain vanilla wiki.txt --writing_params_path=vanilla.pretrain.params
```

## Step 1：解析命令行参数

**文件**：`src/run.py` 第 15-28 行

```python
argp = argparse.ArgumentParser()
argp.add_argument('function', ...)     # "pretrain"
argp.add_argument('variant', ...)      # "vanilla"
argp.add_argument('pretrain_corpus_path', ...)  # "wiki.txt"
argp.add_argument('--writing_params_path', ...) # "vanilla.pretrain.params"
args = argp.parse_args()
```

执行后：`args.function = "pretrain"`, `args.variant = "vanilla"`, `args.pretrain_corpus_path = "wiki.txt"`。

## Step 2：选择设备

**文件**：`src/run.py` 第 30-34 行

```
device = 'cpu'
→ 如果有 CUDA GPU → device = 'cuda:0'
→ 如果有 Apple Silicon (MPS) 且是 vanilla 模型 → device = 'mps'
→ 否则 → 'cpu'
```

RoPE 模型不能用 MPS，因为 `torch.view_as_complex` 在旧版 PyTorch 的 MPS 后端上不支持。这是一个实际的工程约束。

## Step 3：读取语料，构建预训练数据集

**文件**：`src/run.py` 第 50-51 行

```python
text = open("wiki.txt", encoding='utf-8').read()  # 读入全部 wiki 文本
pretrain_dataset = dataset.CharCorruptionDataset(text, block_size=128)
```

### 3.1 进入 `CharCorruptionDataset.__init__`

**文件**：`src/dataset.py` 第 78-99 行

这一步做了三件关键的事：

**(a) 定义特殊字符**
```python
self.MASK_CHAR = "⁇"  # ⁇  — 双问号，作为 mask 标记
self.PAD_CHAR  = "□"  # □  — 空心方块，作为填充标记
```

这两个字符在 wiki 文本中不会出现，因此可以作为特殊标记使用。

**(b) 构建字符级词表**
```python
chars = list(sorted(list(set(data))))  # 统计 wiki.txt 中所有出现的字符
chars.insert(0, self.MASK_CHAR)         # 词表第 0 位：⁇
chars.insert(0, self.PAD_CHAR)          # 词表第 0 位：□（把 ⁇ 往后挤了一位）

self.stoi = {ch: i for i, ch in enumerate(chars)}  # 字符 → 整数
self.itos = {i: ch for i, ch in enumerate(chars)}  # 整数 → 字符
```

PAD_CHAR 是 id=0，这个设计很关键：后面的交叉熵损失函数中 `ignore_index=0`，意味着模型不会为预测 PAD 字符而被惩罚——因为这些 padding 位置没有信息量。

**(c) 按行切分文档**
```python
self.data = data.split('\n')
```

最终 `pretrain_dataset` 是一个可索引的数据集，`len()` 返回 wiki 的行数。注意此时还没有生成具体的训练样本——样本是在 `__getitem__` 中**即时随机生成**的。

### 3.2 `__getitem__` 的完整执行逻辑（核心模块一）

每当你调用 `pretrain_dataset[i]`，会动态执行以下五步：

**第一步：取一行文档**
```python
doc = self.data[idx]  # 例如取第 42 行的 wiki 文本
```

**第二步：随机截断**
```python
max_len = int(128 * 7 / 8) = 112          # block_size 的 7/8
trunc_len = random.randint(4, 112)         # 在 [4, 112] 随机取一个长度
start = random.randint(0, len(doc) - trunc_len)  # 随机起点
doc = doc[start : start + trunc_len]       # 截取出一个变长片段
```

为什么要随机截断？为了让模型在训练时见到不同长度的输入，增强泛化能力。每次取同一个文档的不同位置和不同长度都能生成不同的训练样本。

**第三步：划分三段**
```python
mask_len = random.randint(0, trunc_len // 2)   # 随机选择要 mask 的长度
mask_start = random.randint(0, trunc_len - mask_len)  # 随机选择 mask 的起始位置

prefix         = doc[:mask_start]                            # mask 之前的文本
masked_content = doc[mask_start : mask_start + mask_len]     # 被 mask 掉的文本
suffix         = doc[mask_start + mask_len:]                 # mask 之后的文本
```

`mask_len` 服从 `Uniform(0, trunc_len/2)`，数学期望恰好是 `trunc_len/4`，满足了 "1/4 the length on average" 的要求。

**第四步：重排拼接**
```python
masked_string = prefix + "⁇" + suffix + "⁇" + masked_content
# 再加 padding 到 129 个字符 (block_size + 1)
masked_string += "□" * (129 - len(masked_string))
```

这是 Span Corruption 的核心操作。假设原文档是：
```
"Alan Turing was a British mathematician and computer scientist"
```
随机截断到一定长度，随机 Mask 掉中间一段后可能变成：
```
"Alan Tu⁇ scientist⁇ring was a British mathematician and comp□□□□□□..."
```
其中 `"Alan Tu"` 是 prefix，`"ring was a British mathematician and comp"` 是被 mask 的内容，`"scientist"` 是 suffix。

模型看到这样的序列时，必须在看到第二个 `⁇` 后"回忆"并输出被移除的内容——这是一种信息重建任务，比单纯预测下一个字要难得多，也因此能学到更深层的语言理解。

**第五步：构建输入输出对**
```python
x_str = masked_string[:-1]  # 前 128 个字符
y_str = masked_string[1:]   # 后 128 个字符（每个位置比 x 多一位，即"下一个字符"）

x = torch.tensor([自建词表的编码], dtype=torch.long)  # (128,) 
y = torch.tensor([自建词表的编码], dtype=torch.long)  # (128,)
return x, y
```

这是标准的 Next Character Prediction 设定：给定前 128 个字符（x），预测每个位置的下一个字符（y）。交叉熵损失会自动忽略 `ignore_index=0` 的位置，即所有 `□` padding 处的 loss 不计。

## Step 4：构建模型配置

**文件**：`src/run.py` 第 55-60 行

```python
mconf = models.GPTConfig(
    pretrain_dataset.vocab_size,   # 词表大小（wiki 中不重复字符数 + 2 个特殊字符）
    pretrain_dataset.block_size,   # 128
    n_layer=4,                     # 4 层 Transformer Block
    n_head=8,                      # 8 个注意力头
    n_embd=256,                    # 嵌入维度 256
)
```

`GPTConfig` 类的 `__init__` 会接收 `**kwargs`，将 `n_layer`, `n_head`, `n_embd` 都设为实例属性。未指定的保持类默认值：`embd_pdrop=0.1`, `resid_pdrop=0.1`, `attn_pdrop=0.1`, `rope=False`。

## Step 5：实例化模型

**文件**：`src/run.py` 第 66-69 行

```python
if args.variant == 'vanilla':
    model = models.GPT(mconf)    # ← 进入这里
```

### 5.1 进入 `GPT.__init__`（核心模块二）

**文件**：`src/models.py` 第 73-91 行

这个初始化过程构建了整个模型的计算图。按顺序执行：

**(a) Token Embedding**
```python
self.tok_emb = nn.Embedding(vocab_size, 256)  # 将每个字符映射为 256 维向量
```

**(b) Position Embedding（Vanilla 特有）**
```python
self.pos_emb = nn.Parameter(torch.zeros(1, 128, 256))
```
这是一个可学习的参数矩阵，shape 为 `(1, 128, 256)`。位置 0 到 127 各有一个 256 维的向量。因为是 `nn.Parameter`，反向传播时会更新，模型会自动学习到最优的位置编码方式。

**(c) Dropout**
```python
self.drop = nn.Dropout(0.1)
```

**(d) Transformer Blocks（4 层）**
```python
self.blocks = nn.Sequential(*[Block(config) for _ in range(4)])
```

每层 Block（`src/models.py` 第 50-68 行）包含：
- `LayerNorm` → `CausalSelfAttention` → 残差连接
- `LayerNorm` → `MLP`（Linear 256→1024, GELU, Linear 1024→256, Dropout）→ 残差连接

这里关键点在于 `CausalSelfAttention`（`src/attention.py` 第 80-148 行），它在 `__init__` 中创建了：
- Q/K/V 三个线性投影层：`nn.Linear(256, 256)` 各一个
- 输出投影层：`nn.Linear(256, 256)` 
- 因果 mask：一个 `(1, 1, 128, 128)` 的下三角矩阵，注册为 buffer（不参与梯度更新但随模型移动设备）

**(e) 最终的 LayerNorm + 分类头**
```python
self.ln_f = nn.LayerNorm(256)
self.head = nn.Linear(256, vocab_size, bias=False)  # 预测下一个字符
```
输出 `(B, T, vocab_size)` 的 logits，对每个位置预测下一个字符的概率分布。

**(f) 权重初始化**
```python
self.apply(self._init_weights)
```
对所有 Linear 和 Embedding 层用正态分布 `N(0, 0.02)` 初始化权重；LayerNorm 的 bias 初始化为 0，weight 初始化为 1。这个初始化策略对训练稳定性很关键。

## Step 6：创建 Trainer 并开始训练

**文件**：`src/run.py` 第 106-118 行

```python
tconf = trainer.TrainerConfig(
    max_epochs=650,
    batch_size=128,
    learning_rate=6e-3,
    lr_decay=True,
    warmup_tokens=512*20,                              # = 10,240
    final_tokens=650 * len(dataset) * 128,              # 约数千万
    num_workers=4,
    writer=writer,
    ckpt_path="vanilla.pretrain.params",
)
trainer_obj = trainer.Trainer(model, pretrain_dataset, None, tconf)
trainer_obj.train()
```

### 6.1 进入 `Trainer.__init__`

**文件**：`src/trainer.py` 第 42-55 行

```python
self.device = 'cuda:0'  # 如果有 GPU
self.model = torch.nn.DataParallel(self.model).to(self.device)
```

`DataParallel` 会在多 GPU 时自动拆分 batch 到各 GPU 并行计算。

### 6.2 进入 `Trainer.train()`——训练循环

**文件**：`src/trainer.py` 第 63-140 行

这是训练的主循环，分几个关键阶段：

**(a) 构建优化器（AdamW）**
```python
# 把参数分为两组：需要 weight decay 的（Linear/Embedding 的 weight）
#                 不需要 weight decay 的（bias, LayerNorm 的 weight）
no_decay = ["bias", "LayerNorm.weight"]

optim_groups = [
    {"params": 需要衰减的参数, "weight_decay": 0.1},
    {"params": 不需要衰减的参数, "weight_decay": 0.0},
]
optimizer = optim.AdamW(optim_groups, lr=6e-3, betas=(0.9, 0.95))
```

为什么分开？Weight decay（L2 正则化）只应该施加在权重矩阵上，bias 和 LayerNorm 的缩放因子不应该被惩罚，否则会损害模型的表达能力。这是从 GPT-2/GPT-3 论文中沿用的经验。

**(b) 650 个 epoch，每个 epoch 内部**
```python
for epoch in range(650):
    run_epoch('train')
```

`run_epoch('train')` 做了以下事情：

1. 从 `DataLoader` 取出一个 batch：`x, y` 都是 `(128, 128)` 即 batch_size 个长度为 128 的序列
2. 前向传播：`logits, loss = model(x, y)`

### 6.3 进入 `GPT.forward`——模型前向传播

**文件**：`src/models.py` 第 105-127 行

```python
def forward(self, idx, targets=None):
    b, t = idx.size()  # (128, 128)
    
    # 1. Token 嵌入
    token_embeddings = self.tok_emb(idx)  # (128, 128, 256)
    
    # 2. 位置嵌入（Vanilla）
    position_embeddings = self.pos_emb[:, :128, :]  # (1, 128, 256)
    x = token_embeddings + position_embeddings       # 逐元素相加
    
    # 3. Dropout
    x = self.drop(x)
    
    # 4. 通过 4 层 Transformer Block
    x = self.blocks(x)
    
    # 5. 最终 LayerNorm + 分类头
    x = self.ln_f(x)
    logits = self.head(x)  # (128, 128, vocab_size)
    
    # 6. 计算交叉熵损失
    loss = F.cross_entropy(
        logits.view(-1, vocab_size),  # (128*128, vocab_size)
        targets.view(-1),              # (128*128,)
        ignore_index=0                 # PAD_CHAR 不计入损失
    )
    return logits, loss
```

### 6.4 深入一层 Block 的 forward

```python
# Block.forward（src/models.py 第 65-68 行）
def forward(self, x):
    x = x + self.attn(self.ln1(x))   # 注意力 + 残差
    x = x + self.mlp(self.ln2(x))    # MLP + 残差
    return x
```

### 6.5 深入 `CausalSelfAttention.forward`（核心模块三）

**文件**：`src/attention.py` 第 122-148 行

```python
B, T, C = x.size()  # (128, 128, 256)

# 1. Q/K/V 投影 + 多头拆分
k = self.key(x).view(B, 128, 8, 32).transpose(1, 2)   # (128, 8, 128, 32)
q = self.query(x).view(B, 128, 8, 32).transpose(1, 2)  # (128, 8, 128, 32)
v = self.value(x).view(B, 128, 8, 32).transpose(1, 2)  # (128, 8, 128, 32)
#  ↑ 将 256 维拆为 8 个头的 32 维，头维度变 batch 维度便于并行

# 2. Scaled Dot-Product Attention
att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(32))
# att shape: (128, 8, 128, 128) — 每个头的注意力分数矩阵

# 3. 施加因果 Mask
att = att.masked_fill(self.mask[:,:,:128,:128] == 0, -1e10)
# 上三角位置（未来位置）被填为 -1e10 → softmax 后趋近于 0

# 4. Softmax + Dropout
att = F.softmax(att, dim=-1)
att = self.attn_drop(att)

# 5. 加权求和
y = att @ v  # (128, 8, 128, 32)

# 6. 合并多头
y = y.transpose(1, 2).contiguous().view(128, 128, 256)

# 7. 输出投影
y = self.resid_drop(self.proj(y))
return y
```

### 6.6 反向传播 + 参数更新

```python
model.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪
optimizer.step()  # AdamW 更新
```

### 6.7 学习率调度

```python
# Warmup 阶段：学习率从 0 线性增加到 6e-3
if tokens < warmup_tokens:
    lr_mult = tokens / warmup_tokens

# Cosine Decay 阶段：从 6e-3 余弦衰减到 6e-4（初始的 10%）
else:
    progress = (tokens - warmup_tokens) / (final_tokens - warmup_tokens)
    lr_mult = max(0.1, 0.5 * (1 + cos(pi * progress)))

lr = 6e-3 * lr_mult
```

每处理一个 batch 的 token，更新一次学习率。前约 1 万个 token 是 warmup，之后按余弦曲线缓慢衰减。为什么这样设计？
- **Warmup**：模型初始参数随机，梯度的方向和幅度都很不稳定。如果直接用大学习率，可能把参数"炸飞"。先用小学习率走几步，"摸清"损失地形。
- **Cosine Decay**：初期衰减慢，给模型充分探索空间；末期衰减快，帮助收敛到尖锐的局部最优点（sharp minima 比 flat minima 泛化更好）。

训练完成后，模型参数被保存到 `vanilla.pretrain.params`。

---

# 第二阶段：微调（Finetune）

## 执行的命令

```bash
python src/run.py finetune vanilla wiki.txt \
  --reading_params_path=vanilla.pretrain.params \
  --writing_params_path=vanilla.finetune.params \
  --finetune_corpus_path=birth_places_train.tsv
```

## Step 1-5：复用预训练的配置

前几步（参数解析、设备选择、读取 wiki 构建词表、构建模型配置、创建模型）与预训练完全一致。

## Step 6：加载预训练权重

```python
if args.reading_params_path is not None:   # 这次传了路径，不是 None
    model.load_state_dict(torch.load("vanilla.pretrain.params"))
    num_epochs = 10  # 有预训练 → 只需 10 个 epoch
else:
    num_epochs = 75  # 无预训练 → 需要 75 个 epoch
```

`torch.load` 将磁盘上的参数字典读入内存，`load_state_dict` 按参数名严格匹配并拷贝到模型中。这一步完成后，模型就拥有了在 wiki 文本上学到的全部语言知识。

## Step 7：构建微调数据集

```python
finetune_text = open("birth_places_train.tsv").read()
finetune_dataset = dataset.NameDataset(pretrain_dataset, finetune_text)
```

### 7.1 `NameDataset.__init__`

**文件**：`src/dataset.py` 第 124-145 行

关键设计：**复用预训练数据集的词表**。

```python
self.itos = pretrain_dataset.itos  # 复用——保证字符编码完全一致
self.stoi = pretrain_dataset.stoi  # 复用——保证字符编码完全一致
```

如果不复用词表，预训练模型的 token embedding 将完全无法对应到微调数据上。

### 7.2 `NameDataset.__getitem__`（无需实现，已给出）

```python
def __getitem__(self, idx):
    inp, oup = self.data[idx].split('\t')  # 例如 inp="Where was Alan Turing born?", oup="London"
    
    # 构建输入：问题 + ⁇ + 答案 + ⁇ + 填充
    x = inp + "⁇" + oup + "⁇" + "□" * (128 - len(...))
    
    # 构建输出：用 □ 遮蔽问题部分，只保留答案和填充部分
    # 开头 n 个 □ 对应问题部分——模型不需要预测问题本身
    y = "□" * (len(inp) - 1) + x[len(inp):]
    #     ↑ 问题部分全填 □        ↑ 答案部分保留原样
    
    x = x[:-1]  # 模型输入
    y = y       # 模型输出目标
    return 对应编码的 tensor
```

为什么 y 的前半部分是 `□`？因为 `ignore_index=0`（□ 的 id 是 0），所以模型不会因为"没预测对问题部分"而受惩罚。模型只被训练去预测答案部分（即 `⁇London⁇` 及其后），这才是有意义的学习目标。否则模型会浪费大量容量在"预测问题字面"上。

## Step 8：开始微调训练

```python
tconf = trainer.TrainerConfig(
    max_epochs=10,            # 只有 10 个 epoch（vs 预训练的 650）
    batch_size=256,           # 更大的 batch（vs 预训练的 128）
    learning_rate=6e-4,       # 更低的学习率（vs 预训练的 6e-3）
    ...                       # 其余与预训练相同
)
```

- **更少 epoch**：模型已有语言知识，只需微调任务格式和事实关联
- **更大 batch**：微调数据量较小，大 batch 让梯度估计更稳定
- **更低 lr**：预训练权重很珍贵，不能用大 lr 冲散已有知识

训练完成后，权重保存到 `vanilla.finetune.params`。

---

# 第三阶段：评估（Evaluate）

## 执行的命令

```bash
python src/run.py evaluate vanilla wiki.txt \
  --reading_params_path=vanilla.finetune.params \
  --eval_corpus_path=birth_dev.tsv \
  --outputs_path=vanilla.out
```

## Step 1-5：复用词表 + 加载微调权重

与之前相同地构建 `pretrain_dataset`（仅为词表）、创建模型、加载 `vanilla.finetune.params`。

## Step 6：逐样本预测

```python
for line in open("birth_dev.tsv"):
    x = line.split('\t')[0]          # 取出人名，例如 "Alan Turing"
    x = x + '⁇'                       # 拼接 "Alan Turing⁇"
    x = 编码为 LongTensor             # 转为模型可接受的整数序列
    
    pred = utils.sample(model, x, 32, sample=False)[0]
    #      ↑ 自回归生成 32 步, sample=False → 每步贪心选概率最大的字符
```

### 6.1 进入 `utils.sample`——自回归生成

**文件**：`src/utils.py` 第 20-47 行

```python
@torch.no_grad()  # 不计算梯度，节省显存
def sample(model, x, steps=32, temperature=1.0, sample=False):
    for k in range(32):
        x_cond = x[:, -128:]  # 只保留最后 128 个字符作为上下文
        logits, _ = model(x_cond)
        logits = logits[:, -1, :] / 1.0  # 取最后一个位置的 logits
        probs = F.softmax(logits, dim=-1)
        ix = torch.topk(probs, k=1, dim=-1)[1]  # 贪心：选最大概率的字符
        x = torch.cat((x, ix), dim=1)  # 拼接到序列末尾
    return x
```

这是一个标准的自回归生成循环：每次用已有序列预测下一个字符，把预测结果接到序列上，再用更长的序列预测下下个字符，反复 32 次。

## Step 7：解析预测结果

```python
completion = ''.join([整数解码为字符])
pred = completion.split('⁇')[1]   # 取第一个 ⁇ 之后的文字作为预测的出生地
```

例如模型生成了 `"Alan Turing⁇London□..."` ，split 后取 `"London□..."`。

## Step 8：计算准确率

```python
total, correct = utils.evaluate_places("birth_dev.tsv", predictions)
# 逐行比对预测的出生地与真实标签，统计正确数量
```

如果 dev 集有标签（`birth_dev.tsv` 第二列有值），计算精确匹配率。没有标签则只输出预测文件。

---

# 第四阶段：RoPE 变体的差异（核心模块四）

当你运行 `python src/run.py pretrain rope wiki.txt --writing_params_path=rope.pretrain.params` 时，以下四个地方发生了变化：

## 差异点 1：模型配置

```python
mconf.rope = True   # src/run.py 第 75 行
model = models.GPT(mconf)
```

## 差异点 2：GPT 模型 — 去掉可学习位置编码

**文件**：`src/models.py` 第 78-79 行

```python
if not config.rope:
    self.pos_emb = nn.Parameter(torch.zeros(1, 128, 256))  # Vanilla 有
# RoPE 模式下不创建 pos_emb ← 省掉了 block_size × n_embd 个参数！
```

在 forward 中：
```python
if self.rope:
    x_input = token_embeddings       # 不加位置编码，后面在 attention 内部用 RoPE
else:
    x_input = token_embeddings + position_embeddings  # vanilla 加可学习位置编码
```

## 差异点 3：CausalSelfAttention 初始化 — 预计算 RoPE cache

**文件**：`src/attention.py` 第 96-110 行

```python
if self.rope:
    rope_cache = precompute_rotary_emb(
        dim=32,             # head_dim = 256 / 8
        max_positions=128,  # block_size
    )
    self.register_buffer("rope_cache", rope_cache)
```

### 3.1 `precompute_rotary_emb` 的执行

**文件**：`src/attention.py` 第 21-49 行

```python
def precompute_rotary_emb(dim=32, max_positions=128):
    # dim=32 是每个 head 的维度
    
    # 1. 计算频率
    i = torch.arange(0, 16)                        # [0, 1, 2, ..., 15]
    theta = 1.0 / (10000 ** (2 * i / 32))          # 16 个频率值，从高频到低频
    
    # 2. 计算每个位置的旋转角
    positions = torch.arange(128)                   # [0, 1, ..., 127]
    freqs = torch.outer(positions, theta)           # (128, 16) — 外积得到所有位置×所有频率
    
    # 3. 计算 cos 和 sin
    cos = torch.cos(freqs)                          # (128, 16)
    sin = torch.sin(freqs)                          # (128, 16)
    rope_cache = torch.stack([cos, sin], dim=-1)    # (128, 16, 2)
    return rope_cache
```

最终得到的 `rope_cache` 是一个 `(128, 16, 2)` 的张量，对于 128 个位置中的每一个、16 对维度的每一对，存储了 `[cos(角度), sin(角度)]`。

为什么要预计算？因为这个值只依赖于位置和维度索引，与输入数据无关，可以在训练开始前一次性算好，避免每个 batch 都重复计算。

## 差异点 4：CausalSelfAttention forward — 对 Q 和 K 应用旋转

**文件**：`src/attention.py` 第 130-135 行

```python
if self.rope:
    q = apply_rotary_emb(q, self.rope_cache)  # 旋转 query
    k = apply_rotary_emb(k, self.rope_cache)  # 旋转 key
    # 注意：v（value）不旋转！只有 q 和 k 参与位置编码
```

### 4.1 `apply_rotary_emb` 的执行

**文件**：`src/attention.py` 第 52-78 行

```python
def apply_rotary_emb(x, rope_cache):
    # x: (B=128, nh=8, T=128, hs=32)
    
    B, nh, T, hs = x.size()
    rope_cache = rope_cache[:T]        # (128, 16, 2) — 截断到当前序列长度
    
    # 1. 将相邻两维配对
    x_reshape = x.reshape(128, 8, 128, 16, 2)   # (B, nh, T, hs/2, 2)
    #  ↑ 将 32 维拆为 16 对 (2i, 2i+1)
    
    # 2. 转为复数
    x_complex = torch.view_as_complex(x_reshape)  # (128, 8, 128, 16)
    #  ↑ 每对 (real, imag) → 一个复数 z = x_{2i} + i·x_{2i+1}
    
    # 3. 构建旋转因子
    cos = rope_cache[..., 0]    # (128, 16)
    sin = rope_cache[..., 1]    # (128, 16)
    rope_complex = cos + i·sin  # (128, 16) — 即 e^{i·pos·theta}
    
    # 4. 复数乘法 = 旋转变换
    rotated_complex = x_complex * rope_complex
    #  z' = z · e^{i·pos·theta} 
    #     = x_{2i}·cos(pos·θ_i) - x_{2i+1}·sin(pos·θ_i)
    #       + i·(x_{2i}·sin(pos·θ_i) + x_{2i+1}·cos(pos·θ_i))
    
    # 5. 转回实数
    rotated_real = torch.view_as_real(rotated_complex)  # (128, 8, 128, 16, 2)
    rotated_x = rotated_real.reshape(128, 8, 128, 32)   # 还原维度
    return rotated_x
```

### 为什么用复数乘法？

标准的 RoPE 实现需要针对每对维度分别做 2D 旋转变换：

```python
x_rot_2i   = x_2i * cos - x_{2i+1} * sin
x_rot_2i+1 = x_2i * sin + x_{2i+1} * cos
```

这需要写循环或精心设计的索引操作，代码复杂且效率低。利用复数乘法的等价性——将一对实数 `(a, b)` 视为复数 `a + bi`，乘以旋转因子 `cos + i·sin` 就完成了完全相同的旋转——一句代码搞定，PyTorch 内部还有优化。

### 为什么只旋转 Q 和 K？

Attention 的计算核心是 `Q @ K^T`。RoPE 的目标是让这个点积的值依赖于 query 和 key 的**相对位置**（m - n）而非绝对位置：

$$(R_m \cdot q_m)^T (R_n \cdot k_n) = q_m^T R_{m-n} k_n$$

其中 $R_m$ 是位置 m 的旋转矩阵。value 不需要位置信息，因为它只参与加权求和：
$$output = softmax(scores) \cdot V$$

V 的语义是"被提取的信息内容"，与位置无关。如果也给 V 施加旋转，反而会干扰信息内容的完整性。

---

# 完整数据流回顾

```
┌─────────────────────────────────────────────────────────────────┐
│                        Phase 1: Pretrain                         │
│                                                                   │
│  wiki.txt ──► CharCorruptionDataset.__init__() ──► 词表 (stoi)  │
│                   │                                               │
│                   │ 每次 __getitem__:                              │
│                   │ 文档 ─► 随机截断 ─► Span Masking ─► 重排       │
│                   │  ─► "prefix⁇suffix⁇masked□□□..."              │
│                   │  ─► x=[:-1], y=[1:]                           │
│                   ▼                                               │
│             DataLoader ──► GPT.forward()                          │
│                   │         │                                     │
│                   │         ├─ tok_emb + pos_emb                  │
│                   │         ├─ Block × 4                          │
│                   │         │    ├─ LayerNorm → CausalSelfAttn    │
│                   │         │    │    ├─ Q/K/V 投影 (256→8×32)    │
│                   │         │    │    ├─ Q @ K^T / sqrt(32)       │
│                   │         │    │    ├─ Causal Mask (下三角)      │
│                   │         │    │    ├─ Softmax + Dropout         │
│                   │         │    │    ├─ att @ V                   │
│                   │         │    │    └─ 合并多头 + 输出投影       │
│                   │         │    └─ LayerNorm → MLP → 残差        │
│                   │         ├─ LayerNorm → Head (256→vocab_size)  │
│                   │         └─ CrossEntropyLoss(ignore_index=0)   │
│                   ▼                                               │
│             loss.backward() → AdamW → 650 epochs                   │
│             → vanilla.pretrain.params                              │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                       Phase 2: Finetune                           │
│                                                                   │
│  vanilla.pretrain.params ──► model.load_state_dict()              │
│                                                                   │
│  birth_places_train.tsv ──► NameDataset(复用词表!)                 │
│       │                                                           │
│       │  __getitem__:                                              │
│       │  "Where was X born?" + ⁇ + "Place" + ⁇ + □□□             │
│       │  → y 的问题部分填 □ (ignore_index)                        │
│       ▼                                                           │
│  DataLoader ──► GPT.forward() → loss → AdamW → 10 epochs           │
│  → vanilla.finetune.params                                         │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                       Phase 3: Evaluate                           │
│                                                                   │
│  vanilla.finetune.params ──► model.load_state_dict()              │
│                                                                   │
│  birth_dev.tsv: "Alan Turing"                                     │
│       │                                                           │
│       │  拼 "Alan Turing⁇" ──► Tensor                             │
│       ▼                                                           │
│  utils.sample(model, x, 32)                                       │
│       │                                                           │
│       │  for _ in range(32):                                       │
│       │    logits = model(x_cond)                                  │
│       │    next_char = argmax(softmax(logits[-1,:]))               │
│       │    x = concat(x, next_char)                                │
│       ▼                                                           │
│  completion: "Alan Turing⁇London□□□□..."                          │
│  split('⁇')[1] → "London"                                          │
│       │                                                           │
│       ▼                                                           │
│  evaluate_places(): 逐行比对预测 vs 真实标签 → 准确率              │
└─────────────────────────────────────────────────────────────────┘
```

---

# 关键设计决策与面试问答速查

## 1. 为什么预训练用 Span Corruption 而不是纯粹的 Next Token Prediction？

普通的 Next Token Prediction 太"简单"——模型只需要记忆常见字符组合。Span Corruption 迫使模型理解**全局文本结构**：prefix 和 suffix 之间被 MASK 隔开，suffix 和 masked_content 之间又被 MASK 隔开。模型必须学会：(1) 根据 prefix 和 suffix 推断缺失内容；(2) 在第二个 MASK 之后切换到"重建模式"。这种能力更接近真正的语言理解。

## 2. 为什么 loss 函数要 ignore_index=0？

`self.PAD_CHAR = "□"` 被编码为 id=0。在训练序列的 y 中，padding 位置和（微调时）问题部分都会出现大量的 □。如果对这些位置计算 loss，模型会被"要求预测 □"的任务淹没，忽略真正有意义的字符预测。`ignore_index=0` 告诉 CrossEntropyLoss 跳过这些位置的梯度计算。

## 3. 微调时 y 序列的前半部分为什么是 □？

一个微调样本的 x 是 `"Where was Alan Turing born?⁇London⁇□□..."`，y 是 `"□□□□□□□□□□□□□□□□□□□□□□□□□□□⁇London⁇□□..."`。问题部分的 y 全填了 □（id=0），所以交叉熵损失跳过它们。模型只在 `⁇London⁇` 这一段产生 loss，确保它学会的是"根据问题预测答案"，而非"根据问题预测问题本身"。

## 4. 如果面试官追问 RoPE 的数学细节

核心回答：RoPE 将一个 d 维向量两两分组为 d/2 个 2D 子空间，在每个子空间中对向量施加角度为 pos·θ_i 的旋转（其中 θ_i = 10000^(-2i/d) 是频率）。用复数形式可以优雅地表达此操作：将每对实数 (a,b) 视为复数 a+bi，乘以 e^(i·pos·θ) = cos(pos·θ) + i·sin(pos·θ) 即完成旋转。关键性质是：(R_m·q_m)^T(R_n·k_n) = q_m^T·R_{m-n}·k_n，attention score 只依赖于相对位置 (m-n)，赋予了模型平移不变性和长度外推能力。

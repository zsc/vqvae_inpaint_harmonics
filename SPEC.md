基于你上传的 README 里 `(C, A) -> R` 的参数化、`B` 加粗模板库，以及“固定 `C` 时渲染对 `A` 可微”的定义，我把它改写成了“只预测基频轨 `C[0,t]`，其余谐波位置由固定倍频映射得到”的续写方案。

完整长版我已经另存为文件：[SPEC.md](sandbox:/mnt/data/SPEC.md)

下面给你一版可直接交给 Codex 的精简 markdown。

---

# vq06-mel 续写：单基频轨 + 整数倍谐波参数化 + 可微渲染

## 1. 任务定义

给定：

* `vq06 token` 序列 `z = (z_1, ..., z_N)`
* 前半段已知的 `vq06-mel / log-mel` 图 `M_prompt`
* mel 高度固定 `F = 128`
* 宽度 `T` 可变，且 `T < 1000`
* `token` 数 `N` 与 `T` 严格成正比

目标：

* 输入：完整 `token` 序列 `z_{1:N}` 与前缀 mel `M[:, 0:τ]`
* 输出：后缀 mel `M[:, τ:T]`
* 默认 `τ = floor(T / 2)`

**重要假设：**

训练时使用的 mel 数值必须在**非负灰度域**，例如 `[0,1]`。如果原始 log-mel 是 dB 且可能为负，需要先做固定仿射变换到非负域，再训练；推理后再逆变换。因为本方案里 `A >= 0` 且 `B >= 0`，渲染结果天然非负。

---

## 2. 为什么不用直接回归 mel

不直接让网络输出 `log-mel`，而是输出：

* 非负强度矩阵 `A ∈ R_{>=0}^{K × T}`
* 离散中心矩阵 `C ∈ Z^{K × T}`

但这里不独立预测整个 `C`，而是只预测：

* `C[0,t]`：第 `t` 帧的基频中心

然后其余谐波位置由固定规则生成：

* 先把 `C[0,t]` 映到线性频率
* 再取整数倍频
* 再映回 mel 浮点坐标
* 最后取硬索引或软插值

这样就把离散搜索空间从 `K × T` 条轨，压缩成只预测 `T` 条基频轨。

---

## 3. 数学定义

### 3.1 记号

对单个样本：

* `M ∈ R^{F × T}`：GT mel
* `τ`：已知前缀长度
* `K`：最多渲染的谐波数，建议 `K = 8` 或 `10`

定义 mask：

* `m_known[t] = 1[t < τ]`
* `m_future[t] = 1[τ <= t < T]`
* `m_valid[t] = 1[t < T]`

训练输入的 prompt：

```math
M_{prompt}[:, t] =
\begin{cases}
M[:, t], & t < τ \\
0, & t \ge τ
\end{cases}
```

最终完整输出采用前缀拷贝：

```math
\widetilde{M}[:, t] = m_{known}[t] \cdot M[:, t] + (1 - m_{known}[t]) \cdot \widehat{M}[:, t]
```

---

### 3.2 mel bin 与线性频率

设 mel bin 中心频率表为：

```math
f_j = f_{mel\_center}(j), \quad j = 0,1,\dots,F-1
```

再定义把线性频率映回 mel 浮点下标的函数：

```math
\nu(f) \in [0, F-1]
```

这里 `f_{mel_center}` 与 `ν` 必须和现有 mel 生成逻辑一致，不能另起一套标尺。

---

### 3.3 只预测 `C[0,t]`

定义基频中心：

```math
c_t := C[0,t] \in \{0,\dots,F-1\}
```

对应线性频率：

```math
f^{(0)}_t = f_{c_t}
```

第 `h` 阶谐波频率：

```math
f^{(h)}_t = h \cdot f^{(0)}_t
```

映回 mel 浮点下标：

```math
u^{(h)}_t = \nu(f^{(h)}_t)
```

如果 `f^{(h)}_t > f_max`，则该谐波无效。

硬索引推理时：

```math
C[h-1,t] =
\begin{cases}
\mathrm{round}(u^{(h)}_t), & f^{(h)}_t \le f_{max} \\
-1, & \text{otherwise}
\end{cases}
```

---

### 3.4 加粗渲染基底

按 README 的定义，预先构造：

```math
B \in R_{>=0}^{F \times F}
```

其中：

* `B[:,j]` 是“以 mel bin `j` 为中心”的加粗谱线模板
* 宽度在**线性频率域**固定，再映回 mel，因此在 mel 上是非均匀加粗

这一步语义应直接复用你现有 `build_thickened_mel_basis(...)` 的定义。

---

### 3.5 为了可微：训练时不直接输出硬 `c_t`

如果直接输出离散 `c_t`，argmax 不可微。
因为 `F = 128` 很小，最稳的做法是：

* 网络输出 `pitch_logits[t] ∈ R^F`
* 对 128 个 mel bin 做 softmax
* 对渲染器取期望

定义：

```math
\ell_t \in R^F
```

```math
p_t = \mathrm{softmax}(\ell_t) \in \Delta^{F-1}
```

其中 `p_t[j]` 表示“第 `t` 帧基频在 bin `j`”的概率。

---

### 3.6 谐波软映射

对每个谐波阶数 `h`，预计算一个固定矩阵：

```math
S_h \in R^{F \times F}
```

其第 `j` 列表示：

* 若基频在 `j`
* 第 `h` 阶谐波映回 mel 后
* 在 mel 轴上的软落点分布

推荐用线性插值：

* `u = ν(h f_j)`
* `u0 = floor(u)`, `u1 = ceil(u)`
* 分别分配双线性权重
* 超频则整列为 0

于是：

```math
q_t^{(h)} = S_h p_t
```

---

### 3.7 可微渲染器

将加粗基底和谐波软映射合并：

```math
R_h := B S_h \in R^{F \times F}
```

其第 `j` 列表示：

* 若基频在 `j`
* 第 `h` 阶谐波的最终 mel 模板

网络还输出谐波强度 logits：

```math
\alpha_{h,t} \in R
```

映射为非负强度：

```math
A[h,t] = \mathrm{softplus}(\alpha_{h,t})
```

最终第 `t` 帧预测 mel：

```math
\widehat{M}[:,t] = \sum_{h=1}^{K} A[h,t] \cdot R_h p_t
```

也就是：

```math
\widehat{M}[:,t] = \sum_{h=1}^{K}\sum_{j=0}^{F-1} A[h,t] \cdot p_t[j] \cdot R_h[:,j]
```

这对 `A` 和 `pitch_logits` 都可微。

推理时再取：

```math
c_t = \arg\max_j p_t[j]
```

于是恢复硬索引 `C`。

---

## 4. 训练目标

主损失只打后缀：

```math
L_{mel} =
\frac{
\sum_{t=0}^{T-1} m_{future}[t] \cdot \|\widehat{M}[:,t] - M[:,t]\|_1
}{
\sum_{t=0}^{T-1} m_{future}[t] \cdot F
}
```

建议额外加三项弱正则。

### 4.1 分布熵正则

鼓励 `p_t` 尖锐，便于导出硬 `C`：

```math
L_{ent} = \frac{1}{\sum_t m_{future}[t]} \sum_t m_{future}[t] \cdot H(p_t)
```

### 4.2 基频轨平滑

先定义期望对数频率：

```math
\mu_t = \sum_{j=0}^{F-1} p_t[j] \cdot \log(f_j + \varepsilon)
```

再做 TV：

```math
L_{tv} =
\frac{1}{\sum_t m_{future}[t]}
\sum_{t=1}^{T-1} m_{valid}[t]m_{valid}[t-1]\cdot|\mu_t-\mu_{t-1}|
```

### 4.3 高阶谐波衰减先验

```math
L_{harm} =
\frac{1}{K-1}
\sum_{h=1}^{K-1}\sum_t m_{future}[t]\cdot \mathrm{ReLU}(A[h+1,t]-A[h,t])
```

### 4.4 总损失

```math
L = L_{mel} + \lambda_{ent}L_{ent} + \lambda_{tv}L_{tv} + \lambda_{harm}L_{harm}
```

推荐初值：

* `λ_ent = 1e-4`
* `λ_tv = 1e-3`
* `λ_harm = 1e-4`

---

## 5. 模型结构

### 5.1 输入

每个 batch 提供：

* `mel`: `[B, 128, T_max]`
* `tokens`: `[B, N_max]`
* `time_mask`: `[B, T_max]`
* `token_mask`: `[B, N_max]`
* `known_mask`: `[B, T_max]`
* `future_mask`: `[B, T_max]`

padding 规则：

* mel 右补 0
* token 右补 `pad_id`
* 所有 loss 必须乘 mask

---

### 5.2 推荐的 v1 结构

不需要 2D U-Net，先做一个容易跑通的版本：

1. `token encoder`
2. token 特征上采样到 frame 轴
3. `prompt mel + known_mask` 做轻量 frame encoder
4. 两路特征相加或拼接
5. 过时间 backbone（TransformerEncoder）
6. 输出两个 head：

   * `pitch_logits`: `[B,T,F]`
   * `amp_logits`: `[B,T,K]`

---

### 5.3 TokenEncoder

```python
class TokenEncoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int): ...
    def forward(self, tokens, token_mask) -> Tensor:   # [B,N,D]
        ...
```

最简单版本：

* `nn.Embedding`
* 1~2 层 TransformerEncoder

然后把 token 特征上采样到 `[B,T,D]`：

* 若 `T/N` 是固定整数，可用 `repeat_interleave`
* 否则用 `F.interpolate`

---

### 5.4 PromptEncoder

输入：

* `prompt_mel`: `[B,F,T]`
* `known_mask`: `[B,T]`

输出：

* `[B,T,D]`

推荐写法：

1. 转成 `[B,T,F]`
2. `known_mask` broadcast 成 `[B,T,1]`
3. 拼接成 `[B,T,F+1]`
4. 两层 MLP

`known_mask` 是必需项，否则补零后缀会和真实静音混淆。

---

### 5.5 Temporal backbone

推荐：

```python
nn.TransformerEncoder(batch_first=True)
```

默认超参：

* `d_model = 384`
* `nhead = 6`
* `num_layers = 6`
* `dropout = 0.1`

说明：

* 不用 causal mask，因为未来 token 已知
* 只需要 `src_key_padding_mask`

---

### 5.6 输出头

```python
pitch_logits = Linear(D, F)   # [B,T,F]
amp_logits   = Linear(D, K)   # [B,T,K]
```

后处理：

```python
pitch_prob = softmax(pitch_logits, dim=-1)      # [B,T,F]
amp = softplus(amp_logits).transpose(1, 2)      # [B,K,T]
```

---

## 6. 渲染器实现

预计算并注册为 buffer：

* `basis`: `[F,F]`
* `soft_warp`: `[K,F,F]`
* `hard_lookup`: `[K,F]`
* `mel_center_freqs`: `[F]`

然后：

```python
R = torch.einsum('fm,hmj->hfj', basis, soft_warp)   # [K,F,F]
```

### 6.1 软渲染

```python
pitch_prob = torch.softmax(pitch_logits, dim=-1)       # [B,T,F]
amp = F.softplus(amp_logits).transpose(1, 2)           # [B,K,T]
templates = torch.einsum('btj,hfj->bhtf', pitch_prob, R)
pred = torch.einsum('bht,bhtf->btf', amp, templates)
pred = pred.transpose(1, 2)                            # [B,F,T]
pred = pred * time_mask[:, None, :]
```

要求：

* 不允许逐帧 Python for-loop
* 必须全 batch 张量化

### 6.2 硬导出

```python
c0 = pitch_logits.argmax(dim=-1)       # [B,T]
C = hard_lookup[:, c0]                 # [K,B,T]
C = C.permute(1,0,2).contiguous()      # [B,K,T]
```

---

## 7. `ContinuationModel.forward`

```python
prompt_mel = mel * known_mask[:, None, :]
token_feat = token_encoder(tokens, token_mask)         # [B,N,D]
token_frame_feat = upsample(token_feat, T)             # [B,T,D]
prompt_feat = prompt_encoder(prompt_mel, known_mask)   # [B,T,D]

x = token_frame_feat + prompt_feat + pos_embed
x = temporal_backbone(x, time_mask)

pitch_logits = pitch_head(x)   # [B,T,F]
amp_logits = amp_head(x)       # [B,T,K]

pred_mel = renderer.forward_soft(...)

full_out = mel * known_mask[:, None, :] + pred_mel * (1 - known_mask[:, None, :])
```

返回：

* `pred_mel`
* `full_out`
* `pitch_logits`
* `pitch_prob`
* `amp`

---

## 8. GPU 加速要求

必须做到：

1. `basis / soft_warp / hard_lookup / R` 全部预计算
2. 全程 GPU buffer，不要每步重建表
3. 渲染阶段只用 `einsum / matmul`
4. 开启 AMP
5. `pin_memory=True`
6. `optimizer.zero_grad(set_to_none=True)`
7. 按 `T` 分桶，减少 padding 浪费

复杂度主项：

```math
O(B \cdot T \cdot K \cdot F^2)
```

但 `F = 128` 很小，渲染器一般不是瓶颈，主瓶颈会在 temporal backbone。

---

## 9. 测试与验收

至少要有 3 组测试。

### 9.1 表构造测试

检查：

* `soft_warp.shape == [K,F,F]`
* 每列最多 2 个非零
* 超频列全 0
* `hard_lookup` 只含 `-1` 或 `[0,F-1]`

### 9.2 渐变测试

```python
pitch_logits.requires_grad_(True)
amp_logits.requires_grad_(True)
out = renderer.forward_soft(...)
loss = out['pred_mel'].mean()
loss.backward()
```

要求：

* `pitch_logits.grad` 非空
* `amp_logits.grad` 非空
* 无 NaN / Inf

### 9.3 变长 batch 测试

检查：

* collate 后 shape 正确
* padding 区不参与 loss
* `known_mask / future_mask` 正确
* `forward_hard()` 能导出 `C_hard`

---

## 10. v1 明确不做

这些先不做，避免 spec 失控：

* 2D U-Net
* diffusion / AR decoder
* Gumbel-Softmax / straight-through
* 残差噪声分支
* 伪标签强监督 `C/A`
* 复杂对齐学习

v1 先把下面这件事稳定跑通：

**完整 token + 前缀 mel → 基频分布 `p_t` + 谐波强度 `A[:,t]` → 固定谐波可微渲染 → suffix masked L1 续写。**

---

## 11. 最关键的一句话

训练时不要直接预测硬 `C[0,t]`，而是预测 `128` 个 mel bin 上的概率分布 `p_t`，并对谐波渲染器取期望；推理时再 `argmax` 导出硬 `C`。这一步是整个方案能稳定端到端训练的关键。


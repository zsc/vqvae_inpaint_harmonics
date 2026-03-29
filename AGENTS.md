我有一堆定高 128，宽度多样的 mel 灰度图（又称 vq06-mel。最长长度也就不到 1000，简化处理可以 pad 黑）和对应的 vq06 token（token 数和宽度严格成正比）。因为 vq06 token 可能缺失一些信息，所以我们做 vq06 token -> vq06 mel 有一些困难，因此转而研究如何做续写。 续写的定义是：给定 vq06 token 序列，序列前半的 vq06 mel 已知，现在要续写剩下的 vq06 mel 部分。

由于 vq06 mel 的规则性，我们把神经网络的输出由直接输出 log-mel，变成按 README_zh.md 定义的以下两部分，一个是A 矩阵，一个是 C，然后可微渲染成 log-mel（有谱线加粗）。 C 矩阵中只预测 C[0, t]，其他以 C[0,t] 的线性谱下的整数倍频再映射回 mel 谱（从而是个非线性固定映射）后位置来定。最后以 log-mel 上的 mean absolute error 来最小化。

先数学推导，然后转成 codex 能写的 gpu 加速 SPEC.md（直接输出 markdown）

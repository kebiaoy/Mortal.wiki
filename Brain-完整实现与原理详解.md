# 一、整体架构概述

Brain 是 Mortal 麻将 AI 系统的核心特征提取器（Feature Extractor），它基于 ResNet（残差网络） 架构，负责将麻将游戏的观测状态（observation）转换为高维特征表示。这个特征表示随后会被传递给 DQN（深度Q网络） 来计算每个可能动作的 Q 值。

# 二、核心组件解析
## 1. 输入层与通道处理

```python
in_channels = obs_shape(version)[0]
if is_oracle:
    in_channels += oracle_obs_shape(version)[0]
```

* 普通模式：接收麻将游戏的状态观测（手牌、河牌、副露等）
* Oracle 模式：额外接收隐藏信息（其他玩家的牌），用于训练或分析
* 不同版本（v1-v4）的观测维度不同

## 完整的手牌编码示例

```rust
tehai = [
    3, 0, 1, 1, 0, 0, 0, 0, 0,  // 万子: 1m×3, 3m×1, 4m×1
    0, 0, 0, 0, 2, 0, 0, 0, 0,  // 筒子: 5p×2
    0, 0, 0, 0, 0, 0, 0, 0, 0,  // 索子: 无
    1, 0, 0, 0, 0, 0, 0,        // 字牌: E×1
    0, 0, 0                      // 赤宝牌: 无
]
```

编码后的观测数组（前4行 × 前10列）：

```
        1m  2m  3m  4m  5m  ...  1p  ...  5p  ...  E   ...
行0     1.0 1.0 1.0 1.0 0.0 ...  0.0 ...  1.0 ...  1.0 ...
行1     1.0 0.0 0.0 0.0 0.0 ...  0.0 ...  1.0 ...  0.0 ...
行2     1.0 0.0 0.0 0.0 0.0 ...  0.0 ...  0.0 ...  0.0 ...
行3     0.0 0.0 0.0 0.0 0.0 ...  0.0 ...  0.0 ...  0.0 ...
        ↑___________________________↑
        这4行编码了所有手牌信息
```

解读：

* 行0: 所有至少1张的牌都标记为1.0
* 行1: 只有1万（有2张以上）和5筒（有2张）标记为1.0
* 行2: 只有1万（有3张以上）标记为1.0
* 行3: 没有牌达到4张，全0

为什么这样设计？

优点：
1. 保留数量信息：通过多个通道的叠加，CNN可以学习到"对子"（2张）、"刻子"（3张）等模式

2. 空间局部性：相同牌的不同数量在相邻行，1D卷积可以轻松捕捉

3. 稀疏表示：大部分值为0，计算高效

4. 兼容卷积：34列对应34种牌，卷积核可以学习牌之间的关系（如顺子 1-2-3m）


## 2. ResNet 编码器（核心）

Brain 的核心是一个自定义的 1D ResNet，结构如下：

```
输入 (in_channels × 34) 
    ↓
Conv1d (in_channels → conv_channels)
    ↓
[BatchNorm + Activation] × 1
    ↓
[ResBlock × num_blocks]  ← 多个残差块堆叠
    ↓
Conv1d (conv_channels → 32)
    ↓
Activation + Flatten
    ↓
Linear (32×34 → 1024)
    ↓
输出特征 φ (1024维)
```

ResBlock（残差块）结构：

每个残差块包含：

* 两个 1D 卷积层（kernel_size=3, padding=1），保持序列长度
* BatchNorm1d 归一化
* 激活函数（ReLU 或 Mish，取决于版本）
* Channel Attention（通道注意力机制）

```python
# 残差连接
out = self.res_unit(x)
out = self.ca(out)        # 通道注意力
out = out + x             # 残差连接：保留原始信息
```

Channel Attention（通道注意力）：

这是一个轻量级的注意力机制，源自 SENet（Squeeze-and-Excitation Network）：

```python
avg_out = self.shared_mlp(x.mean(-1))   # 全局平均池化
max_out = self.shared_mlp(x.amax(-1))   # 全局最大池化
weight = (avg_out + max_out).sigmoid()  # 生成通道权重
x = weight.unsqueeze(-1) * x            # 加权特征
```

原理：通过学习和应用每个通道的重要性权重，让网络自动关注更有信息的特征通道。
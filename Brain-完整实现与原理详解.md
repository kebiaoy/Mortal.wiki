# 一、整体架构概述

Brain 是 Mortal 麻将 AI 系统的核心特征提取器（Feature Extractor），它基于 ResNet（残差网络） 架构，负责将麻将游戏的观测状态（observation）转换为高维特征表示。这个特征表示随后会被传递给 DQN（深度Q网络） 来计算每个可能动作的 Q 值。

# 二、核心组件解析
## 1. 输入层与通道处理

```
in_channels = obs_shape(version)[0]
if is_oracle:
    in_channels += oracle_obs_shape(version)[0]
```

* 普通模式：接收麻将游戏的状态观测（手牌、河牌、副露等）
* Oracle 模式：额外接收隐藏信息（其他玩家的牌），用于训练或分析
* 不同版本（v1-v4）的观测维度不同
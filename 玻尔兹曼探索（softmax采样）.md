相关代码

<img width="462" height="177" alt="image" src="https://github.com/user-attachments/assets/26961ec4-396d-4db0-885e-ebbd0a525ae0" />


```python
if self.boltzmann_epsilon > 0:
    # 以(1-boltzmann_epsilon)的概率贪婪，以boltzmann_epsilon的概率采样
    # 假设 batch_size = 5, boltzmann_epsilon = 0.2
    #  tensor = torch.full((5,), 0.8)
    # tensor = [0.8, 0.8, 0.8, 0.8, 0.8]
    # bernoulli() 作用：对每个元素进行伯努利试验（Bernoulli trial） 
    “”“
        # 输入：[0.8, 0.8, 0.8, 0.8, 0.8]
        # 每个位置有80%概率变成1，20%概率变成0

         result = tensor.bernoulli()
        # 可能的输出：[1., 1., 0., 1., 1.]
      #              ↑   ↑   ↑   ↑   ↑
        #           成功 成功 失败 成功 成功
    ”“”
    is_greedy = torch.full((batch_size,), 1-self.boltzmann_epsilon, device=self.device).bernoulli().to(torch.bool)
    
    # 用Boltzmann分布采样动作
    logits = (q_out / self.boltzmann_temp).masked_fill(~masks, -torch.inf)
    sampled = sample_top_p(logits, self.top_p)
    
    # 假设Q值:
        # q_out = [
        #     [50, 30, 40, 20, 10],  # 样本0: argmax=0 (Q=50)
        #     [20, 60, 10, 30, 40],  # 样本1: argmax=1 (Q=60)
        #     [35, 45, 25, 55, 15],  # 样本2: argmax=3 (Q=55)
        #     [40, 50, 30, 20, 10],  # 样本3: argmax=1 (Q=50)
        #     [15, 25, 35, 45, 60],  # 样本4: argmax=4 (Q=60)
        # ]
        # greedy_actions = [0, 1, 3, 1, 4]
        
        # ========== 步骤4: 根据is_greedy选择最终动作 ==========
        # torch.where(condition, x, y)
        # 对于每个位置i:
        #   如果 condition[i] == True  → 选择 x[i]
        #   如果 condition[i] == False → 选择 y[i]
    actions = torch.where(is_greedy, q_out.argmax(-1), sampled)
else:
    # 纯贪婪策略
    is_greedy = torch.ones(batch_size, dtype=torch.bool, device=self.device)
    actions = q_out.argmax(-1)

```

# 温度参数

```python
import torch

# Q值
q = torch.tensor([50.0, 48.0, 30.0, 10.0])

# 温度很低
T = 0.05

# 步骤1: 除以温度
logits = q / T
print("logits:", logits)
# 输出: tensor([1000.,  960.,  600.,  200.])
#        ↑ 这些值非常大！

# 步骤2: 计算指数
exp_logits = torch.exp(logits)
print("exp(logits):", exp_logits)
# 输出: tensor([inf, inf, inf, inf])
# ❌ 问题：exp(1000) 超出了float32的范围！
# float32最大值约是 3.4e38，而 e^1000 ≈ 1.97e434

# 步骤3: softmax
probs = exp_logits / exp_logits.sum()
print("probs:", probs)
# 输出: tensor([nan, nan, nan, nan])
# ❌ inf/inf = nan

# 原始softmax（不稳定）
softmax(x) = exp(x) / sum(exp(x))

# 稳定版本
softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))

# 数学上等价，但数值稳定
# 因为 exp(x - max(x)) 的最大值是 exp(0) = 1

# 假设Q值
q_values = torch.tensor([50.0, 48.0, 30.0, 10.0])

def show_distribution(q, temp, label):
    logits = q / temp
    probs = logits.softmax(-1)
    print(f"\n{label} (T={temp}):")
    print(f"  概率分布: {probs}")
    print(f"  熵: {torch.distributions.Categorical(probs).entropy().item():.3f}")

# 不同温度的效果
show_distribution(q_values, 0.01, "极低温度")
show_distribution(q_values, 0.05, "当前配置")
show_distribution(q_values, 0.5,  "中等温度")
show_distribution(q_values, 1.0,  "标准温度")
show_distribution(q_values, 5.0,  "高温度")

# 输出示例:
# 
# 极低温度 (T=0.01):
#   概率分布: [0.88, 0.12, 0.00, 0.00]
#   熵: 0.325  ← 很低，几乎确定性
#
# 当前配置 (T=0.05):
#   概率分布: [0.61, 0.39, 0.00, 0.00]
#   熵: 0.673  ← 仍然很低
#
# 中等温度 (T=0.5):
#   概率分布: [0.41, 0.37, 0.20, 0.02]
#   熵: 1.123  ← 中等多样性
#
# 标准温度 (T=1.0):
#   概率分布: [0.36, 0.33, 0.24, 0.07]
#   熵: 1.289  ← 较高多样性
#
# 高温度 (T=5.0):
#   概率分布: [0.27, 0.26, 0.23, 0.24]
#   熵: 1.386  ← 接近均匀分布

```

# top-p采样

<img width="458" height="210" alt="image" src="https://github.com/user-attachments/assets/b2854388-f48f-464a-9a76-763a1ce0feea" />

```python
def sample_top_p(logits, p):
    """
    Top-p (Nucleus) 采样函数
    
    参数:
        logits: torch.Tensor, 形状为 (batch_size, action_space)
                未经softmax的原始Q值或logits
                例如: [[2.5, -inf, 3.4, 2.1, 1.0]]
        
        p: float, top-p截断参数，范围 [0, 1]
           - p=1.0: 不截断，使用完整分布
           - p=0.9: 保留累积概率前90%的动作
           - p<=0: 退化为贪婪策略
    
    返回:
        sampled: torch.Tensor, 形状为 (batch_size,)
                 每个样本采样得到的动作索引
                 例如: [2] 表示选择了第2个动作
    """
    
    # ========== 边界情况处理 ==========
    
    # 情况1: p >= 1，不进行截断，直接从完整分布中采样
    if p >= 1:
        # Categorical会自动对logits做softmax然后采样
        # 等价于: probs = softmax(logits); sample from probs
        return Categorical(logits=logits).sample()
    
    # 情况2: p <= 0，退化为贪婪策略，直接选择最大值
    if p <= 0:
        return logits.argmax(-1)
    
    # ========== 主要计算流程 ==========
    
    # 步骤1: 将logits转换为概率分布
    # 输入: logits = [[2.5, -inf, 3.4, 2.1, 1.0]]
    # 输出: probs = [[0.10, 0.00, 0.40, 0.30, 0.20]]  (总和为1)
    probs = logits.softmax(-1)
    
    # 步骤2: 对概率进行降序排序
    # probs_sort: 排序后的概率值（从大到小）
    # probs_idx:  排序前的原始索引
    # 
    # 输入: probs = [[0.10, 0.00, 0.40, 0.30, 0.20]]
    # 输出: probs_sort = [[0.40, 0.30, 0.20, 0.10, 0.00]]
    #       probs_idx  = [[2,    3,    4,    0,    1   ]]
    probs_sort, probs_idx = probs.sort(-1, descending=True)
    
    # 步骤3: 计算累积概率
    # 从第一个（最大概率）开始累加
    # 
    # 输入: probs_sort = [[0.40, 0.30, 0.20, 0.10, 0.00]]
    # 输出: probs_sum  = [[0.40, 0.70, 0.90, 1.00, 1.00]]
    #                      ↑      ↑      ↑      ↑      ↑
    #                   第1个   前2个   前3个   前4个   全部
    probs_sum = probs_sort.cumsum(-1)
    
    # 步骤4: 创建mask，标记需要保留的动作
    # 条件: probs_sum - probs_sort > p
    # 含义: "去掉当前动作后，前面动作的累积概率是否超过p"
    #       如果超过p，说明当前动作及之后的都应该被丢弃
    #
    # 假设 p = 0.9:
    # probs_sum  = [[0.40, 0.70, 0.90, 1.00, 1.00]]
    # probs_sort = [[0.40, 0.30, 0.20, 0.10, 0.00]]
    # 
    # probs_sum - probs_sort = [[0.00, 0.40, 0.70, 0.90, 1.00]]
    #                           ↑      ↑      ↑      ↑      ↑
    #                        0.00>0.9? 0.40>0.9? 0.70>0.9? 0.90>0.9? 1.00>0.9?
    #                        False   False   False   False   True
    #
    # mask = [[False, False, False, False, True]]
    #         保留    保留    保留    保留    丢弃
    mask = probs_sum - probs_sort > p
    
    # 步骤5: 将需要丢弃的动作概率设为0
    # 
    # 输入: probs_sort = [[0.40, 0.30, 0.20, 0.10, 0.00]]
    #       mask       = [[False, False, False, False, True]]
    # 输出: probs_sort = [[0.40, 0.30, 0.20, 0.10, 0.00]]  (最后一个被设为0)
    probs_sort[mask] = 0.
    
    # 步骤6: 从过滤后的分布中采样
    # multinomial(1): 从概率分布中采样1个样本
    # gather(-1, ...): 根据采样结果获取对应的原始索引
    # squeeze(-1): 移除最后一个维度
    #
    # 假设采样得到索引2（对应probs_sort中的第3个位置）
    # probs_sort.multinomial(1) = [[2]]  (采样结果)
    # probs_idx.gather(-1, [[2]]) = [[4]]  (映射回原始索引)
    # squeeze(-1) = [4]
    sampled = probs_idx.gather(-1, probs_sort.multinomial(1)).squeeze(-1)
    
    return sampled


# probs.multinomial的用法
import torch

# 概率分布（必须归一化，总和为1）
probs = torch.tensor([0.4, 0.3, 0.2, 0.1])

# 采样1次
sampled = probs.multinomial(1)
print(sampled)
# 可能输出: tensor([0])  (40%概率)
# 可能输出: tensor([1])  (30%概率)
# 可能输出: tensor([2])  (20%概率)
# 可能输出: tensor([3])  (10%概率)
```

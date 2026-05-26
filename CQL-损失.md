[离线RL场景中为什么需要CQL](https://docs.qq.com/aio/DV0hnSU9EUGFWd3dR)

计算过程

cql_loss = q_out.logsumexp(-1).mean() - q.mean()

```python

# q_out shape: [batch_size=3, ACTION_SPACE=5]
q_out = torch.tensor([
    [2.0,  3.0,  5.0, -1.0,  0.5],  # 样本0的Q值
    [1.5,  4.0,  2.5,  3.0, -0.5],  # 样本1的Q值
    [0.0,  1.0,  3.5,  2.0,  4.5],  # 样本2的Q值
])

# actions shape: [batch_size=3]
actions = torch.tensor([2, 1, 4])

# 样本0采取了动作2（Q=5.0）
# 样本1采取了动作1（Q=4.0）
# 样本2采取了动作4（Q=4.5）

q = q_out[range(3), actions]
# q[0] = q_out[0, 2] = 5.0
# q[1] = q_out[1, 1] = 4.0
# q[2] = q_out[2, 4] = 4.5

# q shape: [3]
q = tensor([5.0, 4.0, 4.5])

q.mean() = (5.0 + 4.0 + 4.5) / 3
         = 13.5 / 3
         = 4.5

logsumexp = log(exp(2.0) + exp(3.0) + exp(5.0) + exp(-1.0) + exp(0.5))

计算每一项：
exp(2.0)   ≈ 7.389
exp(3.0)   ≈ 20.086
exp(5.0)   ≈ 148.413
exp(-1.0)  ≈ 0.368
exp(0.5)   ≈ 1.649

求和：7.389 + 20.086 + 148.413 + 0.368 + 1.649 = 177.905

log(177.905) ≈ 5.181


q_out.logsumexp(-1).mean() = (5.181 + 4.521 + 4.899) / 3
                           = 14.601 / 3
                           ≈ 4.867
```
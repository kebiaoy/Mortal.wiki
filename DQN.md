# 前向计算流程

```python
# phi是一个1024维的特征向量，每个元素是浮点数

phi = [0.523, -0.127, 0.891, 0.034, -0.456, ..., 0.712]
       ↑                                    ↑
    第0个特征                            第1023个特征

# 在 model.py 第221-222行 (version=4)
def forward(self, phi, mask):
    v, a = self.net(phi).split((1, ACTION_SPACE), dim=-1)

# net 只是一个简单的简单的线性层（全连接层）
case 4:
    self.net = nn.Linear(1024, 1 + ACTION_SPACE)
    # ACTION_SPACE = 46
    # 所以输出维度 = 1 + 46 = 47
    nn.init.constant_(self.net.bias, 0)  # bias初始化为0

#输入: 1024维
#输出: 47维

# 线性变换
output = self.net(phi)
# output = phi @ weight.T + bias

# 具体计算
output = phi × W^T + b

[1×1024] × [1024×47] + [47] = [1×47]

v, a = output.split((1, 46), dim=-1)

# output.shape = (batch_size, 47)
# 例如: [[2.5, 0.3, -0.5, 0.8, ..., -0.3]]

# 分割后：
v.shape = (batch_size, 1)
v = [[2.5]]  # 第0个元素是V值

a.shape = (batch_size, 46)
a = [[0.3, -0.5, 0.8, ..., -0.3]]  # 后面46个元素是A值

```
完整的数值流动
```python
# ===== 输入 =====
obs.shape = (1, 1012, 34)
# obs包含当前牌局的所有信息

# ===== Brain处理 =====
phi = brain(obs)
phi.shape = (1, 1024)
phi = [[0.52, -0.13, 0.89, 0.03, -0.46, ..., 0.71]]
# 1024个抽象特征

# ===== DQN处理 =====
# DQN的net层参数（简化示例）：
# weight.shape = (47, 1024)
# bias = [0, 0, 0, ..., 0]  (初始化为0)

output = self.net(phi)
# output = phi @ weight.T + bias
# output.shape = (1, 47)
output = [[2.5, 0.3, -0.5, 0.8, 1.2, -0.1, ..., -0.3]]

# ===== Split分割 =====
v, a = output.split((1, 46), dim=-1)

v = [[2.5]]
# shape: (1, 1)
# V(s) = 2.5分（当前局面预期得2.5分）

a = [[0.3, -0.5, 0.8, 1.2, -0.1, ..., -0.3]]
# shape: (1, 46)
# 46个动作的相对优势

# ===== 后续计算Q值 =====
# 假设有mask屏蔽了一些非法动作
mask = [[True, True, False, True, True, ..., True]]
#        动作0  动作1  动作2(非法) 动作3  动作4

# 计算合法动作的平均优势
a_masked = a.masked_fill(~mask, 0.)
# a_masked = [[0.3, -0.5, 0.0, 1.2, -0.1, ..., -0.3]]

a_sum = a_masked.sum(-1, keepdim=True)
# a_sum = [[15.8]]  (所有合法动作的A值之和)

mask_sum = mask.sum(-1, keepdim=True)
# mask_sum = [[43.0]]  (有43个合法动作)

a_mean = a_sum / mask_sum
# a_mean = [[0.367]]  (平均优势)

# 计算Q值
q = v + a - a_mean
# q = 2.5 + [[0.3, -0.5, 0.8, 1.2, ...]] - 0.367
# q = [[2.433, 1.633, -, 3.333, 2.033, ...]]
#               ↑
#          非法动作被屏蔽

# 屏蔽非法动作
q = q.masked_fill(~mask, -torch.inf)
# q = [[2.433, 1.633, -inf, 3.333, 2.033, ...]]

# 最终决策
action = q.argmax(-1)
# action = [3]  (选择动作3，因为Q值最高=3.333)

```

# 为什么需要mask
如果不使用mask，DQN需要学习：

* 不仅要知道哪个动作好
* 还要记住哪些动作是非法的（浪费学习能力）

使用mask后，DQN只需要：

* 专注于评估合法动作的质量
* 不用浪费参数去记忆规则

```python
# 场景：东1局，你是亲家，手牌如下：
# 手牌：一万×2, 二万, 三万, 五筒×2, 八索, 九索
# 别人打出：四万

# 可能的动作和mask：
actions = [
    "打一万",    # True  - 手里有
    "打二万",    # True  - 手里有
    "打三万",    # True  - 手里有
    "打五筒",    # True  - 手里有
    "打八索",    # True  - 手里有
    "打九索",    # True  - 手里有
    "碰四万",    # False - 手里没有两张四万
    "吃四万",    # True  - 可以用二三万吃
    "杠",        # False - 没有暗杠
    "立直",      # False - 还没听牌
    "胡",        # False - 没听牌
    "流局",      # False - 不是流局时机
    "跳过",      # True  - 总是可以
    # ... 其他打牌动作
]

mask = [True, True, True, True, True, True, False, True, False, False, False, False, True, ...]

# DQN输出Q值（mask之前）：
q_raw = [2.1, 1.8, 2.5, 1.5, 0.9, 0.7, 5.0, 3.2, 4.5, 6.0, 7.0, 1.0, 0.5, ...]
#                              ↑碰      ↑杠     ↑立直  ↑胡
#                         这些非法动作Q值很高（网络还不会判断）

# 应用mask后：
q = [2.1, 1.8, 2.5, 1.5, 0.9, 0.7, -inf, 3.2, -inf, -inf, -inf, -inf, 0.5, ...]

# 最终选择：
action = argmax(q)  # 选择"吃四万"（Q=3.2，合法动作中最高）


if self.boltzmann_epsilon > 0:
    # Boltzmann探索策略
    is_greedy = torch.full((batch_size,), 1-self.boltzmann_epsilon, device=self.device).bernoulli().to(torch.bool)
    logits = (q_out / self.boltzmann_temp).masked_fill(~masks, -torch.inf)
    sampled = sample_top_p(logits, self.top_p)
    actions = torch.where(is_greedy, q_out.argmax(-1), sampled)
else:
    # 贪婪策略
    is_greedy = torch.ones(batch_size, dtype=torch.bool, device=self.device)
    actions = q_out.argmax(-1)  # 选择Q值最大的动作
```

<img width="717" height="348" alt="image" src="https://github.com/user-attachments/assets/63c52974-7916-4cf4-afe8-d3c040665a04" />
<br>
<img width="316" height="367" alt="image" src="https://github.com/user-attachments/assets/0d4b8238-850e-4fc4-a66c-d1a79b93a440" />
<br>
<img width="474" height="170" alt="image" src="https://github.com/user-attachments/assets/2da58cd4-7180-4816-955f-319ea45b9f94" />


# 为什么不直接输出Q值？

传统DQN确实可以直接输出Q值：

```python
# 传统DQN（简单但有问题）
class SimpleDQN(nn.Module):
    def __init__(self):
        self.q_head = nn.Linear(1024, 46)  # 直接输出46个Q值
    
    def forward(self, phi):
        return self.q_head(phi)  # Q(s, a)

```

但这有个问题：网络需要为每个动作学习完整的Q值，包括：

* 当前局面的整体好坏（V值）
* 这个动作相对其他动作的优劣（A值）
这两者混在一起，学习效率低！

**Dueling DQN的设计哲学**

Dueling DQN将Q值分解为两部分：

$$Q(s, a) = V(s) + A(s, a) - \frac{1}{|A|}\sum_{a'}A(s, a')$$

直观理解

想象你在评估麻将动作：

场景1：已经听牌的好局面

```python
V(s) = 80分  ← 局面本身很好（听牌了）

动作选择：
- 打一万: A = +2  → Q = 80 + 2 = 82
- 打二万: A = -1  → Q = 80 - 1 = 79
- 打三万: A = -3  → Q = 80 - 3 = 77
```

场景2：一向听的普通局面

```python
V(s) = 40分  ← 局面一般（还没听牌）

动作选择：
- 打一万: A = +5  → Q = 40 + 5 = 45
- 打二万: A = -2  → Q = 40 - 2 = 38
- 打三万: A = -1  → Q = 40 - 1 = 39
```

关键洞察：

* 在场景1中，即使"打一万"的优势只有+2，Q值也有82分
* 在场景2中，即使"打一万"的优势有+5（比场景1还大），Q值也只有45分
* 因为局面本身的價值（V）不同！
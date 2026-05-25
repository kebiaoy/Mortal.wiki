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
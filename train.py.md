
# 训练的数据格式

```json
# train.py 第 151-152 行返回的 file_list
file_list = [
    '/data/tenhou_logs/2023/01/2023010112_abc123.json.gz',
    '/data/tenhou_logs/2023/01/2023010113_def456.json.gz',
    '/data/tenhou_logs/2023/01/2023010114_ghi789.json.gz',
    # ... 可能有数千到数百万个文件
]

{"type":"start_game","names":["player_A","player_B","player_C","player_D"],"seed":[12345,67890]}
{"type":"start_kyoku","bakaze":"E","dora_marker":"3m","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4w","5w",...],["6p","7p",...],...]}
{"type":"tsumo","actor":0,"pai":"8s"}
{"type":"dahai","actor":0,"pai":"1m","tsumogiri":false}
{"type":"tsumo","actor":1,"pai":"N"}
{"type":"dahai","actor":1,"pai":"N","tsumogiri":true}
{"type":"tsumo","actor":2,"pai":"5pr"}
{"type":"dahai","actor":2,"pai":"9p","tsumogiri":false}
{"type":"tsumo","actor":3,"pai":"E"}
{"type":"dahai","actor":3,"pai":"E","tsumogiri":true}
...
{"type":"reach","actor":1}
{"type":"reach_accepted","actor":1}
...
{"type":"hora","actor":2,"target":1,"pai":"5m","doras":["2s","N"],"uras":["3p"],"deltas":[0,-8000,8000,0]}
{"type":"start_kyoku","bakaze":"E","dora_marker":"7p","kyoku":2,"honba":0,"kyotaku":0,"oya":1,"scores":[25000,17000,33000,25000],"tehais":[...]}
...
{"type":"end_game"}

# 游戏开始
{
  "type": "start_game",
  "names": ["玩家A", "玩家B", "玩家C", "玩家D"],
  "seed": [12345, 67890]  // 随机种子
}

# 每局开始（东1局、东2局...）

{
  "type": "start_kyoku",
  "bakaze": "E",           // 场风：E=东, S=南, W=西
  "kyoku": 1,              // 局数：1-4
  "honba": 0,              // 本场数（连庄次数）
  "kyotaku": 0,            // 供托立直棒数
  "oya": 0,                // 亲家（庄家）玩家ID (0-3)
  "dora_marker": "3m",     // 宝牌指示牌
  "scores": [25000, 25000, 25000, 25000],  // 各玩家分数
  "tehais": [              // 各玩家的初始手牌（13张）
    ["1m", "2m", "3m", "4w", "5w", ...],  // 玩家0的手牌
    ["6p", "7p", ...],                     // 玩家1的手牌
    [...],                                  // 玩家2的手牌
    [...]                                   // 玩家3的手牌
  ]
}

# 摸牌

{
  "type": "tsumo",
  "actor": 0,      // 玩家ID
  "pai": "8s"      // 摸到的牌
}

# 出牌

{
  "type": "dahai",
  "actor": 0,          // 玩家ID
  "pai": "1m",         // 出的牌
  "tsumogiri": false   // 是否摸切（true=摸到立即打出）
}

# 吃（Chi）

{
  "type": "chi",
  "actor": 2,          // 吃的玩家
  "target": 1,         // 被吃的玩家（上家）
  "pai": "5m",         // 吃的牌
  "consumed": ["3m", "4m"]  // 消耗的手牌
}

```

# 训练数据的加载

## FileDatasetsIter

**1. 数据读取层（`populate_buffer` → `GameplayLoader`）**

`GameplayLoader`（来自 Rust 扩展 `libriichi`）负责解析天凤平台的 `.gz` 压缩对局日志，将原始 XML/JSON 格式的牌谱转换为结构化的 Python 对象。`FileDatasetsIter` 调用它的 `load_gz_log_files` 方法批量加载文件。

---

**2. 特征提取层（`game.take_*` 系列方法）**

对每一局游戏，提取以下内容：

| 数据 | 含义 |
|------|------|
| `obs` | 每步的观测特征（玩家视角的牌局状态向量） |
| `invisible_obs` | oracle 模式下的不可见信息（对手手牌等） |
| `actions` / `masks` | 执行的动作及合法动作掩码 |
| `at_kyoku` | 每步所在的局（东一局、南二局等） |
| `dones` | 每步是否是终止步 |

---

**3. 奖励计算层（`RewardCalculator`）**

这是关键的"清洗"步骤之一：

```102:102:mortal/dataloader.py
kyoku_rewards = self.reward_calc.calc_delta_pt(player_id, grp_feature, rank_by_player)
```

利用 GRP（Game Result Predictor）模型计算每局（kyoku）的**差分点数奖励**，将最终对局结果转化为每一步决策的即时反馈信号。

---

**4. 样本组装层（逐步构建 entry）**

```115:126:mortal/dataloader.py
for i in range(game_size):
    entry = [
        obs[i],
        actions[i],
        masks[i],
        steps_to_done[i],
        kyoku_rewards[at_kyoku[i]],
        player_ranks[at_kyoku[i] + 1],
    ]
    if self.oracle:
        entry.insert(1, invisible_obs[i])
    self.buffer.append(entry)
```

将每一步的状态、动作、奖励、排名等组合成一条训练样本。

---

**5. 数据增强与打乱层**

- `augmented=True` 时启用对局的数据增强（如座位旋转）
- `reserve_ratio` 控制跨 batch 保留部分样本以增加多样性
- 每个 epoch 都会对文件列表和 buffer 进行 shuffle

---

**总结**

`FileDatasetsIter` 的本质是一个**流式数据管道**，它将天凤平台的原始牌谱（`.gz` 日志）经过解析、特征化、奖励计算、样本组装、打乱增强等步骤，最终产出 `(obs, action, mask, steps_to_done, reward, rank)` 格式的训练样本，供 PyTorch DataLoader 消费。真正的底层解析工作由 Rust 实现的 `libriichi.dataset.GameplayLoader` 完成，Python 层负责更高层的奖励计算和样本拼装。

# GRP 奖励计算

主要作用

GRP（Game Ranking Predictor）—— 根据当前对局进程，预测最终每位玩家排名结果的概率分布。

[T1, T2, T3, ..., T_n（所有已观察到的局）] → GRU编码 → 直接预测最终排名

这和情感分析模型类似："读完整段评论 → 预测正面/负面"，而不是"预测下一个词"，和词元预测类的不同。

关键代码行

```python

class GRP(nn.Module):
    def __init__(self, hidden_size=64, num_layers=2):
        super().__init__()
        self.rnn = nn.GRU(input_size=GRP_SIZE, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * num_layers, hidden_size * num_layers),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size * num_layers, 24),
        )
        for mod in self.modules():
            mod.to(torch.float64)

        # perms are the permutations of all possible rank-by-player result
        perms = torch.tensor(list(permutations(range(4))))
        perms_t = perms.transpose(0, 1)
        self.register_buffer('perms', perms)     # (24, 4)
        self.register_buffer('perms_t', perms_t) # (4, 24)

    # input: [grand_kyoku, honba, kyotaku, s[0], s[1], s[2], s[3]]
    # grand_kyoku: E1 = 0, S4 = 7, W4 = 11
    # s is 2.5 at E1
    # s[0] is score of player id 0
    def forward(self, inputs: List[Tensor]):
        lengths = torch.tensor([t.shape[0] for t in inputs], dtype=torch.int64)
        inputs = pad_sequence(inputs, batch_first=True)
        packed_inputs = pack_padded_sequence(inputs, lengths, batch_first=True, enforce_sorted=False)
        return self.forward_packed(packed_inputs)

    def forward_packed(self, packed_inputs):
        _, state = self.rnn(packed_inputs)
        state = state.transpose(0, 1).flatten(1)
        logits = self.fc(state)
        return logits

    # (N, 24) -> (N, player, rank_prob)
    def calc_matrix(self, logits: Tensor):
        batch_size = logits.shape[0]
        probs = logits.softmax(-1)
        matrix = torch.zeros(batch_size, 4, 4, dtype=probs.dtype)
        for player in range(4):
            for rank in range(4):
                cond = self.perms_t[player] == rank
                matrix[:, player, rank] = probs[:, cond].sum(-1)
        return matrix

```

## 这种模型的训练方式

答案就在 `populate_buffer` 函数里，你的直觉非常接近，但实现方式更精妙。

### 实际训练方式：枚举所有前缀子序列

```python
for i in range(feature.shape[0]):           # feature.shape[0] = 该场比赛的总小局数
    inputs_seq = torch.as_tensor(feature[:i + 1], dtype=torch.float64)
    self.buffer.append((
        inputs_seq,       # 前 i+1 局的数据
        rank_by_player,   # 最终排名（整场比赛的结果，固定不变）
    ))
```

假设一场比赛打了 8 个小局，它会生成 **8 条训练样本**：

| 样本 | 输入序列 | 标签（目标） |
|---|---|---|
| 样本 1 | `[局1]` | 最终排名 |
| 样本 2 | `[局1, 局2]` | 最终排名 |
| 样本 3 | `[局1, 局2, 局3]` | 最终排名 |
| ... | ... | 最终排名 |
| 样本 8 | `[局1, ..., 局8]` | 最终排名 |

**标签始终是同一个最终排名**，但输入序列长度从 1 到 N 逐渐增长。

---

### 这样训练的意义

损失函数是交叉熵：

```python
loss = F.cross_entropy(logits, labels)
```

模型被迫学会：
- **只看第1局** → 就能给出一个（不太准的）排名预测
- **看完前4局** → 给出更准确的预测
- **看完全部** → 给出最准确的预测

本质上，模型在学习"**以任意进度的对局信息，尽可能准确地预测最终结果**"。这和你描述的思路完全一致——只不过不是分别训练 1 局参数、2 局参数，而是**共享同一套参数**，让模型在不同序列长度下都表现良好，一次性训练完成。

## GRP 奖励计算的完整推演

### 第一层：GRP 模型的输入格式

packed_inputs就是grp_feature

GRP 接收的 `grp_feature` 是每局（kyoku）结束时的游戏状态，每行格式为：

```
[grand_kyoku, honba, kyotaku, s0, s1, s2, s3]
```

假设一局 3 局制的游戏（E1→E2→E3），我们追踪的是 **player_id = 0**：

| 时刻 | grand_kyoku | honba | kyotaku | s0  | s1  | s2  | s3  | 说明 |
|------|------------|-------|---------|-----|-----|-----|-----|------|
| E1后 | 0 | 0 | 0 | 2.5 | 2.5 | 2.5 | 2.5 | 起始均等（25000点） |
| E2后 | 1 | 0 | 0 | 2.8 | 2.3 | 2.5 | 2.4 | 玩家0赢了E1的局 |
| E3后 | 2 | 0 | 0 | 3.2 | 2.1 | 2.4 | 2.3 | 玩家0继续领先 |

最终排名：`rank_by_player = [0, 3, 1, 2]`（玩家0是一位，玩家1是四位）

列的具体含义

| 列索引 | 字段名 | 含义 | 示例值 |
|-------|--------|------|--------|
| `[:, 0]` | `grand_kyoku` | 当前是第几局，E1=0 到 W4=11 | 东一=0, 南一=4 |
| `[:, 1]` | `honba` | 本场数（连庄次数） | 0, 1, 2, ... |
| `[:, 2]` | `kyotaku` | 供托棒数（场上的立直棒） | 0, 1, 2, ... |
| `[:, 3]` | `score[0] / 10000` | 玩家0的点数（以万为单位） | 2.5 = 25000点 |
| `[:, 4]` | `score[1] / 10000` | 玩家1的点数 | 2.5 = 25000点 |
| `[:, 5]` | `score[2] / 10000` | 玩家2的点数 | 2.5 = 25000点 |
| `[:, 6]` | `score[3] / 10000` | 玩家3的点数 | 2.5 = 25000点 |

**时机**：`scores` 是**该局开始时**各玩家的点数，即上一局结束后结算完的状态。所以 `grp_feature[k]` 描述的是第 k 局"开打前"的局面。

**分数含义**：点数除以 10000 是为了数值归一化，东一局开局时四人均为 2.5（即 25000 点）。

**行数**：等于这场游戏打了多少局（通常 8 局，即东南各四局），本供托局不额外增加行，只体现在下一局的 honba 字段里。

---

### 第二层：GRP 的 24 个排列组合

```233:249:mortal/model.py
class GRP(nn.Module):
    def __init__(self, hidden_size=64, num_layers=2):
        super().__init__()
        self.rnn = nn.GRU(input_size=GRP_SIZE, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * num_layers, hidden_size * num_layers),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size * num_layers, 24),
        )
        for mod in self.modules():
            mod.to(torch.float64)

        # perms are the permutations of all possible rank-by-player result
        perms = torch.tensor(list(permutations(range(4))))
        perms_t = perms.transpose(0, 1)
        self.register_buffer('perms', perms)     # (24, 4)
        self.register_buffer('perms_t', perms_t) # (4, 24)
```

GRU 最终输出 **24 个 logits**，对应 4 个玩家所有可能的完整排名结果（4! = 24）：

```
perms[0]  = [0, 1, 2, 3]  → 玩家0一位, 玩家1二位, 玩家2三位, 玩家3四位
perms[1]  = [0, 1, 3, 2]  → 玩家0一位, 玩家1二位, 玩家2四位, 玩家3三位
perms[2]  = [0, 2, 1, 3]  → 玩家0一位, 玩家1三位, 玩家2二位, 玩家3四位
...
perms[23] = [3, 2, 1, 0]  → 玩家0四位, 玩家1三位, 玩家2二位, 玩家3一位
```

---

### 第三层：calc_grp → 将 24 维概率折叠成排名矩阵

```267:276:mortal/model.py
    # (N, 24) -> (N, player, rank_prob)
    def calc_matrix(self, logits: Tensor):
        batch_size = logits.shape[0]
        probs = logits.softmax(-1)
        matrix = torch.zeros(batch_size, 4, 4, dtype=probs.dtype)
        for player in range(4):
            for rank in range(4):
                cond = self.perms_t[player] == rank
                matrix[:, player, rank] = probs[:, cond].sum(-1)
        return matrix
```

`calc_grp` 对每个时刻 t，将前 t 步历史喂给 GRU，得到该时刻的 24 维预测，然后折叠成 `(4, 4)` 矩阵：

```python
# 假设 E1 后（scores均等）softmax后的24个排列概率各约 1/24 ≈ 0.0417
# E2 后（玩家0领先）GRU 感知到优势，调整概率分布
```

以 E2 后为例，计算 `matrix[0, rank]`（玩家0的各排名概率）：

```
matrix[0, 0] = 所有 perms[i][0]==0 的概率之和  → 玩家0是一位的概率
             = P([0,1,2,3]) + P([0,1,3,2]) + P([0,2,1,3]) + P([0,2,3,1]) + P([0,3,1,2]) + P([0,3,2,1])
             ≈ 0.45   (因为玩家0领先，被预测为一位的概率高)

matrix[0, 1] = 玩家0是二位的概率 ≈ 0.30
matrix[0, 2] = 玩家0是三位的概率 ≈ 0.15
matrix[0, 3] = 玩家0是四位的概率 ≈ 0.10
```

---

### 第四层：calc_rank_prob → 构建时序概率序列

```24:32:mortal/reward_calculator.py
    def calc_rank_prob(self, player_id, grp_feature, rank_by_player):
        matrix = self.calc_grp(grp_feature)

        """
        final_ranking 是什么
        这是玩家0实际最终名次的 one-hot 编码，形状 (1, 4)。

        假设玩家0最终得了1st（rank=0）：
            final_ranking = [[1.0, 0.0, 0.0, 0.0]]
        """
        final_ranking = torch.zeros((1, 4), device=self.device)
        final_ranking[0, rank_by_player[player_id]] = 1.

        """
        #            1st    2nd    3rd    4th   ← 名次(列)
       matrix[0] = [[0.40, 0.30, 0.20, 0.10],  # ← 玩家0的各名次概率(行)
                    [0.25, 0.35, 0.25, 0.15],  # ← 玩家1
                    [0.20, 0.20, 0.30, 0.30],  # ← 玩家2
                    [0.15, 0.15, 0.25, 0.45]]  # ← 玩家3
        matrix[:, player_id] 是什么
        假设 player_id = 0，matrix[:, 0] 就是切出玩家0在每一局结束时的排名概率分布：
        matrix[:, 0] 形状: (3, 4)

       # 每行是一局结束时，玩家0各名次的概率
       #         1st   2nd   3rd   4th
        第0局后: [0.40, 0.30, 0.20, 0.10]
        第1局后: [0.50, 0.30, 0.15, 0.05]  # 玩家0形势变好
        第2局后: [0.60, 0.25, 0.10, 0.05]
        

        cat之后
        #         1st    2nd    3rd    4th
             行0: [0.40, 0.30, 0.20, 0.10]  ← 第0局结束后的预测概率
             行1: [0.50, 0.30, 0.15, 0.05]  ← 第1局结束后的预测概率
             行2: [0.60, 0.25, 0.10, 0.05]  ← 第2局结束后的预测概率
             行3: [1.00, 0.00, 0.00, 0.00]  ← 游戏结束，实际名次（确定性）
        """
        rank_prob = torch.cat((matrix[:, player_id], final_ranking))
        if self.uniform_init:
            rank_prob[0, :] = 1 / 4
        return rank_prob
```




把 GRP 在每个局结束时的预测，加上**游戏结束时的实际排名（one-hot）**，组成完整时序：

```
rank_prob = shape (num_kyoku+1, 4)

时刻      一位    二位    三位    四位
─────────────────────────────────────
E1后     0.25   0.25   0.25   0.25   ← 均等，GRP无法预测
E2后     0.45   0.30   0.15   0.10   ← 玩家0领先，GRP提高一位概率
E3后     0.65   0.20   0.10   0.05   ← 玩家0大幅领先
最终     1.00   0.00   0.00   0.00   ← 实际结果：玩家0一位（one-hot）
```

---

### 第五层：calc_delta_pt → 计算差分期望积分

```34:38:mortal/reward_calculator.py
    def calc_delta_pt(self, player_id, grp_feature, rank_by_player):
        rank_prob = self.calc_rank_prob(player_id, grp_feature, rank_by_player)
        exp_pts = rank_prob @ self.pts
        reward = exp_pts[1:] - exp_pts[:-1]
        return reward.cpu().numpy()
```

`pts = [3, 1, -1, -3]`（一位得3分，四位得-3分）

**计算期望积分**（每个时刻的预期得分）：

```
exp_pts[E1后] = 0.25×3 + 0.25×1 + 0.25×(-1) + 0.25×(-3) = 0.00
exp_pts[E2后] = 0.45×3 + 0.30×1 + 0.15×(-1) + 0.10×(-3) = 1.35+0.30-0.15-0.30 = 1.20
exp_pts[E3后] = 0.65×3 + 0.20×1 + 0.10×(-1) + 0.05×(-3) = 1.95+0.20-0.10-0.15 = 1.90
exp_pts[最终] = 1.00×3 + 0×1 + 0×(-1) + 0×(-3)          = 3.00
```

**计算差分奖励**（相邻时刻期望积分的变化量）：

```
reward[E1] = exp_pts[E2后] - exp_pts[E1后] = 1.20 - 0.00 = +1.20
reward[E2] = exp_pts[E3后] - exp_pts[E2后] = 1.90 - 1.20 = +0.70
reward[E3] = exp_pts[最终] - exp_pts[E3后] = 3.00 - 1.90 = +1.10
```

---

### 第六层：奖励如何分配到每一步决策

回到 `dataloader.py`：

```115:122:mortal/dataloader.py
                for i in range(game_size):
                    entry = [
                        obs[i],
                        actions[i],
                        masks[i],
                        steps_to_done[i],
                        kyoku_rewards[at_kyoku[i]],
                        player_ranks[at_kyoku[i] + 1],
                    ]
```

`kyoku_rewards[at_kyoku[i]]` 的意思是：**某一步棋（move i）所属的局（at_kyoku[i]），对应的奖励就是那一局的差分积分**。

```
E1局内的所有决策步  → reward = +1.20（该局让期望积分增加了1.20）
E2局内的所有决策步  → reward = +0.70
E3局内的所有决策步  → reward = +1.10
```

---

### 关键设计思想总结

| 问题 | 解决方案 |
|------|---------|
| 麻将结果要到游戏结束才知道 | GRP 用 GRU 在**每局结束时**预测最终排名分布 |
| 无法给单步分配信用 | 将奖励分配到**同一局内**所有决策步共享 |
| 如何量化"局面改善" | 计算期望积分的**时序差分**，改善→正奖励，恶化→负奖励 |
| 如何定义最终奖励 | 用实际排名的 one-hot 作为最后一个时刻，消除预测误差 |

本质上，GRP 做的是一个**价值评估器**：它不是直接给每一步打分，而是先在每局结束时评估"当前局面下最终拿到各排名的概率"，然后用前后两局期望积分的差值作为该局的奖励信号——这是强化学习中时序差分（TD）思想在麻将场景下的具体应用。


# aux_net的作用
这是一个辅助任务，预测下一步出牌后，玩家在当局结算时的排名。                                                        
                                                                                                                        
  代码追踪                                                                                                              
                                                                                                                        
  训练代码 train.py:240-241：                                                                                           
                                                                                                                        
  next_rank_logits, = aux_net(phi)          # (batch_size, 4) — 4个排名的logits                                         
  next_rank_loss = ce(next_rank_logits, player_ranks)  # 交叉熵损失                                                     
                                                                                                                        
  目标 player_ranks 来自 dataloader.py:105-108：                                                                        
                                                                                                                        
  scores_seq = np.concatenate((grp_feature[:, 3:] * 1e4, [final_scores]))                                               
  rank_by_player_seq = (-scores_seq).argsort(-1, kind='stable').argsort(-1, kind='stable')                              
  player_ranks = rank_by_player_seq[:, player_id]                                                                       
                                                                                                                        
  取值时用了 at_kyoku[i] + 1，即当局结算后的排名：                                                                    
                                                                                                                        
  player_ranks[at_kyoku[i] + 1]   # 注意 +1                                                                             
                                                                                                                        
  含义                                                                                                                  
                                                                                                                        
  ┌──────┬─────────────────────────────────────────┐                                                                    
  │ 项目 │                  说明                   │
  ├──────┼─────────────────────────────────────────┤                                                                    
  │ 输入 │ phi — 当前牌面经 Brain 编码的特征       │
  ├──────┼─────────────────────────────────────────┤
  │ 输出 │ 4 个 logits，对应第 1/2/3/4 名的概率    │                                                                    
  ├──────┼─────────────────────────────────────────┤                                                                    
  │ 目标 │ 当局结算后，玩家的真实排名（0/1/2/3） │                                                                    
  ├──────┼─────────────────────────────────────────┤                                                                    
  │ 损失 │ 交叉熵，分类问题                        │
  └──────┴─────────────────────────────────────────┘                                                                    
                  
  为什么要加这个辅助任务                                                                                                
                  
  phi 是 Brain 和 DQN 共享的编码器输出。AuxNet 和 DQN 都从 phi 出发：                                                   
                  
  obs → Brain → phi ──→ DQN → Q值（主任务）                                                                             
                   └──→ AuxNet → 排名预测（辅助任务）                                                                   
                                                                                                                        
  辅助任务的梯度会回传到                                                                                                
  phi，促使编码器学到对游戏局势有判断力的特征。如果编码器能预测"我接下来会排第几"，说明它已经理解了当前牌面的优劣，这对 
  DQN 预测 Q 值也有帮助。                                                                                               
                  
  最终总损失里，辅助任务乘了一个权重：                                                                                  
   
  loss = dqn_loss + cql_loss * min_q_weight + next_rank_loss * next_rank_weight  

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

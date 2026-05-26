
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


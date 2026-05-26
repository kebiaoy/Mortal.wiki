```python

def train():
    import prelude

    import logging
    import sys
    import os
    import gc
    import gzip
    import json
    import shutil
    import random
    import torch
    from os import path
    from glob import glob
    from datetime import datetime
    from itertools import chain
    from torch import optim, nn
    from torch.amp import GradScaler
    from torch.nn.utils import clip_grad_norm_
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter
    from common import submit_param, parameter_count, drain, filtered_trimmed_lines, tqdm
    from player import TestPlayer
    from dataloader import FileDatasetsIter, worker_init_fn
    from lr_scheduler import LinearWarmUpCosineAnnealingLR
    from model import Brain, DQN, AuxNet
    from libriichi.consts import obs_shape
    from config import config

    # ==================== 配置参数加载 ====================
    version = config['control']['version']

    # 训练模式控制
    online = config['control']['online']  # True=在线训练(从服务器获取数据), False=离线训练(从本地日志)
    batch_size = config['control']['batch_size']  # 批次大小，默认512
    opt_step_every = config['control']['opt_step_every']  # 梯度累积步数，每N个batch更新一次参数
    save_every = config['control']['save_every']  # 每N步保存一次检查点
    test_every = config['control']['test_every']  # 每N步进行一次测试对弈
    submit_every = config['control']['submit_every']  # 在线模式下每N步提交参数到服务器
    test_games = config['test_play']['games']  # 测试对弈的总局数
    
    # 损失函数权重
    min_q_weight = config['cql']['min_q_weight']  # CQL损失权重，用于离线RL防止Q值过估计
    next_rank_weight = config['aux']['next_rank_weight']  # 辅助任务(排名预测)损失权重
    
    # 验证配置一致性
    assert save_every % opt_step_every == 0
    assert test_every % save_every == 0

    # 设备配置
    device = torch.device(config['control']['device'])  # 'cuda' 或 'cpu'
    torch.backends.cudnn.benchmark = config['control']['enable_cudnn_benchmark']  # 优化卷积性能
    enable_amp = config['control']['enable_amp']  # 是否启用混合精度训练(AMP)
    enable_compile = config['control']['enable_compile']  # 是否启用torch.compile优化

    # 环境参数
    pts = config['env']['pts']  # 排名对应的点数，如 [90, 45, 0, -135] 对应一二三四名
    gamma = config['env']['gamma']  # 折扣因子，默认0.99，用于计算未来奖励的现值
    
    # 数据集配置
    file_batch_size = config['dataset']['file_batch_size']  # 每次加载的文件批次大小
    reserve_ratio = config['dataset']['reserve_ratio']  # 保留数据的比例（用于经验回放）
    num_workers = config['dataset']['num_workers']  # DataLoader的工作进程数
    num_epochs = config['dataset']['num_epochs']  # 遍历数据集的轮数
    enable_augmentation = config['dataset']['enable_augmentation']  # 是否启用数据增强（镜像对称）
    augmented_first = config['dataset']['augmented_first']  # 是否先使用增强数据

    # 优化器配置
    eps = config['optim']['eps']  # AdamW的epsilon参数，防止除零
    betas = config['optim']['betas']  # AdamW的beta参数，动量系数
    weight_decay = config['optim']['weight_decay']  # L2正则化系数
    max_grad_norm = config['optim']['max_grad_norm']  # 梯度裁剪阈值，防止梯度爆炸

    # ==================== 模型初始化 ====================
    # Brain: 状态编码器，将观测状态转换为特征向量φ
    mortal = Brain(version=version, **config['resnet']).to(device)
    
    # DQN: Q网络，计算每个合法动作的Q值
    dqn = DQN(version=version).to(device)
    
    # AuxNet: 辅助网络，预测最终排名（多任务学习）
    aux_net = AuxNet((4,)).to(device)  # 输出4维logits，对应4个排名的概率
    
    all_models = (mortal, dqn, aux_net)
    
    # 可选：使用torch.compile加速（PyTorch 2.0+）
    if enable_compile:
        for m in all_models:
            m.compile()

    logging.info(f'version: {version}')
    logging.info(f'obs shape: {obs_shape(version)}')
    logging.info(f'mortal params: {parameter_count(mortal):,}')
    logging.info(f'dqn params: {parameter_count(dqn):,}')
    logging.info(f'aux params: {parameter_count(aux_net):,}')

    # 冻结BatchNorm的统计量（防止训练时BN统计量漂移）
    mortal.freeze_bn(config['freeze_bn']['mortal'])

    # ==================== 优化器配置（分组权重衰减）====================
    # 对Linear和Conv层的weight应用权重衰减，bias和BN层不应用
    decay_params = []  # 需要权重衰减的参数
    no_decay_params = []  # 不需要权重衰减的参数
    
    for model in all_models:
        params_dict = {}
        to_decay = set()
        for mod_name, mod in model.named_modules():
            for name, param in mod.named_parameters(prefix=mod_name, recurse=False):
                params_dict[name] = param
                # 仅对Linear和Conv层的weight应用权重衰减
                if isinstance(mod, (nn.Linear, nn.Conv1d)) and name.endswith('weight'):
                    to_decay.add(name)
        decay_params.extend(params_dict[name] for name in sorted(to_decay))
        no_decay_params.extend(params_dict[name] for name in sorted(params_dict.keys() - to_decay))
    
    # 参数分组：一组有权重衰减，一组没有
    param_groups = [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params},  # bias和BN层，weight_decay=0
    ]
    
    # 使用AdamW优化器，初始学习率为1（实际学习率由scheduler控制）
    optimizer = optim.AdamW(param_groups, lr=1, weight_decay=0, betas=betas, eps=eps)
    
    # 学习率调度器：线性warmup + 余弦退火
    scheduler = LinearWarmUpCosineAnnealingLR(optimizer, **config['optim']['scheduler'])
    
    # 混合精度训练的梯度缩放器
    scaler = GradScaler(device.type, enabled=enable_amp)
    
    # 测试对弈播放器
    test_player = TestPlayer()
    
    # 最佳性能记录
    best_perf = {
        'avg_rank': 4.,   # 平均排名（越低越好）
        'avg_pt': -135.,  # 平均点数（越高越好）
    }

    # ==================== 加载之前的训练状态（断点续训）====================
    steps = 0  # 总训练步数
    state_file = config['control']['state_file']  # 检查点文件路径
    best_state_file = config['control']['best_state_file']  # 最佳模型文件路径
    
    if path.exists(state_file):
        state = torch.load(state_file, weights_only=True, map_location=device)
        timestamp = datetime.fromtimestamp(state['timestamp']).strftime('%Y-%m-%d %H:%M:%S')
        logging.info(f'loaded: {timestamp}')
        
        # 恢复模型参数
        mortal.load_state_dict(state['mortal'])
        dqn.load_state_dict(state['current_dqn'])
        aux_net.load_state_dict(state['aux_net'])
        
        # 如果是离线模式或之前是在线模式，恢复优化器状态
        if not online or state['config']['control']['online']:
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
        
        # 恢复梯度缩放器、性能记录和步数
        scaler.load_state_dict(state['scaler'])
        best_perf = state['best_perf']
        steps = state['steps']

    # 清空初始梯度
    optimizer.zero_grad(set_to_none=True)
    
    # 损失函数
    mse = nn.MSELoss()  # 均方误差，用于DQN损失
    ce = nn.CrossEntropyLoss()  # 交叉熵，用于排名预测损失

    if device.type == 'cuda':
        logging.info(f'device: {device} ({torch.cuda.get_device_name(device)})')
    else:
        logging.info(f'device: {device}')

    # 在线模式下，初始提交参数到服务器
    if online:
        submit_param(mortal, dqn, is_idle=True)
        logging.info('param has been submitted')

    # TensorBoard日志记录器
    writer = SummaryWriter(config['control']['tensorboard_dir'])
    
    # 训练统计信息
    stats = {
        'dqn_loss': 0,        # DQN损失累计
        'cql_loss': 0,        # CQL损失累计
        'next_rank_loss': 0,  # 排名预测损失累计
    }
    
    # 用于记录Q值分布（降低采样率以减少TensorBoard文件大小）
    all_q = torch.zeros((save_every, batch_size), device=device, dtype=torch.float32)
    all_q_target = torch.zeros((save_every, batch_size), device=device, dtype=torch.float32)
    idx = 0  # 当前在save_every窗口中的索引

    # ==================== 训练一个epoch ====================
    def train_epoch():
        nonlocal steps
        nonlocal idx

        # --- 准备玩家名称列表（用于过滤数据）---
        player_names = []
        if online:
            # 在线模式：从服务器获取训练数据
            player_names = ['trainee']
            dirname = drain()  # 从服务器拉取数据到本地目录
            file_list = list(map(lambda p: path.join(dirname, p), os.listdir(dirname)))
        else:
            # 离线模式：从本地日志文件构建数据集
            player_names_set = set()
            for filename in config['dataset']['player_names_files']:
                with open(filename) as f:
                    player_names_set.update(filtered_trimmed_lines(f))
            player_names = list(player_names_set)
            logging.info(f'loaded {len(player_names):,} players')

            # 构建或加载文件索引
            file_index = config['dataset']['file_index']
            if path.exists(file_index):
                index = torch.load(file_index, weights_only=True)
                file_list = index['file_list']
            else:
                logging.info('building file index...')
                file_list = []
                for pat in config['dataset']['globs']:
                    file_list.extend(glob(pat, recursive=True))
                
                # 如果指定了玩家名称，过滤只包含这些玩家的日志
                if len(player_names_set) > 0:
                    filtered = []
                    for filename in tqdm(file_list, unit='file'):
                        with gzip.open(filename, 'rt') as f:
                            start = json.loads(next(f))
                            if not set(start['names']).isdisjoint(player_names_set):
                                filtered.append(filename)
                    file_list = filtered
                
                file_list.sort(reverse=True)  # 按文件名排序（通常是时间戳）
                torch.save({'file_list': file_list}, file_index)
        
        logging.info(f'file list size: {len(file_list):,}')

        # 计算距离下次测试对弈还有多少步
        before_next_test_play = (test_every - steps % test_every) % test_every
        logging.info(f'total steps: {steps:,} (~{before_next_test_play:,})')

        # 多worker时需要打乱文件列表
        if num_workers > 1:
            random.shuffle(file_list)
        
        # 创建数据集迭代器
        file_data = FileDatasetsIter(
            version = version,
            file_list = file_list,
            pts = pts,
            file_batch_size = file_batch_size,
            reserve_ratio = reserve_ratio,
            player_names = player_names,
            num_epochs = num_epochs,
            enable_augmentation = enable_augmentation,
            augmented_first = augmented_first,
        )
        
        # 创建DataLoader
        data_loader = iter(DataLoader(
            dataset = file_data,
            batch_size = batch_size,
            drop_last = False,  # 保留最后一个不完整的batch
            num_workers = num_workers,
            pin_memory = True,  # 加速CPU到GPU的数据传输
            worker_init_fn = worker_init_fn,  # 每个worker初始化函数
        ))

        # 用于存储不足一个batch的剩余数据
        remaining_obs = []
        remaining_actions = []
        remaining_masks = []
        remaining_steps_to_done = []
        remaining_kyoku_rewards = []
        remaining_player_ranks = []
        remaining_bs = 0  # 剩余数据的总batch size
        
        # 进度条
        pb = tqdm(total=save_every, desc='TRAIN', initial=steps % save_every)

        # ==================== 训练单个batch的核心函数 ====================
        def train_batch(obs, actions, masks, steps_to_done, kyoku_rewards, player_ranks):
            """
            训练单个batch
            
            输入数据格式：
            --------------
            obs: Tensor[batch_size, C, 34]
                - 观测状态，C是通道数（取决于version）
                - 包含手牌、河牌、副露等公开信息
                - 例如version=4时，C约为70+
            
            actions: Tensor[batch_size]
                - 实际采取的动作索引（0到ACTION_SPACE-1）
                - 作为监督学习的label
                - 动作空间包括：立直、荣和、自摸、弃牌(34种)、吃(多种)、碰、杠等
            
            masks: Tensor[batch_size, ACTION_SPACE]
                - 合法动作掩码，bool类型
                - masks[i, j] = True 表示第i个样本的第j个动作是合法的
                - 用于屏蔽非法动作的Q值
            
            steps_to_done: Tensor[batch_size]
                - 距离本局结束的步数（int64）
                - 用于计算折扣因子 γ^n
                - 例如：还有10步结束，则steps_to_done=10
            
            kyoku_rewards: Tensor[batch_size]
                - 本场况的ΔPT奖励（float64转float32）
                - ΔPT = E[PT_{t+1}] - E[PT_t]，期望点数的变化
                - PT (Point) 根据排名计算：[90, 45, 0, -135]
            
            player_ranks: Tensor[batch_size]
                - 玩家的最终排名（0, 1, 2, 3 对应 1, 2, 3, 4名）
                - 用于辅助任务的label
            
            输出：
            -----
            无直接输出，但会：
            1. 更新模型参数
            2. 记录训练统计信息
            3. 定期保存检查点和TensorBoard日志
            """
            nonlocal steps
            nonlocal idx
            nonlocal pb

            # --- 数据转移到GPU并转换类型 ---
            obs = obs.to(dtype=torch.float32, device=device)
            actions = actions.to(dtype=torch.int64, device=device)
            masks = masks.to(dtype=torch.bool, device=device)
            steps_to_done = steps_to_done.to(dtype=torch.int64, device=device)
            kyoku_rewards = kyoku_rewards.to(dtype=torch.float64, device=device)
            player_ranks = player_ranks.to(dtype=torch.int64, device=device)
            
            # 验证：所选动作必须是合法的
            assert masks[range(batch_size), actions].all()

            # --- 计算Q-target（蒙特卡洛回报）---
            # MC return = γ^n * reward
            # n = steps_to_done（到终局的步数）
            # reward = kyoku_rewards（ΔPT）
            q_target_mc = gamma ** steps_to_done * kyoku_rewards
            q_target_mc = q_target_mc.to(torch.float32)  # 转为float32以匹配Q值

            # --- 前向传播 ---
            with torch.autocast(device.type, enabled=enable_amp):  # 混合精度
                # 1. 编码状态：obs → φ
                phi = mortal(obs)  # phi shape: [batch_size, 1024]
                
                # 2. 计算Q值：φ → Q(s, a) for all valid actions
                q_out = dqn(phi, masks)  # q_out shape: [batch_size, ACTION_SPACE]
                
                # 3. 取出实际动作的Q值
                q = q_out[range(batch_size), actions]  # q shape: [batch_size]
                
                # 4. 计算DQN损失：MSE(Q(s,a), MC target)
                dqn_loss = 0.5 * mse(q, q_target_mc)
                
                # 5. 计算CQL损失（仅离线模式）
                cql_loss = 0
                if not online:
                    # CQL: 最小化 logsumexp(Q) - E[Q(s,a)]
                    # 目的：压低所有动作的Q值，防止对未见动作的过估计
                    cql_loss = q_out.logsumexp(-1).mean() - q.mean()

                # 6. 辅助任务：预测最终排名
                next_rank_logits, = aux_net(phi)  # logits shape: [batch_size, 4]
                next_rank_loss = ce(next_rank_logits, player_ranks)  # CrossEntropy

                # 7. 总损失 = DQN + λ*CQL + μ*Rank
                loss = sum((
                    dqn_loss,
                    cql_loss * min_q_weight,
                    next_rank_loss * next_rank_weight,
                ))
            
            # --- 反向传播（梯度累积）---
            # 除以opt_step_every实现梯度累积
            scaler.scale(loss / opt_step_every).backward()

            # --- 记录统计信息（不参与梯度计算）---
            with torch.inference_mode():
                stats['dqn_loss'] += dqn_loss
                if not online:
                    stats['cql_loss'] += cql_loss
                stats['next_rank_loss'] += next_rank_loss
                
                # 记录Q值和target（用于TensorBoard可视化）
                all_q[idx] = q
                all_q_target[idx] = q_target_mc

            steps += 1
            idx += 1
            
            # --- 优化器步进（每opt_step_every步更新一次）---
            if idx % opt_step_every == 0:
                # 梯度裁剪（防止梯度爆炸）
                if max_grad_norm > 0:
                    scaler.unscale_(optimizer)  # 反缩放梯度以便裁剪
                    params = chain.from_iterable(g['params'] for g in optimizer.param_groups)
                    clip_grad_norm_(params, max_grad_norm)
                
                # 更新参数
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)  # 清空梯度
            
            # 更新学习率
            scheduler.step()
            pb.update(1)

            # --- 在线模式：定期提交参数到服务器 ---
            if online and steps % submit_every == 0:
                submit_param(mortal, dqn, is_idle=False)
                logging.info('param has been submitted')

            # --- 定期保存和评估 ---
            if steps % save_every == 0:
                pb.close()

                # 降采样Q值数据以减少TensorBoard文件大小（每128个取1个）
                all_q_1d = all_q.cpu().numpy().flatten()[::128]
                all_q_target_1d = all_q_target.cpu().numpy().flatten()[::128]

                # 记录损失到TensorBoard
                writer.add_scalar('loss/dqn_loss', stats['dqn_loss'] / save_every, steps)
                if not online:
                    writer.add_scalar('loss/cql_loss', stats['cql_loss'] / save_every, steps)
                writer.add_scalar('loss/next_rank_loss', stats['next_rank_loss'] / save_every, steps)
                
                # 记录超参数
                writer.add_scalar('hparam/lr', scheduler.get_last_lr()[0], steps)
                
                # 记录Q值分布
                writer.add_histogram('q_predicted', all_q_1d, steps)
                writer.add_histogram('q_target', all_q_target_1d, steps)
                writer.flush()

                # 重置统计信息
                for k in stats:
                    stats[k] = 0
                idx = 0

                # 记录训练进度
                before_next_test_play = (test_every - steps % test_every) % test_every
                logging.info(f'total steps: {steps:,} (~{before_next_test_play:,})')

                # --- 保存检查点 ---
                state = {
                    'mortal': mortal.state_dict(),       # Brain参数
                    'current_dqn': dqn.state_dict(),     # DQN参数
                    'aux_net': aux_net.state_dict(),     # AuxNet参数
                    'optimizer': optimizer.state_dict(), # 优化器状态
                    'scheduler': scheduler.state_dict(), # 学习率调度器状态
                    'scaler': scaler.state_dict(),       # 梯度缩放器状态
                    'steps': steps,                      # 当前步数
                    'timestamp': datetime.now().timestamp(),  # 时间戳
                    'best_perf': best_perf,              # 最佳性能
                    'config': config,                    # 配置信息
                }
                torch.save(state, state_file)

                # 如果还没到submit_every，再次提交参数
                if online and steps % submit_every != 0:
                    submit_param(mortal, dqn, is_idle=False)
                    logging.info('param has been submitted')

                # --- 测试对弈（每test_every步）---
                if steps % test_every == 0:
                    # 进行测试对弈（切换到eval模式）
                    stat = test_player.test_play(test_games // 4, mortal, dqn, device)
                    
                    # 切换回train模式
                    mortal.train()
                    dqn.train()

                    # 计算平均点数（仅用于显示，不参与训练决策）
                    avg_pt = stat.avg_pt([90, 45, 0, -135])
                    
                    # 判断是否打破记录：点数更高且排名更低
                    better = avg_pt >= best_perf['avg_pt'] and stat.avg_rank <= best_perf['avg_rank']
                    
                    if better:
                        past_best = best_perf.copy()
                        best_perf['avg_pt'] = avg_pt
                        best_perf['avg_rank'] = stat.avg_rank

                    # 记录测试结果
                    logging.info(f'avg rank: {stat.avg_rank:.6}')
                    logging.info(f'avg pt: {avg_pt:.6}')
                    
                    # 基础指标
                    writer.add_scalar('test_play/avg_ranking', stat.avg_rank, steps)
                    writer.add_scalar('test_play/avg_pt', avg_pt, steps)
                    
                    # 排名分布
                    writer.add_scalars('test_play/ranking', {
                        '1st': stat.rank_1_rate,
                        '2nd': stat.rank_2_rate,
                        '3rd': stat.rank_3_rate,
                        '4th': stat.rank_4_rate,
                    }, steps)
                    
                    # 行为统计
                    writer.add_scalars('test_play/behavior', {
                        'agari': stat.agari_rate,      # 和牌率
                        'houjuu': stat.houjuu_rate,    # 放铳率
                        'fuuro': stat.fuuro_rate,      # 副露率
                        'riichi': stat.riichi_rate,    # 立直率
                    }, steps)
                    
                    # 和牌点数
                    writer.add_scalars('test_play/agari_point', {
                        'overall': stat.avg_point_per_agari,          # 平均和牌点数
                        'riichi': stat.avg_point_per_riichi_agari,    # 立直和牌点数
                        'fuuro': stat.avg_point_per_fuuro_agari,      # 副露和牌点数
                        'dama': stat.avg_point_per_dama_agari,        # 默听和牌点数
                    }, steps)
                    
                    # 放铳点数
                    writer.add_scalar('test_play/houjuu_point', stat.avg_point_per_houjuu, steps)
                    
                    # 每局平均点数
                    writer.add_scalar('test_play/point_per_round', stat.avg_point_per_round, steps)
                    
                    # 关键回合统计
                    writer.add_scalars('test_play/key_step', {
                        'agari_jun': stat.avg_agari_jun,      # 平均和牌巡目
                        'houjuu_jun': stat.avg_houjuu_jun,    # 平均放铳巡目
                        'riichi_jun': stat.avg_riichi_jun,    # 平均立直巡目
                    }, steps)
                    
                    # 立直相关统计
                    writer.add_scalars('test_play/riichi', {
                        'agari_after_riichi': stat.agari_rate_after_riichi,    # 立直后和牌率
                        'houjuu_after_riichi': stat.houjuu_rate_after_riichi,  # 立直后放铳率
                        'chasing_riichi': stat.chasing_riichi_rate,            # 追立率
                        'riichi_chased': stat.riichi_chased_rate,              # 被追立率
                    }, steps)
                    
                    # 立直收益
                    writer.add_scalar('test_play/riichi_point', stat.avg_riichi_point, steps)
                    
                    # 副露相关统计
                    writer.add_scalars('test_play/fuuro', {
                        'agari_after_fuuro': stat.agari_rate_after_fuuro,    # 副露后和牌率
                        'houjuu_after_fuuro': stat.houjuu_rate_after_fuuro,  # 副露后放铳率
                    }, steps)
                    writer.add_scalar('test_play/fuuro_num', stat.avg_fuuro_num, steps)
                    writer.add_scalar('test_play/fuuro_point', stat.avg_fuuro_point, steps)
                    
                    writer.flush()

                    # --- 如果打破记录，保存最佳模型 ---
                    if better:
                        torch.save(state, state_file)
                        logging.info(
                            'a new record has been made, '
                            f'pt: {past_best["avg_pt"]:.4} -> {best_perf["avg_pt"]:.4}, '
                            f'rank: {past_best["avg_rank"]:.4} -> {best_perf["avg_rank"]:.4}, '
                            f'saving to {best_state_file}'
                        )
                        shutil.copy(state_file, best_state_file)
                    
                    # 在线模式的已知bug：进程会卡住，所以直接退出
                    if online:
                        sys.exit(0)
                
                # 重置进度条
                pb = tqdm(total=save_every, desc='TRAIN')

        # ==================== 数据迭代主循环 ====================
        for obs, actions, masks, steps_to_done, kyoku_rewards, player_ranks in data_loader:
            bs = obs.shape[0]
            
            # 如果batch不完整，存入缓冲区
            if bs != batch_size:
                remaining_obs.append(obs)
                remaining_actions.append(actions)
                remaining_masks.append(masks)
                remaining_steps_to_done.append(steps_to_done)
                remaining_kyoku_rewards.append(kyoku_rewards)
                remaining_player_ranks.append(player_ranks)
                remaining_bs += bs
                continue
            
            # 训练完整batch
            train_batch(obs, actions, masks, steps_to_done, kyoku_rewards, player_ranks)

        # ==================== 处理剩余的不足batch数据 ====================
        remaining_batches = remaining_bs // batch_size
        if remaining_batches > 0:
            # 拼接所有剩余数据
            obs = torch.cat(remaining_obs, dim=0)
            actions = torch.cat(remaining_actions, dim=0)
            masks = torch.cat(remaining_masks, dim=0)
            steps_to_done = torch.cat(remaining_steps_to_done, dim=0)
            kyoku_rewards = torch.cat(remaining_kyoku_rewards, dim=0)
            player_ranks = torch.cat(remaining_player_ranks, dim=0)
            
            # 按batch_size切分并训练
            start = 0
            end = batch_size
            while end <= remaining_bs:
                train_batch(
                    obs[start:end],
                    actions[start:end],
                    masks[start:end],
                    steps_to_done[start:end],
                    kyoku_rewards[start:end],
                    player_ranks[start:end],
                )
                start = end
                end += batch_size
        
        pb.close()

        # epoch结束时提交参数（在线模式）
        if online:
            submit_param(mortal, dqn, is_idle=True)
            logging.info('param has been submitted')

    # ==================== 主训练循环 ====================
    while True:
        train_epoch()
        gc.collect()  # 垃圾回收
        # torch.cuda.empty_cache()  # 可选：清空CUDA缓存
        # torch.cuda.synchronize()  # 可选：同步CUDA操作
        
        if not online:
            # 离线模式：只运行一个epoch，便于控制
            break

def main():
    """
    主函数：处理在线模式的子进程包装
    
    在线模式存在一个已知bug：在train()函数末尾调用sys.exit(0)时会卡住。
    解决方案：在主进程中启动子进程进行训练，子进程退出后重启。
    """
    import os
    import sys
    import time
    from subprocess import Popen
    from config import config

    # 环境变量键名：标记是否为子进程
    is_sub_proc_key = 'MORTAL_IS_SUB_PROC'
    
    online = config['control']['online']
    
    # 离线模式或非子进程：直接训练
    if not online or os.environ.get(is_sub_proc_key, '0') == '1':
        train()
        return

    # 在线模式：启动子进程进行训练
    cmd = (sys.executable, __file__)
    env = {
        is_sub_proc_key: '1',  # 标记为子进程
        **os.environ.copy(),
    }
    
    # 无限循环：子进程退出后重启
    while True:
        child = Popen(
            cmd,
            stdin = sys.stdin,
            stdout = sys.stdout,
            stderr = sys.stderr,
            env = env,
        )
        if (code := child.wait()) != 0:
            sys.exit(code)  # 非正常退出则传递退出码
        time.sleep(3)  # 等待3秒后重启

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass  # 优雅退出

```
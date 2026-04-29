import copy
import gc
import importlib.util
import os
import random
import argparse
import sys
import time
from datetime import datetime
import warnings

import numpy as np

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import torch
from torch.utils.tensorboard import SummaryWriter
import env
from MATD3 import MATD3Agent
# from Game import GameAgent
from CooperativeGame import CooperativeGameAgent
from SHAQ import SHAQAgent
from SQDDPG import SQDDPGAgent
from DIPO import DIPORepoAgent
from debug_utils import debug_print


class Args:

    def __init__(self):
        # 命令行参数解析
        parser = argparse.ArgumentParser(description='Reinforcement Learning Algo')
        parser.add_argument('-a', '--algorithm', type=str, default='DIPO-Repo',
                            choices=['MATD3', 'CG-MATD3', 'SHAQ', 'SQDDPG', 'DIPO-Repo'],
                            help='Algorithm to use')
        parser.add_argument('-l', '--use_lstm', type=int, default=0,
                            help='Use LSTM (1 for True, 0 for False)')
        parser.add_argument('-n', '--n_agents', '-num_agent', dest='n_agents', type=int, default=5,
                            help='Number of agents')
        parser.add_argument('-e', '--episode', type=int, default=3000,
                            help='Number of episodes')
        parser.add_argument('-s', '--noise_scene', type=int, default=0, choices=[0, 1, 2, 3, 4],
                            help='Noise scene: 0=None, 1=Noise, 2=Skew, 3=Undulation, 4=All')
        parser.add_argument('-q', '--sequential', type=int, default=0,
                            help='Sequential sampling instead of random replay (1 for True, 0 for False)')
        
        # --- DIPO Arguments ---
        parser.add_argument('--lr_diffusion', type=float, default=3e-4)      
        parser.add_argument('--lr_action', type=float, default=0.2)    
        parser.add_argument('--noise_ratio', type=float, default=1.0)     
        parser.add_argument('--n_timesteps', type=int, default=40)   
        parser.add_argument('--action_gradient_steps', type=int, default=20) 
        parser.add_argument('--dipo_ratio', type=float, default=0.1) 
        
        args, _ = parser.parse_known_args()

        # 智能体参数
        self.seed = 42
        self.n_agents: int = args.n_agents
        self.noise_scene: int = args.noise_scene
        
        # 根据场景设置扰动开关
        self.enable_noise = False
        self.enable_skew = False
        self.enable_undulation = False
        
        if self.noise_scene == 1:
            self.enable_noise = True
        elif self.noise_scene == 2:
            self.enable_skew = True
        elif self.noise_scene == 3:
            self.enable_undulation = True
        elif self.noise_scene == 4:
            self.enable_noise = True
            self.enable_skew = True
            self.enable_undulation = True

        self.local_state_dim = 1
        self.global_state_dim = self.n_agents
        self.action_dim = 1
        self.n_actions: int = 1
        self.action_bounds = (7, 9)

        self.algorithm = args.algorithm
        self.use_lstm = bool(args.use_lstm)
        self.sequential_sample = bool(args.sequential)

        valid_algos = ['MATD3', 'CG-MATD3', 'SHAQ', 'SQDDPG', 'DIPO-Repo']
        for arg in sys.argv:
            clean_arg = arg.lstrip('-')
            if clean_arg in valid_algos:
                self.algorithm = clean_arg
            if arg == '-1':
                self.use_lstm = True
            if arg == '-0':
                self.use_lstm = False
            if arg == '-seq':
                self.sequential_sample = True
            
            # 支持像 -7 这样的简写来指定智能体数量
            if arg.startswith('-') and clean_arg.isdigit() and clean_arg not in ['0', '1']:
                 # 排除 -0 和 -1，因为它们是 LSTM 开关
                 self.n_agents = int(clean_arg)
                 self.global_state_dim = self.n_agents

        if self.use_lstm:
            self.seq_len = 5  # LSTM时序长度
        else:
            self.seq_len = 1  # 非LSTM时序长度

        self.noise_params = {
            'policy': 0.5,
            'clip': 0.8,
        }

        # 算法参数
        self.target_net_iteration: int = 2
        self.gamma: float = 0.99
        self.tau: float = 0.005
        self.shapley_sample_times: int = 10
        self.learning_rates = {
            'actor': 3e-4,
            'critic': 3e-4,
            'alliance': 3e-4,
            'diffusion': args.lr_diffusion, # DIPO专用
            'action': args.lr_action     # DIPO专用
        }

        # SHAQ parameters
        self.n_discrete_actions = 11

        # DIPO parameters
        self.policy_type = 'Diffusion'  # Options: 'Diffusion', 'MLP'
        self.noise_ratio = args.noise_ratio
        self.beta_schedule = 'cosine'
        self.n_timesteps = args.n_timesteps
        self.action_gradient_steps = args.action_gradient_steps
        self.ratio = args.dipo_ratio
        self.ac_grad_norm = 0.8 # Actor Critic的梯度的截断标准
        self.update_actor_target_every = 1

        # 内存和批次参数
        self.memory_capacity: int = 100
        self.batch_size: int = 256

        # 训练循环参数
        self.episode: int = args.episode
        self.step: int = 10  # 每个episode的步数
        self.frequency: int = 100


def get_timestamp(args: Args) -> str:
    """生成带时序标识的时间戳"""
    base_name = f"{args.n_agents}-agent-{datetime.now():%m-%d_%H-%M-%S}-lstm-{args.use_lstm}-{args.algorithm}"
    if args.noise_scene == 0:
        return base_name
    
    scene_names = {
        1: "Noise",
        2: "Skew",
        3: "Undulation",
        4: "All"
    }
    return f"{base_name}-Scene{args.noise_scene}({scene_names.get(args.noise_scene, 'Unknown')})"


def get_agent_class(algorithm: str):
    """获取智能体类并验证算法有效性"""
    agent_map = {
        "MATD3": MATD3Agent,
        "CG-MATD3": CooperativeGameAgent,
        "SHAQ": SHAQAgent,
        "SQDDPG": SQDDPGAgent,
        "DIPO-Repo": DIPORepoAgent,
    }
    if algorithm not in agent_map:
        raise ValueError(f"无效算法，请从 {list(agent_map.keys())} 中选择")
    return agent_map[algorithm]


class NetworkManager:
    def __init__(self, num_agents, local_state_dim, global_state_dim, action_dim, action_bounds, with_mask, device, use_lstm=True):
        self.num_agents = num_agents
        self.device = device
        self.use_lstm = use_lstm
        self.networks = {}

        # 初始化每个智能体的网络（适配LSTM模型）
        for i in range(num_agents):
            self.networks[i] = self._create_network(
                local_state_dim, global_state_dim, action_dim,
                action_bounds, with_mask, device
            )

    def _create_network(self, local_state_dim, global_state_dim, action_dim, action_bounds, with_mask, device):
        from model import Actor, Critic, Alliance

        actor = Actor(
            state_dim=local_state_dim,
            action_min=action_bounds[0],
            action_max=action_bounds[1],
            lstm_state_width=32,
            use_lstm=self.use_lstm
        ).to(device)

        critic = Critic(
            state_dim=global_state_dim,
            action_dim=action_dim,
            num_agents=self.num_agents,
            with_mask=with_mask,
            lstm_state_width=32,
            use_lstm=self.use_lstm
        ).to(device)

        # 创建优化器
        actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)

        networks = {
            'actor': actor,
            'actor_target': copy.deepcopy(actor),
            'critic': critic,
            'critic_target': copy.deepcopy(critic),
            'actor_optimizer': actor_optimizer,
            'critic_optimizer': critic_optimizer,
        }

        # 联盟网络（CooperativeGame需要）
        if with_mask:
            alliance = Alliance(
                all_state_dim=global_state_dim,
                num_agent=self.num_agents,
                use_lstm=self.use_lstm
            ).to(device)
            alliance_optimizer = torch.optim.Adam(alliance.parameters(), lr=3e-4)
            networks.update({
                'alliance': alliance,
                'alliance_target': copy.deepcopy(alliance),
                'alliance_optimizer': alliance_optimizer
            })

        return networks

    def get_networks(self, agent_id):
        """获取指定智能体的网络"""
        return self.networks[agent_id]


def main():
    args = Args()
    # 固定随机种子
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 初始化路径和日志
    timestamp = get_timestamp(args)
    paths = {
        'log': f"./reward/{timestamp}/",
        'model': f"./weight/{timestamp}/"
    }
    os.makedirs(paths['model'], exist_ok=True)
    writer = SummaryWriter(log_dir=paths['log'])

    # 设备配置
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("强调制：必须使用 CUDA (GPU)，但在当前环境中不可用！")
    device = torch.device("cuda")
    debug_print(f"使用设备: {device}")

    # 环境和智能体初始化
    env_instance = env.MultiAgentEnv(
        box_num=args.n_agents, 
        render=False, 
        enable_noise=args.enable_noise,
        enable_skew=args.enable_skew,
        enable_undulation=args.enable_undulation
    )
    agent_class = get_agent_class(args.algorithm)
    with_mask = args.algorithm == "CG-MATD3" or args.algorithm == "CG_LSTM_MATD3"

    # 网络管理器
    network_manager = NetworkManager(
        num_agents=args.n_agents,
        local_state_dim=args.local_state_dim,
        global_state_dim=args.global_state_dim,
        action_dim=args.action_dim,
        action_bounds=args.action_bounds,
        with_mask=with_mask,
        device=device,
        use_lstm=args.use_lstm
    )

    def init_agents():
        """初始化智能体"""
        agents = [
            agent_class(
                local_state_dim=args.local_state_dim,
                global_state_dim=args.global_state_dim,
                action_dim=env_instance.action_dim,
                args=args,
                device=device,
                agent_id=i,
                network_manager=network_manager,
                seq_len=args.seq_len
            )
            for i in range(args.n_agents)
        ]
        # 建立智能体间引用
        for agent in agents:
            agent.all_agents = agents
        return agents

    # 初始化多智能体
    multi_agent = init_agents()

    # (此处已移除原来的参数量计算代码，将在Episode 1010统一打印)

    # 加载已有模型（如果存在）
    for i in range(args.n_agents):
        model_files = {
            'actor': paths['model'] + f'actor_{i}',
            'critic': paths['model'] + f'critic_{i}',
            'alliance': paths['model'] + f'alliance_{i}'
        }
        if os.path.exists(model_files['actor'] + '.pt'):
            multi_agent[i].load_model(model_files['actor'], model_files['critic'], model_files['alliance'])

            if args.algorithm in ["DIPO-Repo"]:
                multi_agent[i].load_experience(paths['model'] + f'experience_{i}.npy')
            
    # 训练循环
    i_episode = 0
    start_recording_episode = 1000  # 开始记录日志的episode
    recording_offset = start_recording_episode

    while i_episode < args.episode:
        env_instance.reset()
        for i, agent in enumerate(multi_agent):
            if args.algorithm == "SHAQ":
                agent.q_net.reset_lstm_state(batch_size=1)
            elif args.algorithm == "SQDDPG":
                # SQDDPG shared net reset
                if i == 0: 
                     agent.global_network.reset_lstm_state(batch_size=1)
            elif args.algorithm in ["DIPO-Repo"]:
                if hasattr(agent.actor, 'reset_lstm_state'):
                    agent.actor.reset_lstm_state(batch_size=1)
            else:
                agent.networks['actor']['main'].reset_lstm_state(batch_size=1)
                agent.networks['critic']['main'].reset_lstm_state(batch_size=1)
                if args.algorithm == "CG-MATD3" or args.algorithm == "CG_LSTM_MATD3":
                    agent.networks['alliance']['main'].reset_lstm_state(batch_size=1)
        obs, state = env_instance.get_obs()  # 初始观察

        # 打印初始状态信息
        debug_print(f"\n===================================== Episode {i_episode} 开始 ======================================")

        total_reward = [0.0] * args.n_agents

        # 初始化时序缓存
        total_local_dim = args.n_agents * args.local_state_dim
        local_obs_seq_cache = np.zeros((args.seq_len, total_local_dim), dtype=np.float32)  # [seq_len, total_local_dim]
        global_obs_seq_cache = np.zeros((args.seq_len, args.global_state_dim), dtype=np.float32)  # [seq_len,global_dim]
        action_seq_cache = np.zeros((args.seq_len, args.n_agents, args.action_dim), dtype=np.float32)
        reward_seq_cache = np.zeros((args.seq_len, args.n_agents), dtype=np.float32)
        done_seq_cache = np.zeros((args.seq_len, 1), dtype=np.float32)

        # 将第一个状态放入缓存的最后位置
        local_obs_seq_cache[-1] = np.array(obs, dtype=np.float32)
        global_obs_seq_cache[-1] = np.array(state, dtype=np.float32)

        for current_step in range(args.step):
            if i_episode == 1011:
                step_start_time = time.time()
            # 滑动窗口更新时序缓存（新状态添加到最后，旧状态依次前移）
            obs_np = np.array(obs, dtype=np.float32)
            state_np = np.array(state, dtype=np.float32)

            # 滑动窗口：整体前移一位，最后一位放入新状态（覆盖最旧的状态）
            local_obs_seq_cache = np.roll(local_obs_seq_cache, -1, axis=0)
            local_obs_seq_cache[-1] = obs_np
            global_obs_seq_cache = np.roll(global_obs_seq_cache, -1, axis=0)
            global_obs_seq_cache[-1] = state_np

            # 智能体选择动作
            joint_action = []
            for i, agent in enumerate(multi_agent):
                agent_obs_seq = local_obs_seq_cache[:, i * args.local_state_dim:(i + 1) * args.local_state_dim]
                obs_seq = torch.FloatTensor(agent_obs_seq).unsqueeze(0).to(device)
                action = agent.select_action(obs_seq, is_training=True, episode=i_episode)
                joint_action.append(action)
            # 环境交互
            next_obs, next_state, rewards, linearity, done = env_instance.step(joint_action)
            next_obs_np = np.array(next_obs, dtype=np.float32)

            # 累积奖励
            for i in range(args.n_agents):
                total_reward[i] += rewards[i]

            # 更新动作/奖励/Done缓存（同样采用滑动窗口）
            action_seq_cache = np.roll(action_seq_cache, -1, axis=0)
            # 处理多维动作
            joint_action_np = np.array(joint_action)
            if joint_action_np.ndim == 1 and args.action_dim == 1:
                joint_action_np = joint_action_np.reshape(args.n_agents, 1)
            action_seq_cache[-1] = joint_action_np
            
            reward_seq_cache = np.roll(reward_seq_cache, -1, axis=0)
            reward_seq_cache[-1] = np.array(rewards).flatten()
            done_seq_cache = np.roll(done_seq_cache, -1, axis=0)
            done_seq_cache[-1] = [1.0 if done else 0.0]

            # 6. 计算下一状态的时序缓存
            next_local_obs_seq = np.roll(local_obs_seq_cache, -1, axis=0)
            next_local_obs_seq[-1] = next_obs_np
            next_global_obs_seq = np.roll(global_obs_seq_cache, -1, axis=0)
            next_global_obs_seq[-1] = next_state

            for i, agent in enumerate(multi_agent):
                _local_obs_seq = local_obs_seq_cache
                _next_local_obs_seq = next_local_obs_seq
                _action_seq = action_seq_cache
                _reward_seq = reward_seq_cache

                if hasattr(agent, 'memory'):
                    agent.memory.put(
                        local_obs_seq=_local_obs_seq,
                        global_obs_seq=global_obs_seq_cache,
                        action_seq=_action_seq,
                        reward_seq=_reward_seq,
                        next_local_obs_seq=_next_local_obs_seq,
                        next_global_state_seq=next_global_obs_seq,
                        done_seq=done_seq_cache
                    )
                if hasattr(agent, 'diffusion_memory'):
                    agent.diffusion_memory.put(
                        local_obs_seq=_local_obs_seq,
                        global_obs_seq=global_obs_seq_cache,
                        action_seq=_action_seq,
                        reward_seq=_reward_seq,
                        next_local_obs_seq=_next_local_obs_seq,
                        next_global_state_seq=next_global_obs_seq,
                        done_seq=done_seq_cache
                    )

                loss_results = agent.learn(i, i_episode)
                if loss_results is not None and loss_results[0] is not None:
                    actor_loss, critic_loss = loss_results[:2]
                    if i_episode >= start_recording_episode:
                        writer.add_scalar(f'agent_{i}/actor_loss', actor_loss, i_episode - recording_offset)
                        writer.add_scalar(f'agent_{i}/critic_loss', critic_loss, i_episode - recording_offset)
                agent.learn(i, i_episode)

            # 8. 检查终止条件
            if done:
                break

            # 更新状态
            obs, state = next_obs, next_state

            if i_episode == 1011:
                step_end_time = time.time()
                print(f"Episode {i_episode} - Step {current_step} Execution Time: {step_end_time - step_start_time:.6f} seconds")

        # 记录奖励和指标
        if i_episode >= start_recording_episode:
            for i in range(args.n_agents):
                writer.add_scalar(f'agent_{i}/reward', total_reward[i], i_episode - recording_offset)
            writer.add_scalar('real_linearity', linearity, i_episode - recording_offset)

        # 打印进度
        if (i_episode + 1) % 1 == 0:
            avg_rew = float(np.mean(total_reward))

            p_percent = (i_episode + 1) / args.episode
            bar = '▓' * int(20 * p_percent) + '░' * (20 - int(20 * p_percent))
            
            # 循环结束后（在所有episode完成后）打印完成信息
            if i_episode + 1 == args.episode:  # 如果是最后一个episode
                print(f"\n训练完成！共完成 {args.episode} 轮训练")
                print(f"最终平均奖励: {avg_rew:.2f}")
                print(f"最终线性度: {float(linearity):.4f}")
            else:
                # 正常进度条打印
                sys.stdout.write(f"\rEp {i_episode + 1}/{args.episode} [{bar}] {int(p_percent*100)}% ")
                sys.stdout.flush()

        # =========================================================================================
        # [修改] 2. 统计所有网络参数量 + 峰值显存占用 (确保在训练了一段时间后，如1010个episodes)
        # =========================================================================================
        if i_episode == 1010:
            print("\n" + "="*50)
            print(">>> Engineering Metrics Analysis (At Episode 1010) <<<")
            print("="*50)
        
            # --- 1. 计算所有网络的参数量 (All Networks) ---
            total_all_params = 0
            for agent_id, nets in network_manager.networks.items():
                agent_params = 0
                for name, net in nets.items():
                    if isinstance(net, torch.nn.Module):
                        # 统计所有网络的参数 (Actor + Critic + Target + Alliance)
                        agent_params += sum(p.numel() for p in net.parameters())
                total_all_params += agent_params
        
            print(f"【Table Data - Model Size】Total Parameters (All Networks): {total_all_params/1e6:.4f} M")
        
            # --- 2. 统计峰值显存 ---
            if torch.cuda.is_available():
                # Allocated: 纯数据占用 (权重+梯度+激活值)
                max_mem_alloc = torch.cuda.max_memory_allocated() / (1024**3)
                # Reserved: 进程实际占用的显存 (包含缓存和CUDA上下文，更接近nvidia-smi)
                max_mem_reserved = torch.cuda.max_memory_reserved() / (1024**3)
        
                print(f"【Table Data - Pure Tensor】Peak Allocated: {max_mem_alloc:.4f} GB")
                print(f"【Table Data - System Req 】Peak Reserved:  {max_mem_reserved:.4f} GB (建议填这个)")
            else:
                print("CUDA not available.")
            print("="*50 + "\n")
        # =========================================================================================

        # 定期保存模型（根据算法类型保存不同组件）
        if (i_episode + 1) % args.frequency == 0:
            for i in range(args.n_agents):
                if args.algorithm == "CG-MATD3":
                    # 保存包含联盟网络的模型
                    multi_agent[i].save_model(
                        f"{paths['model']}actor_{i}",
                        f"{paths['model']}critic_{i}",
                        f"{paths['model']}alliance_{i}"
                    )
                elif args.algorithm == "SHAQ":
                    multi_agent[i].save_model(
                        f"{paths['model']}actor_{i}",
                        f"{paths['model']}critic_{i}"
                    )
                elif args.algorithm == "SQDDPG":
                    multi_agent[i].save_model(
                        f"{paths['model']}actor_{i}",
                        f"{paths['model']}critic_{i}"
                    )
                elif args.algorithm == "MATD3":
                    # 仅保存演员和评论家网络
                    multi_agent[i].save_model(
                        f"{paths['model']}actor_{i}",
                        f"{paths['model']}critic_{i}"
                    )
                elif args.algorithm in ["DIPO-Repo"]:
                    multi_agent[i].save_model(
                        f"{paths['model']}actor_{i}",
                        f"{paths['model']}critic_{i}"
                    )
                # 两种算法都保存经验池
                multi_agent[i].save_experience(f"{paths['model']}experience_{i}.npy")
            debug_print(f"模型已保存 (Episode {i_episode + 1})")

        # 衰减动作噪声，使得 1000 回合后噪声衰减至极小值
        args.noise_params['policy'] = max(0.005, args.noise_params['policy'] * 0.995)
        args.noise_params['clip'] = max(0.008, args.noise_params['clip'] * 0.995)

        i_episode += 1

    # 训练结束
    writer.close()
    debug_print("训练完成!")


if __name__ == "__main__":
    main()
    # 最后加这两行
    gc.collect()
    torch.cuda.empty_cache()


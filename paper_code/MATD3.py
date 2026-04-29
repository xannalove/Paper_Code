import math
import numpy as np
import torch
import copy
import torch.nn.functional as F
from model import Critic, Actor
from memory import ReplayBuffer
from debug_utils import debug_print  # 新增调试工具


class MATD3Agent(object):
    def __init__(self, local_state_dim, global_state_dim, action_dim, args, device, agent_id, network_manager, seq_len):
        self.device = device
        self.local_state_dim = local_state_dim
        self.global_state_dim = global_state_dim
        self.action_dim = action_dim
        self.all_agents = None  # 存储所有智能体的引用
        self.agent_id = agent_id  # 智能体ID
        self.network_manager = network_manager  # 网络管理器
        self.seq_len = seq_len  # 时序长度

        self.config = {
            'num_agents': args.n_agents,
            'action_bounds': args.action_bounds,
            'target_update': {
                'iteration': args.target_net_iteration,
                'tau': args.tau
            },
            'noise': args.noise_params,
            'gamma': args.gamma,
            'memory_capacity': args.memory_capacity,
            'batch_size': args.batch_size,
            'sequential_sample': getattr(args, 'sequential_sample', False)
        }

        # 初始化经验池（适配时序）
        self.memory = ReplayBuffer(
            memory_capacity=args.memory_capacity,
            batch_size=args.batch_size,
            seq_len=seq_len,
            device=device
        )

        # 初始化网络
        self.networks = self._init_networks(args)

        # 训练状态跟踪
        self.training_state = {
            'best_reward': float('-inf'),
            'completed': False,
            'learn_step_counter': 0,
        }

    def _check_training_status(self, i_episode):
        """检查训练状态是否完成"""
        if i_episode >= 3000:
            print("\nTraining reached maximum episodes (3000)!")
            self.training_state['completed'] = True
            return True
        return False

    def _init_networks(self, args):
        """初始化所有网络和优化器"""
        networks = self.network_manager.get_networks(self.agent_id)

        return {
            'actor': {
                'main': networks['actor'],
                'target': networks['actor_target'],
                'optimizer': torch.optim.Adam(
                    networks['actor'].parameters(),
                    lr=args.learning_rates['actor']
                )
            },
            'critic': {
                'main': networks['critic'],
                'target': networks['critic_target'],
                'optimizer': torch.optim.Adam(
                    networks['critic'].parameters(),
                    lr=args.learning_rates['critic']
                )
            }
        }

    def select_action(self, obs_seq, is_training, episode=0):
        """选择动作（适配LSTM时序输入）"""
        debug_print(f"\n🎯 智能体 {self.agent_id} 选择动作")
        debug_print(f"输入观测序列形状: {obs_seq.shape}")

        with torch.no_grad():
            # 确保输入是3维 [batch, seq_len, state_dim]
            if obs_seq.dim() == 2:
                obs_seq = obs_seq.unsqueeze(0)
                debug_print(f"扩展观测序列为3维: {obs_seq.shape}")

            # 生成完整动作序列
            action_seq = self.networks['actor']['main'](obs_seq, reset_lstm=False)
            debug_print(f"生成的动作序列形状: {action_seq.shape}")

            # 取最后一个时间步的动作作为当前动作
            action = action_seq[:, -1, 0]  # [batch]
            debug_print(f"当前动作形状: {action.shape}")

            if is_training:
                # 添加噪声并随回合数衰减
                noise_scale = max(0.01, 1.0 - episode / 1000.0)
                current_noise = self.config['noise']['policy'] * noise_scale
                
                noise = (torch.randn_like(action) * current_noise).clamp(
                    -self.config['noise']['clip'], self.config['noise']['clip']
                )
                action = (action + noise).clamp(*self.config['action_bounds'])
                debug_print(f"添加噪声后动作: {action.item():.3f}")

            # 返回标量值或numpy数组
            return action.item() if action.numel() == 1 else action.cpu().numpy()

    def store_transition(self, local_obs_seq, global_obs_seq, action_seq, reward_seq,
                         next_local_obs_seq, next_global_obs_seq, done_seq):
        """存储时序经验"""
        self.memory.put(
            local_obs_seq, global_obs_seq, action_seq, reward_seq,
            next_local_obs_seq, next_global_obs_seq, done_seq
        )

    def learn(self, agent_i, i_episode):
        """执行学习过程"""
        # 检查训练状态
        if self.training_state['completed']:
            return None, None
        if self.memory.memory_counter < self.config['memory_capacity']:
            return None, None
        if self._check_training_status(i_episode):
            return None, None

        # 从经验池采样时序数据 (依据是否采用顺序采样)
        sequential = getattr(self.config, 'sequential_sample', False)
        sample_result = self.memory.sample(sequential=sequential)
        if sample_result is None:
            return None, None

        (local_obs_seq, global_obs_seq, action_seq, reward_seq,
         next_local_obs_seq, next_global_obs_seq, done_seq) = sample_result

        # 处理done序列维度
        if done_seq.dim() == 3:
            done_seq = done_seq[:, -1, :]

        # 展平动作序列供Credit使用 [Batch, Seq, N, Dim] -> [Batch, Seq, N*Dim]
        if action_seq.dim() == 4:
            batch, seq, n, dim = action_seq.shape
            action_seq_flat = action_seq.view(batch, seq, n * dim)
        else:
            action_seq_flat = action_seq

        # 获取下一状态的动作序列
        next_actions_seq = self._get_next_actions(next_local_obs_seq)
        
        # 展平Next Actions
        if next_actions_seq.dim() == 4:
            batch, seq, n, dim = next_actions_seq.shape
            next_actions_seq_flat = next_actions_seq.view(batch, seq, n * dim)
        else:
            next_actions_seq_flat = next_actions_seq

        # 更新Critic网络
        critic_loss = self._update_critic(
            global_obs_seq, action_seq_flat, reward_seq,
            next_global_obs_seq, next_actions_seq_flat, done_seq, agent_i
        )

        # 延迟更新Actor网络
        actor_loss = None
        if self.training_state['learn_step_counter'] % self.config['target_update']['iteration'] == 0:
            actor_loss = self._update_actor(local_obs_seq, global_obs_seq, action_seq_flat, agent_i)
            self._update_target_networks()

        self.training_state['learn_step_counter'] += 1
        return actor_loss, critic_loss

    def _update_critic(self, state_seq, actions_seq, reward_seq, next_state_seq, next_actions_seq, done_seq, agent_i):
        """更新Critic网络"""
        debug_print(f"_update_critic 智能体 {agent_i} 状态序列形状: {state_seq.shape}")
        debug_print(f"_update_critic 智能体 {agent_i} 动作序列形状: {actions_seq.shape}")

        with torch.no_grad():
            # 确保数据为detach状态
            state_seq = state_seq.detach()
            actions_seq = actions_seq.detach()
            next_state_seq = next_state_seq.detach()
            next_actions_seq = next_actions_seq.detach()
            reward_seq = reward_seq.detach()
            done_seq = done_seq.detach()

            # 处理done序列维度
            if done_seq.dim() == 2:
                done_seq = done_seq.unsqueeze(-1)

            # 计算目标Q值
            target_Q1, target_Q2 = self.networks['critic']['target'](next_state_seq, next_actions_seq, 0)
            target_Q = torch.min(target_Q1, target_Q2)

            # 使用最后时间步的奖励计算目标Q值
            agent_reward = reward_seq[:, -1, agent_i].unsqueeze(-1).unsqueeze(-1)
            target_Q = agent_reward + (1.0 - done_seq[:, -1:]) * self.config['gamma'] * target_Q[:, -1:]
            debug_print(f"_update_critic 目标Q值形状: {target_Q.shape}")

        # 计算当前Q值
        current_Q1, current_Q2 = self.networks['critic']['main'](state_seq, actions_seq, 0)
        current_Q1 = current_Q1[:, -1:]
        current_Q2 = current_Q2[:, -1:]

        # 计算Critic损失
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        debug_print(f"_update_critic Critic损失: {critic_loss.item():.6f}")

        # 优化Critic
        self.networks['critic']['optimizer'].zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.networks['critic']['main'].parameters(), 1.0)
        self.networks['critic']['optimizer'].step()

        return critic_loss.item()

    def _update_actor(self, local_obs_seq, global_obs_seq, action_seq, agent_i):
        """更新Actor网络"""
        debug_print(f"\n=== Actor更新 (智能体 {agent_i}) ===")
        batch_size, seq_len, _ = local_obs_seq.shape
        debug_print(f"_update_actor 局部观测序列形状: {local_obs_seq.shape}")

        # 提取当前智能体的观测序列
        agent_obs_seq = local_obs_seq[:, :, agent_i * self.local_state_dim:(agent_i + 1) * self.local_state_dim]
        debug_print(f"_update_actor 智能体{agent_i}观测序列形状: {agent_obs_seq.shape}")

        # 生成新动作序列
        new_actions = self.networks['actor']['main'](agent_obs_seq, reset_lstm=True)
        debug_print(f"_update_actor 新动作序列形状: {new_actions.shape}")

        # 构建联合动作序列
        joint_actions = []
        for i in range(self.config['num_agents']):
            if i == agent_i:
                joint_actions.append(new_actions)
            else:
                # 其他智能体动作使用经验池中的动作并detach
                # 兼容多维动作
                start_idx = i * self.action_dim
                end_idx = (i + 1) * self.action_dim
                other_action = action_seq[:, :, start_idx:end_idx].detach()
                joint_actions.append(other_action)

        joint_actions_seq = torch.cat(joint_actions, dim=-1)
        debug_print(f"_update_actor 联合动作序列形状: {joint_actions_seq.shape}")

        # 计算Actor损失（最大化Q值）
        Q1, _ = self.networks['critic']['main'](global_obs_seq, joint_actions_seq, 0)
        actor_loss = -Q1[:, -1:].mean()
        debug_print(f"_update_actor Actor损失: {actor_loss.item():.6f}")

        # 优化Actor
        self.networks['actor']['optimizer'].zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.networks['actor']['main'].parameters(), 0.5)
        self.networks['actor']['optimizer'].step()

        return actor_loss.item()

    def _get_next_actions(self, next_local_obs_seq):
        """获取下一状态的动作序列"""
        next_actions = []

        for i in range(self.config['num_agents']):
            # 提取第i个智能体的观测
            agent_obs_seq = next_local_obs_seq[:, :, i * self.local_state_dim: (i + 1) * self.local_state_dim]
            # 使用目标网络生成动作
            action_seq = self.all_agents[i].networks['actor']['target'](agent_obs_seq, reset_lstm=True)

            # 添加目标策略噪声
            noise = (torch.randn_like(action_seq) * self.config['noise']['policy']).clamp(
                -self.config['noise']['clip'], self.config['noise']['clip']
            )
            action_seq = (action_seq + noise).clamp(*self.config['action_bounds'])

            next_actions.append(action_seq)

        return torch.cat(next_actions, dim=-1)

    def _update_target_networks(self):
        """软更新目标网络"""
        tau = self.config['target_update']['tau']
        for net_type in ['critic', 'actor']:
            for param, target_param in zip(
                    self.networks[net_type]['main'].parameters(),
                    self.networks[net_type]['target'].parameters()
            ):
                target_param.data.copy_(
                    tau * param.data + (1 - tau) * target_param.data
                )

    def save_model(self, actor_name, critic_name):
        """保存模型和优化器状态"""
        torch.save(self.networks['actor']['main'].state_dict(), f'{actor_name}.pt')
        torch.save(self.networks['actor']['optimizer'].state_dict(), f'{actor_name}_optimizer.pt')
        torch.save(self.networks['critic']['main'].state_dict(), f'{critic_name}.pt')
        torch.save(self.networks['critic']['optimizer'].state_dict(), f'{critic_name}_optimizer.pt')

    def load_model(self, actor_name, critic_name):
        """加载模型和优化器状态"""
        self.networks['actor']['main'].load_state_dict(torch.load(f'{actor_name}.pt'))
        self.networks['actor']['optimizer'].load_state_dict(torch.load(f'{actor_name}_optimizer.pt'))
        self.networks['actor']['target'] = copy.deepcopy(self.networks['actor']['main'])

        self.networks['critic']['main'].load_state_dict(torch.load(f'{critic_name}.pt'))
        self.networks['critic']['optimizer'].load_state_dict(torch.load(f'{critic_name}_optimizer.pt'))
        self.networks['critic']['target'] = copy.deepcopy(self.networks['critic']['main'])

    def save_experience(self, name):
        """保存经验池"""
        self.memory.save(name)

    def load_experience(self, name):
        """加载经验池"""
        self.memory.load(name)
        print("Loaded experience counter:", self.memory.memory_counter)

import numpy as np
import torch
import copy
import torch.nn.functional as F
from model import Critic, Actor, Alliance
from memory import ReplayBuffer
from debug_utils import debug_print


class CooperativeGameAgent(object):
    def __init__(self, local_state_dim, global_state_dim, action_dim, args, device, agent_id, network_manager, seq_len):
        self.local_state_dim = local_state_dim
        self.global_state_dim = global_state_dim
        self.device = device
        self.action_dim = action_dim
        self.all_agents = None
        self.agent_id = agent_id
        self.network_manager = network_manager
        self.seq_len = seq_len

        # 配置参数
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

        # 初始化网络
        self.networks = self._init_networks(args)

        # 初始化时序经验池
        self.memory = ReplayBuffer(
            memory_capacity=args.memory_capacity,
            batch_size=args.batch_size,
            seq_len=seq_len,
            device=device
        )

        # 训练状态跟踪
        self.training_state = {
            'completed': False,
            'learn_step_counter': 0,
        }

    def _init_networks(self, args):
        networks = self.network_manager.get_networks(self.agent_id)
        return {
            'actor': {
                'main': networks['actor'],
                'target': networks['actor_target'],
                'optimizer': torch.optim.Adam(networks['actor'].parameters(), lr=args.learning_rates['actor'])
            },
            'critic': {
                'main': networks['critic'],
                'target': networks['critic_target'],
                'optimizer': torch.optim.Adam(networks['critic'].parameters(), lr=args.learning_rates['critic'])
            },
            'alliance': {
                'main': networks['alliance'],
                'target': networks['alliance_target'],
                'optimizer': torch.optim.Adam(networks['alliance'].parameters(), lr=args.learning_rates['alliance'])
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
                debug_print(f"select_action 扩展观测序列为3维: {obs_seq.shape}")

            # 生成完整动作序列
            action_seq = self.networks['actor']['main'](obs_seq, reset_lstm=False)
            debug_print(f"select_action 生成的动作序列形状: {action_seq.shape}")

            # 取最后一个时间步的动作作为当前动作
            action = action_seq[:, -1, 0]  # [batch]
            debug_print(f"select_action 当前动作形状: {action.shape}")

            if is_training:
                # 添加噪声并随回合数衰减
                noise_scale = max(0.01, 1.0 - episode / 1000.0)
                current_noise = self.config['noise']['policy'] * noise_scale
                
                noise = (torch.randn_like(action) * current_noise).clamp(
                    -self.config['noise']['clip'], self.config['noise']['clip']
                )
                action = (action + noise).clamp(*self.config['action_bounds'])
                debug_print(f"select_action 添加噪声后动作: {action.item():.3f}")

            # 返回标量值
            return action.item() if action.numel() == 1 else action.cpu().numpy()

    def calculate_alliance_rewards(self, global_obs_seq, reward_seq):
        """修复联盟奖励计算"""
        alliance = self.networks['alliance']['main'](global_obs_seq, reset_state=True)
        coalition_mask = alliance.clone()
        non_coalition_mask = (coalition_mask == 0).float()

        coalition_reward = torch.sum(reward_seq * coalition_mask, dim=2)
        non_coalition_reward = torch.sum(reward_seq * non_coalition_mask, dim=2)

        # 根据时序调整奖励计算方式
        coalition_reward = coalition_reward.mean(dim=-1)
        non_coalition_reward = non_coalition_reward.mean(dim=-1)

        return coalition_reward, non_coalition_reward, coalition_mask

    def _check_training_status(self, i_episode):
        if i_episode >= 3000:
            print("\nTraining completed!")
            self.training_state['completed'] = True
            return True
        return False

    def learn(self, agent_i, i_episode):
        if self.training_state['completed']:
            return None, None, None
        if self.memory.memory_counter < self.config['memory_capacity']:
            return None, None, None
        if self._check_training_status(i_episode):
            return None, None, None

        # 采样数据
        sequential = getattr(self.config, 'sequential_sample', False)
        sample_result = self.memory.sample(sequential=sequential)
        if sample_result is None:
            return None, None, None

        (local_obs_seq, global_obs_seq, action_seq, reward_seq,
         next_local_obs_seq, next_global_state_seq, done_seq) = sample_result

        # 处理done序列
        if done_seq.dim() == 3:
            done_seq = done_seq[:, -1, :]

        # 展平动作序列 [Batch, Seq, N, Dim] -> [Batch, Seq, N*Dim]
        if action_seq.dim() == 4:
            batch, seq, n, dim = action_seq.shape
            action_seq_flat = action_seq.view(batch, seq, n * dim)
        else:
            action_seq_flat = action_seq

        next_actions_seq = self._get_next_actions(next_local_obs_seq)
        
        # 展平Next Actions
        if next_actions_seq.dim() == 4:
            batch, seq, n, dim = next_actions_seq.shape
            next_actions_seq_flat = next_actions_seq.view(batch, seq, n * dim)
        else:
            next_actions_seq_flat = next_actions_seq

        critic_loss = self._update_critic(global_obs_seq, action_seq_flat, reward_seq, next_global_state_seq, next_actions_seq_flat, done_seq, agent_i)
        alliance_loss = self._update_alliance(global_obs_seq, reward_seq)

        actor_loss = None
        if self.training_state['learn_step_counter'] % self.config['target_update']['iteration'] == 0:
            actor_loss = self._update_actor(local_obs_seq, global_obs_seq, action_seq_flat, agent_i)
            self._update_target_networks()

        self.training_state['learn_step_counter'] += 1

        return actor_loss, critic_loss, alliance_loss

    def _update_alliance(self, global_obs_seq, reward_seq):
        """修复联盟网络更新"""
        coalition_reward, non_coalition_reward, coalition_mask = self.calculate_alliance_rewards(
            global_obs_seq, reward_seq
        )

        # 简化目标：最大化联盟奖励
        reward_diff = torch.mean(coalition_reward - non_coalition_reward)
        alliance_loss = -reward_diff

        self.networks['alliance']['optimizer'].zero_grad()
        alliance_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.networks['alliance']['main'].parameters(), 0.5)
        self.networks['alliance']['optimizer'].step()

        return alliance_loss.item()

    def _update_critic(self, state_seq, actions_seq, reward_seq, next_state_seq, next_actions_seq, done_seq, agent_i):
        """修复Critic更新逻辑"""
        debug_print(f"_update_critic 智能体 {agent_i} 状态序列形状: {state_seq.shape}")
        debug_print(f"_update_critic 智能体 {agent_i} 动作序列形状: {actions_seq.shape}")
        debug_print(f"_update_critic 智能体 {agent_i} 奖励序列形状: {reward_seq.shape}")

        with torch.no_grad():
            # 确保维度正确
            state_seq = state_seq.detach()
            actions_seq = actions_seq.detach()
            next_state_seq = next_state_seq.detach()
            next_actions_seq = next_actions_seq.detach()
            reward_seq = reward_seq.detach()
            done_seq = done_seq.detach()

            if done_seq.dim() == 2:
                done_seq = done_seq.unsqueeze(-1)

            # 修复：使用正确的目标Q值计算
            Q_next_1, Q_next_2 = self._compute_q_values(
                self.networks['critic']['target'],
                self.networks['alliance']['target'],
                next_state_seq, next_actions_seq, agent_i
            )
            debug_print(f"_update_critic 目标Q值1形状: {Q_next_1.shape}")
            debug_print(f"_update_critic 目标Q值2形状: {Q_next_2.shape}")

            target_Q_values = torch.min(Q_next_1, Q_next_2)

            # 使用最后时间步的奖励
            agent_reward = reward_seq[:, -1, agent_i].unsqueeze(-1).unsqueeze(-1)
            target_Q = agent_reward + (1.0 - done_seq[:, -1:]) * self.config['gamma'] * target_Q_values[:, -1:]
            debug_print(f"_update_critic 最终目标Q值形状: {target_Q.shape}")

        # 计算当前Q值
        Q_current_1, Q_current_2 = self._compute_q_values(
            self.networks['critic']['main'],
            self.networks['alliance']['main'],
            state_seq, actions_seq, agent_i
        )
        current_Q1 = Q_current_1[:, -1:]
        current_Q2 = Q_current_2[:, -1:]

        debug_print(f"_update_critic 当前Q值1形状: {current_Q1.shape}")
        debug_print(f"_update_critic 当前Q值2形状: {current_Q2.shape}")

        # 计算Critic损失
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        debug_print(f"_update_critic Critic损失: {critic_loss.item():.6f}")

        # 优化Critic
        self.networks['critic']['optimizer'].zero_grad()
        critic_loss.backward()

        # 添加梯度裁剪的调试信息
        grad_norm_before = torch.nn.utils.clip_grad_norm_(self.networks['critic']['main'].parameters(), 1.0)
        debug_print(f"_update_critic Critic梯度范数: {grad_norm_before:.6f}")

        self.networks['critic']['optimizer'].step()

        return critic_loss.item()

    def _compute_q_values(self, critic_net, alliance_net, state_seq, actions_seq, agent_i):
        """统一的Q值计算函数"""
        debug_print(f"_compute_q_values  智能体 {agent_i}   状态序列形状: {state_seq.shape}")
        debug_print(f"_compute_q_values  智能体 {agent_i}   动作序列形状: {actions_seq.shape}")

        # 计算联盟掩码
        alliance_mask = alliance_net(state_seq)
        mask = alliance_mask.clone()
        debug_print(f" _compute_q_values  智能体 {agent_i}    联盟掩码形状: {mask.shape}")

        # 计算包含当前智能体的Q值
        Q_included_1, Q_included_2 = critic_net(state_seq, actions_seq, mask, reset_lstm=True)
        debug_print(f"  _compute_q_values  智能体 {agent_i}   包含智能体的Q值形状: {Q_included_1.shape}")

        # 计算排除当前智能体的Q值
        mask_excluded = mask.clone()
        mask_excluded[:, :, agent_i] = 8

        actions_seq = actions_seq.clone()
        # actions_excluded[:, :, agent_i] = 8

        Q_excluded_1, Q_excluded_2 = critic_net(state_seq, actions_seq, mask_excluded, reset_lstm=True)
        debug_print(f" _compute_q_values  智能体 {agent_i}    排除智能体的Q值形状: {Q_excluded_1.shape}")

        # Shapley值：包含 - 排除
        Q1 = Q_included_1 - Q_excluded_1
        Q2 = Q_included_2 - Q_excluded_2

        debug_print(f"  _compute_q_values  智能体 {agent_i}   最终Q值形状: {Q1.shape}")

        return Q1, Q2

    def _update_actor(self, local_obs_seq, global_obs_seq, action_seq, agent_i):
        """修复Actor更新逻辑"""
        debug_print(f"\n=== Actor更新 (智能体 {agent_i}) ===")
        batch_size, seq_len, _ = local_obs_seq.shape
        debug_print(f"_update_actor  智能体 {agent_i} 局部观测序列形状: {local_obs_seq.shape}")
        debug_print(f"_update_actor  智能体 {agent_i} 全局观测序列形状: {global_obs_seq.shape}")

        # 提取当前智能体的观测
        agent_obs_seq = local_obs_seq[:, :, agent_i * self.local_state_dim:(agent_i + 1) * self.local_state_dim]
        debug_print(f"_update_actor  智能体 {agent_i} 观测序列形状: {agent_obs_seq.shape}")

        # 生成新动作
        new_actions = self.networks['actor']['main'](agent_obs_seq, reset_lstm=True)
        debug_print(f"_update_actor  智能体 {agent_i} 新动作序列形状: {new_actions.shape}")

        joint_actions = []
        for i in range(self.config['num_agents']):
            if i == agent_i:
                 joint_actions.append(new_actions)
            else:
                 # 兼容多维动作
                 start_idx = i * self.action_dim
                 end_idx = (i + 1) * self.action_dim
                 other_action = action_seq[:, :, start_idx:end_idx].detach()
                 joint_actions.append(other_action)

        joint_actions_seq = torch.cat(joint_actions, dim=-1)
        debug_print(f"_update_actor  智能体{agent_i} 联合动作序列形状: {joint_actions_seq.shape}")

        # 计算新动作的Q值
        Q1, Q2 = self._compute_q_values(
            self.networks['critic']['main'],
            self.networks['alliance']['main'],
            global_obs_seq, joint_actions_seq, agent_i
        )

        # Actor损失：最大化Q值
        actor_loss = -Q1[:, -1:].mean()
        debug_print(f"_update_actor  智能体{agent_i} Actor损失: {actor_loss.item():.6f}")

        # 优化Actor
        self.networks['actor']['optimizer'].zero_grad()
        actor_loss.backward()

        # 添加梯度裁剪的调试信息
        grad_norm_before = torch.nn.utils.clip_grad_norm_(self.networks['actor']['main'].parameters(), 0.5)
        debug_print(f"_update_actor  智能体{agent_i} Actor梯度范数: {grad_norm_before:.6f}")

        self.networks['actor']['optimizer'].step()

        return actor_loss.item()

    def _get_next_actions(self, next_local_obs_seq):
        """获取下一状态的动作"""
        next_actions = []

        for i in range(self.config['num_agents']):
            agent_obs_seq = next_local_obs_seq[:, :, i * self.local_state_dim: (i + 1) * self.local_state_dim]
            action_seq = self.all_agents[i].networks['actor']['target'](agent_obs_seq, reset_lstm=True)

            # 添加目标策略噪声
            noise = (torch.randn_like(action_seq) * self.config['noise']['policy']).clamp(-self.config['noise']['clip'], self.config['noise']['clip'])
            action_seq = (action_seq + noise).clamp(*self.config['action_bounds'])

            next_actions.append(action_seq)

        return torch.cat(next_actions, dim=-1)

    def _update_target_networks(self):
        """软更新目标网络"""
        tau = self.config['target_update']['tau']
        for net_type in ['actor', 'critic', 'alliance']:
            for param, target_param in zip(
                    self.networks[net_type]['main'].parameters(),
                    self.networks[net_type]['target'].parameters()
            ):
                target_param.data.copy_(
                    tau * param.data + (1 - tau) * target_param.data
                )

    # 保存/加载方法保持不变
    def save_model(self, actor_name, critic_name, alliance_name):
        torch.save(self.networks['actor']['main'].state_dict(), f'{actor_name}.pt')
        torch.save(self.networks['actor']['optimizer'].state_dict(), f'{actor_name}_optimizer.pt')
        torch.save(self.networks['critic']['main'].state_dict(), f'{critic_name}.pt')
        torch.save(self.networks['critic']['optimizer'].state_dict(), f'{critic_name}_optimizer.pt')
        torch.save(self.networks['alliance']['main'].state_dict(), f'{alliance_name}.pt')
        torch.save(self.networks['alliance']['optimizer'].state_dict(), f'{alliance_name}_optimizer.pt')

    def load_model(self, actor_name, critic_name, alliance_name):
        self.networks['actor']['main'].load_state_dict(torch.load(f'{actor_name}.pt'))
        self.networks['actor']['optimizer'].load_state_dict(torch.load(f'{actor_name}_optimizer.pt'))
        self.networks['actor']['target'] = copy.deepcopy(self.networks['actor']['main'])

        self.networks['critic']['main'].load_state_dict(torch.load(f'{critic_name}.pt'))
        self.networks['critic']['optimizer'].load_state_dict(torch.load(f'{critic_name}_optimizer.pt'))
        self.networks['critic']['target'] = copy.deepcopy(self.networks['critic']['main'])

        self.networks['alliance']['main'].load_state_dict(torch.load(f'{alliance_name}.pt'))
        self.networks['alliance']['optimizer'].load_state_dict(torch.load(f'{alliance_name}_optimizer.pt'))
        self.networks['alliance']['target'] = copy.deepcopy(self.networks['alliance']['main'])

    def save_experience(self, name):
        self.memory.save(name)

    def load_experience(self, name):
        self.memory.load(name)
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import copy
from model import SQDDPG_Network
from memory import ReplayBuffer
from debug_utils import debug_print

class SQDDPGAgent(object):
    global_network = None
    target_global_network = None
    optimizer = None
    
    def __init__(self, local_state_dim, global_state_dim, action_dim, args, device, agent_id, network_manager, seq_len):
        self.args = args
        self.device = device
        self.agent_id = agent_id
        self.action_dim = action_dim
        self.local_state_dim = local_state_dim
        self.global_state_dim = global_state_dim
        self.n_agents = args.n_agents
        self.seq_len = seq_len
        self.sample_size = args.shapley_sample_times
        
        self.action_bounds = args.action_bounds
        self.action_scale = (self.action_bounds[1] - self.action_bounds[0]) / 2.
        self.action_bias = (self.action_bounds[1] + self.action_bounds[0]) / 2.
        
        # Initialize Shared Network (Only once)
        if SQDDPGAgent.global_network is None and agent_id == 0:
            print("Initializing SQDDPG Global Network...")
            SQDDPGAgent.global_network = SQDDPG_Network(
                obs_dim=local_state_dim,
                act_dim=action_dim,
                hid_dim=64,
                n_agents=self.n_agents,
                use_lstm=args.use_lstm,
                device=device
            ).to(device)
            
            SQDDPGAgent.target_global_network = copy.deepcopy(SQDDPGAgent.global_network)
            SQDDPGAgent.optimizer = torch.optim.Adam(
                SQDDPGAgent.global_network.parameters(), 
                lr=args.learning_rates.get('actor', 1e-3)
            )
            
        self.all_agents = None 
        self.memory = ReplayBuffer(args.memory_capacity, args.batch_size, seq_len, device)

    def select_action(self, obs_seq, is_training, episode=0):
        obs_seq = obs_seq.to(self.device)
        
        with torch.no_grad():
            if obs_seq.dim() == 2:
                obs_seq = obs_seq.unsqueeze(0)
            
            # 使用特征提取器 (支持LSTM 或 MLP)
            feat, _ = SQDDPGAgent.global_network.feature_extractors[self.agent_id](obs_seq, reset_state=False)
            last_feat = feat[:, -1, :]  
            
            net = SQDDPGAgent.global_network.action_dicts[self.agent_id]
            h = torch.relu(net['layer_2'](last_feat))
            action = torch.tanh(net['action_head'](h)) 
            
            # Apply scaling to action bounds
            action = action * self.action_scale + self.action_bias

            if is_training:
                 noise = (torch.randn_like(action) * self.args.noise_params['policy']).clamp(
                    -self.args.noise_params['clip'], self.args.noise_params['clip']
                )
                 action = (action + noise).clamp(*self.args.action_bounds)
            
            # 统一输出格式：若是单个值返回标量，若是多维返回numpy数组
            return action.item() if action.numel() == 1 else action.cpu().numpy().flatten()
            
    def learn(self, agent_k, i_episode):
        if self.agent_id != 0:
            return None, None, None
        
        if self.memory.memory_counter < self.args.batch_size:
            return None, None, None
        
        # 使用单智能体buffer采样 (假设buffer同步且包含所有agent信息)
        sample_result = self.memory.sample()
        if sample_result is None: return None, None, None
        
        (local_obs_seq, global_obs_seq, action_seq, reward_seq,
         next_local_obs_seq, next_global_obs_seq, done_seq) = sample_result


        BATCH = local_obs_seq.size(0)
        N = self.n_agents
        local_dim = self.local_state_dim
        act_dim = self.action_dim

        # Reshape inputs
        obs_seq = local_obs_seq.view(BATCH, self.seq_len, N, local_dim)
        next_obs_seq = next_local_obs_seq.view(BATCH, self.seq_len, N, local_dim)
        
        if act_dim == 1:
            actions_seq = action_seq.view(BATCH, self.seq_len, N, 1)
        else:
            actions_seq = action_seq.view(BATCH, self.seq_len, N, act_dim)
            
        if done_seq.dim() == 3:
             dones = done_seq[:, -1, 0:1] # [Batch, 1]
        else:
             dones = done_seq
        
        # 提取当前特征
        features_seq = SQDDPGAgent.global_network.get_features(obs_seq) # [B, Seq, N, Hid]
        features = features_seq[:, -1, :, :] # [B, N, Hid]
        
        # 提取Next特征
        with torch.no_grad():
            next_features_seq = SQDDPGAgent.target_global_network.get_features(next_obs_seq)
            next_features = next_features_seq[:, -1, :, :]

        # 预测当前动作
        actions_out_seq = SQDDPGAgent.global_network.policy(obs_seq)
        # Apply scaling to match the critic's expected input range
        actions_out_seq = actions_out_seq * self.action_scale + self.action_bias
        actions_pred = actions_out_seq[:, -1, :, :] # [B, N, Act]
        
        # 1. Critic Update
        current_replay_actions = actions_seq[:, -1, :, :]
        
        shapley_values = self.marginal_contribution(
            SQDDPGAgent.global_network, features, current_replay_actions.detach()
        ).view(BATCH, N)
        shapley_sum = shapley_values.sum(dim=1, keepdim=True)
        
        with torch.no_grad():
            next_actions_out = SQDDPGAgent.target_global_network.policy(next_obs_seq)
            # Apply scaling
            next_actions_out = next_actions_out * self.action_scale + self.action_bias
            next_actions_pred = next_actions_out[:, -1, :, :]
            
            next_shapley = self.marginal_contribution(
                SQDDPGAgent.target_global_network, next_features, next_actions_pred
            ).view(BATCH, N)
            next_shapley_sum = next_shapley.sum(dim=1, keepdim=True)
            
            r_sum = reward_seq[:, -1, :].sum(dim=1, keepdim=True)
            target_q = r_sum + self.args.gamma * (1 - dones) * next_shapley_sum
        
        value_loss = F.mse_loss(shapley_sum, target_q)
        
        # 2. Actor Update
        shapley_values_actor = self.marginal_contribution(
            SQDDPGAgent.global_network, features, actions_pred
        ).view(BATCH, N)
        action_loss = -shapley_values_actor.mean()
        
        total_loss = value_loss + action_loss
        
        SQDDPGAgent.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(SQDDPGAgent.global_network.parameters(), 0.5)
        SQDDPGAgent.optimizer.step()
        
        self.soft_update()
        
        return action_loss.item(), value_loss.item(), total_loss.item()

    def marginal_contribution(self, network, features, actions):
        values = []
        # 统一构建联合输入 [Batch, (Hid+Act)*N]
        joint_inp = torch.cat([features, actions], dim=-1).view(features.size(0), -1)
        
        for i in range(self.n_agents):
            net = network.value_dicts[i]
            
            # 输入给每个Agent的Value网络
            h = F.relu(net['layer_1'](joint_inp))
            h = F.relu(net['layer_2'](h))
            val = net['value_head'](h)
            values.append(val)
            
        return torch.stack(values, dim=1) 

    def soft_update(self):
        tau = self.args.tau
        for param, target_param in zip(SQDDPGAgent.global_network.parameters(), SQDDPGAgent.target_global_network.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    def save_model(self, actor_path, critic_path, alliance_path=None):
        if self.agent_id == 0:
            torch.save(SQDDPGAgent.global_network.state_dict(), actor_path + "_global.pt")

    def load_model(self, actor_path, critic_path, alliance_path=None):
        if self.agent_id == 0:
             try:
                SQDDPGAgent.global_network.load_state_dict(torch.load(actor_path + "_global.pt", map_location=self.device))
                SQDDPGAgent.target_global_network = copy.deepcopy(SQDDPGAgent.global_network)
             except Exception as e:
                 print(f"Failed to load SQDDPG model: {e}")
             
    def save_experience(self, path):
         pass


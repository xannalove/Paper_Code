import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import copy
import pickle
from model import SHAQNetwork, SHAQMixer
from memory import ReplayBuffer
from debug_utils import debug_print


class SHAQAgent(object):
    # Shared Mixer (Class Variable)
    mixer = None
    target_mixer = None
    mixer_optimizer = None
    
    def __init__(self, local_state_dim, global_state_dim, action_dim, args, device, agent_id, network_manager, seq_len):
        self.device = device
        self.agent_id = agent_id
        self.args = args
        self.seq_len = seq_len
        self.local_state_dim = local_state_dim
        self.global_state_dim = global_state_dim
        
        # Discretization Config
        self.n_discrete_actions = args.n_discrete_actions
        self.action_range = args.action_bounds
        self.action_values = np.linspace(
            self.action_range[0], 
            self.action_range[1], 
            self.n_discrete_actions
        )
        self.action_step = self.action_values[1] - self.action_values[0]
        
        # Local Q Network
        self.q_net = SHAQNetwork(
            local_state_dim, 
            self.n_discrete_actions, 
            use_lstm=args.use_lstm, 
            lstm_hidden=64 
        ).to(device)
        self.target_q_net = copy.deepcopy(self.q_net)
        
        self.optimizer = torch.optim.Adam(
            self.q_net.parameters(), 
            lr=args.learning_rates.get('actor', 1e-3)
        )
        
        self.memory = ReplayBuffer(args.memory_capacity, args.batch_size, seq_len, device)

        # Initialize Shared Mixer (Only once)
        if SHAQAgent.mixer is None and agent_id == 0:
            print("Initializing SHAQ Mixer...")
            SHAQAgent.mixer = SHAQMixer(
                n_agents=args.n_agents, 
                state_dim=global_state_dim,
                sample_size=args.shapley_sample_times
            ).to(device)
            SHAQAgent.target_mixer = copy.deepcopy(SHAQAgent.mixer)
            SHAQAgent.mixer_optimizer = torch.optim.Adam(
                SHAQAgent.mixer.parameters(), 
                lr=args.learning_rates.get('critic', 1e-3)
            )
        
        self.all_agents = None 

    def select_action(self, obs_seq, is_training, episode=0):
        obs_seq = obs_seq.to(self.device).float()
        
        # Handle dim: [1, Seq, Dim] or [Seq, Dim]
        if obs_seq.dim() == 2:
            obs_seq = obs_seq.unsqueeze(0)
            
        eps = 0.05 if is_training else 0.0
        
        if random.random() < eps:
            action_idx = random.randint(0, self.n_discrete_actions - 1)
        else:
            with torch.no_grad():
                # Provide reset_state=False to utilize sliding window without forced reset (though LSTM layer might auto-reset if batch size mismatch)
                # Ideally, if we treat each step as independent sliding window, reset_state=True is fine.
                # But to differentiate from MLP, let's keep it consistent.
                # Actually, forcing reset_state=False allows LSTM to keep state if batch size doesn't change.
                # But if it changes (training), it resets.
                # However, for robustness in comparison, let's allow it to attempt to use state.
                q_vals, _ = self.q_net(obs_seq, reset_state=False) # [1, seq_len, n_actions]
                # Select based on last step
                last_q = q_vals[:, -1, :] # [1, n_actions]
                action_idx = last_q.argmax().item()
        
        cont_action = self.action_values[action_idx]
        return cont_action

    def learn(self, agent_k, i_episode):
        # Joint training managed by agent 0
        if self.agent_id != 0:
            return None, None, None
            
        if self.memory.memory_counter < self.args.batch_size:
            return None, None, None
            
        # Sample from Agent 0 (contains Joint Data in global_obs and concatenated local_obs)
        sample_result = self.memory.sample()
        if sample_result is None: return None, None, None
        
        (local_obs_seq, global_obs_seq, action_seq, reward_seq,
         next_local_obs_seq, next_global_obs_seq, done_seq) = sample_result


        BATCH = local_obs_seq.size(0)
        
        # Global State
        # global_obs_seq: [Batch, Seq, GlobalDim]
        
        # Rewards: [Batch, Seq, N]
        rewards = reward_seq
        dones = done_seq
        if dones.dim() == 3: dones = dones[:, -1, 0:1] # [B, 1]
        
        # Process Local Obs & Actions for each agent
        # local_obs_seq is [Batch, Seq, N*LocalDim]
        # action_seq is [Batch, Seq, N] (scalar actions)
        
        all_agent_qs = []
        all_target_qs = []
        action_range_min = self.action_range[0]
        step = self.action_step if self.action_step > 0 else 1.0
        
        for i, agent in enumerate(self.all_agents):
            # Extract Local Obs
            idx_start = i * self.local_state_dim
            idx_end = (i+1) * self.local_state_dim
            obs = local_obs_seq[:, :, idx_start:idx_end]
            next_obs = next_local_obs_seq[:, :, idx_start:idx_end]
            
            # Extract Action
            # Assuming action_seq is [Batch, Seq, N] or [Batch, Seq, N, 1]
            action = action_seq[:, :, i] # [Batch, Seq] or [Batch, Seq, 1]
            if action.dim() == 3 and action.shape[-1] == 1:
                action = action.squeeze(-1) # [Batch, Seq]
            
            # Discretize Action
            action_idx = ((action - action_range_min) / step).round().long()
            action_idx = torch.clamp(action_idx, 0, self.n_discrete_actions - 1)
            
            # Get Q-values
            qs, _ = agent.q_net(obs) # [Batch, Seq, n_actions]
            
            # Gather Q(s, a)
            # action_idx.unsqueeze(-1): [Batch, Seq, 1]
            taken_qs = qs.gather(2, action_idx.unsqueeze(-1)) # [Batch, Seq, 1]
            all_agent_qs.append(taken_qs)
            
            # Target Q
            with torch.no_grad():
                 target_qs_out, _ = agent.target_q_net(next_obs)
                 max_q = target_qs_out.max(dim=2, keepdim=True)[0]
                 all_target_qs.append(max_q)
            
        combined_qs = torch.cat(all_agent_qs, dim=2) # [Batch, Seq, N]
        combined_target_qs = torch.cat(all_target_qs, dim=2)
        
        # Mixer
        # SHAQMixer forward(agent_qs, states, target=False)
        # agent_qs: [Batch, Seq, N]
        # states: [Batch, Seq, GlobalDim]
        Q_tot = SHAQAgent.mixer(combined_qs, global_obs_seq, target=False) # [Batch, Seq, 1]
        
        # Target Mixer
        with torch.no_grad():
             Target_Q_tot = SHAQAgent.target_mixer(combined_target_qs, next_global_obs_seq, target=True)
             
        # Loss calculation (on last step or all steps? Usually last step for LSTM if done=1)
        # Or if trained on sequence, we need rewards sequence?
        # SHAQ paper: Single step or Trajectory? typically DQN over Steps.
        # But here logic seems to output [Batch, Seq, 1].
        # Let's take last step for training to be consistent with MATD3 logic.
        
        Q_tot_last = Q_tot[:, -1, :]
        Target_Q_tot_last = Target_Q_tot[:, -1, :]
        
        # Global Reward: Sum of agent rewards? Or Arg specific?
        # Typically global reward = sum(r_i)
        global_reward = rewards[:, -1, :].sum(dim=1, keepdim=True)
        
        y = global_reward + self.args.gamma * (1 - dones) * Target_Q_tot_last
        
        loss = F.mse_loss(Q_tot_last, y.detach())
        
        # Backprop
        SHAQAgent.mixer_optimizer.zero_grad()
        for agent in self.all_agents:
            agent.optimizer.zero_grad()
            
        loss.backward()
        
        grad_norm = 10
        torch.nn.utils.clip_grad_norm_(SHAQAgent.mixer.parameters(), grad_norm)
        for agent in self.all_agents:
            torch.nn.utils.clip_grad_norm_(agent.q_net.parameters(), grad_norm)
            agent.optimizer.step()
        SHAQAgent.mixer_optimizer.step()
        
        # Update Targets
        for agent in self.all_agents:
            self._soft_update(agent.q_net, agent.target_q_net)
        self._soft_update(SHAQAgent.mixer, SHAQAgent.target_mixer)
        
        return loss.item(), None, None

    def _soft_update(self, source, target):
        for param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(self.args.tau * param.data + (1 - self.args.tau) * target_param.data)

    def save_model(self, actor_path, critic_path, alliance_path=None):
        torch.save(self.q_net.state_dict(), actor_path + ".pt")
        if self.agent_id == 0:
             torch.save(SHAQAgent.mixer.state_dict(), critic_path + "_mixer.pt")

    def load_model(self, actor_path, critic_path, alliance_path=None):
        import os
        if not actor_path.endswith('.pt'): actor_path += '.pt'
        if os.path.exists(actor_path):
            try:
                self.q_net.load_state_dict(torch.load(actor_path, map_location=self.device))
            except: pass
        
        if self.agent_id == 0 and os.path.exists(critic_path + "_mixer.pt"):
             try:
                SHAQAgent.mixer.load_state_dict(torch.load(critic_path + "_mixer.pt", map_location=self.device))
             except: pass

    def save_experience(self, path):
         pass


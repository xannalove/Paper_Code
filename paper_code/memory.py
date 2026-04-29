import pickle
import random
from collections import deque
from abc import ABC, abstractmethod

import numpy as np
import torch


class MemoryBase(ABC):
    """Abstract base class for memory buffers to ensure unified implementation."""

    def __init__(self, capacity, device):
        self.capacity = capacity
        self.device = device

    @abstractmethod
    def sample(self, batch_size, **kwargs):
        pass

    @abstractmethod
    def __len__(self):
        pass


class ReplayBuffer(MemoryBase):
    def __init__(self, memory_capacity, batch_size, seq_len, device):
        super().__init__(memory_capacity, device)
        self.config = {
            'capacity': memory_capacity,
            'batch_size': batch_size,
            'seq_len': seq_len,
            'device': device
        }

        self.memory = deque(maxlen=memory_capacity)
        self.memory_counter = 0
        self.experience_fields = [
            "local_obs_seq", "global_obs_seq", "action_seq", "reward_seq",
            "next_local_obs_seq", "next_global_state_seq", "done_seq"
        ]

    def is_full(self):
        return len(self.memory) >= self.config['capacity']

    def get_fill_ratio(self):
        return len(self.memory) / self.config['capacity']

    def put(self, local_obs_seq, global_obs_seq, action_seq, reward_seq, next_local_obs_seq, next_global_state_seq,
            done_seq):
        """存储时序经验（每个字段均为[seq_len, dim]）"""
        experience = {
            "local_obs_seq": local_obs_seq,
            "global_obs_seq": global_obs_seq,
            "action_seq": action_seq,
            "reward_seq": reward_seq,
            "next_local_obs_seq": next_local_obs_seq,
            "next_global_state_seq": next_global_state_seq,
            "done_seq": done_seq
        }
        self.memory.append(experience)
        self.memory_counter += 1

    def sample(self, batch_size=None, sequential=False):
        if batch_size is None:
            batch_size = self.config['batch_size']

        current_size = len(self.memory)
        if current_size < batch_size:
            return None

        if sequential:
            start_index = random.randint(0, current_size - batch_size)
            experiences = [self.memory[i] for i in range(start_index, start_index + batch_size)]
        else:
            experiences = random.sample(self.memory, k=batch_size)

        batch = {}
        for field in self.experience_fields:
            data_list = [e[field] for e in experiences if e is not None]
            batch[field] = torch.from_numpy(np.array(data_list)).float().to(self.config['device'])

        batch['done_seq'] = batch['done_seq'].float()

        return (
            batch['local_obs_seq'],
            batch['global_obs_seq'],
            batch['action_seq'],
            batch['reward_seq'],
            batch['next_local_obs_seq'],
            batch['next_global_state_seq'],
            batch['done_seq']
        )

    def sample_indices(self, batch_size):
        if len(self.memory) < batch_size:
            return None
        return random.sample(range(len(self.memory)), batch_size)

    def sample_by_indices(self, indices):
        if not indices:
            return None
        memory_list = list(self.memory)
        try:
            experiences = [memory_list[i] for i in indices]
        except IndexError:
            return None

        batch = {}
        for field in self.experience_fields:
            data_list = [e[field] for e in experiences if e is not None]
            batch[field] = torch.from_numpy(np.array(data_list)).float().to(self.config['device'])

        batch['done_seq'] = batch['done_seq'].float()

        return (
            batch['local_obs_seq'],
            batch['global_obs_seq'],
            batch['action_seq'],
            batch['reward_seq'],
            batch['next_local_obs_seq'],
            batch['next_global_state_seq'],
            batch['done_seq']
        )

    def __len__(self):
        return len(self.memory)

    def save(self, name):
        save_data = {
            'memory': list(self.memory),
            'memory_counter': self.memory_counter,
            'config': self.config,
        }
        with open(name, 'wb') as f:
            pickle.dump(save_data, f)

    def load(self, name):
        with open(name, 'rb') as f:
            save_data = pickle.load(f)

        self.memory = deque(
            save_data['memory'],
            maxlen=self.config['capacity']
        )
        self.memory_counter = save_data['memory_counter']
        self.config.update(save_data['config'])


class DIPOReplayMemory(MemoryBase):
    """Buffer to store environment transitions. Compatible with DIPO implementation."""

    def __init__(self, state_dim, action_dim, capacity, device, seq_len=1):
        super().__init__(capacity, device)
        self.capacity = int(capacity)
        self.device = device
        self.seq_len = seq_len
        self.state_dim = state_dim
        self.action_dim = action_dim

        if seq_len > 1:
            self.states = np.empty((self.capacity, seq_len, int(state_dim)), dtype=np.float32)
            self.actions = np.empty((self.capacity, seq_len, int(action_dim)), dtype=np.float32)
            self.rewards = np.empty((self.capacity, seq_len, 1), dtype=np.float32)
            self.next_states = np.empty((self.capacity, seq_len, int(state_dim)), dtype=np.float32)
            self.masks = np.empty((self.capacity, seq_len, 1), dtype=np.float32)
        else:
            self.states = np.empty((self.capacity, int(state_dim)), dtype=np.float32)
            self.actions = np.empty((self.capacity, int(action_dim)), dtype=np.float32)
            self.rewards = np.empty((self.capacity, 1), dtype=np.float32)
            self.next_states = np.empty((self.capacity, int(state_dim)), dtype=np.float32)
            self.masks = np.empty((self.capacity, 1), dtype=np.float32)

        self.idx = 0
        self.full = False

    def append(self, state, action, reward, next_state, mask):
        np.copyto(self.states[self.idx], state)
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.next_states[self.idx], next_state)
        np.copyto(self.masks[self.idx], mask)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample(self, batch_size, **kwargs):
        idxs = np.random.randint(
            0, self.capacity if self.full else self.idx, size=batch_size
        )

        states = torch.as_tensor(self.states[idxs], device=self.device)
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_states = torch.as_tensor(self.next_states[idxs], device=self.device)
        masks = torch.as_tensor(self.masks[idxs], device=self.device)

        # Main.py expects specific tuple order:
        # local_obs, global_obs, action, reward, next_local, next_global, done

        # We only have local info in this buffer by default usage.
        # Done is inverted mask.

        done = 1.0 - masks

        return states, None, actions, rewards, next_states, None, done

    def __len__(self):
        return self.capacity if self.full else self.idx

    def save(self, path):
        data = {
            'states': self.states,
            'actions': self.actions,
            'rewards': self.rewards,
            'next_states': self.next_states,
            'masks': self.masks,
            'idx': self.idx,
            'full': self.full,
            'capacity': self.capacity,
            'seq_len': self.seq_len
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)

        self.idx = data['idx']
        self.full = data['full']
        self.capacity = data['capacity']
        self.seq_len = data.get('seq_len', 1)

        # Restore arrays
        np.copyto(self.states, data['states'])
        np.copyto(self.actions, data['actions'])
        np.copyto(self.rewards, data['rewards'])
        np.copyto(self.next_states, data['next_states'])
        np.copyto(self.masks, data['masks'])


class DIPODiffusionMemory(MemoryBase):
    """Buffer to store best actions for DIPO."""

    def __init__(self, state_dim, action_dim, capacity, device, seq_len=1):
        super().__init__(capacity, device)
        self.capacity = int(capacity)
        self.device = device
        self.seq_len = seq_len

        if seq_len > 1:
            self.states = np.empty((self.capacity, seq_len, int(state_dim)), dtype=np.float32)
            self.best_actions = np.empty((self.capacity, seq_len, int(action_dim)), dtype=np.float32)
        else:
            self.states = np.empty((self.capacity, int(state_dim)), dtype=np.float32)
            self.best_actions = np.empty((self.capacity, int(action_dim)), dtype=np.float32)

        self.idx = 0
        self.full = False

    def append(self, state, action):
        np.copyto(self.states[self.idx], state)
        np.copyto(self.best_actions[self.idx], action)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample(self, batch_size, **kwargs):
        idxs = np.random.randint(
            0, self.capacity if self.full else self.idx, size=batch_size
        )

        states = torch.as_tensor(self.states[idxs], device=self.device)
        best_actions = torch.as_tensor(self.best_actions[idxs], device=self.device)

        # Require Grad for Action Gradient step
        best_actions = best_actions.clone().detach().requires_grad_(True)

        return states, best_actions, idxs

    def replace(self, idxs, best_actions):
        if torch.is_tensor(best_actions):
            best_actions = best_actions.detach().cpu().numpy()
        np.copyto(self.best_actions[idxs], best_actions)

    def __len__(self):
        return self.capacity if self.full else self.idx

    def save(self, path):
        data = {
            'states': self.states,
            'best_actions': self.best_actions,
            'idx': self.idx,
            'full': self.full,
            'capacity': self.capacity,
            'seq_len': self.seq_len
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)

        self.idx = data['idx']
        self.full = data['full']
        self.capacity = data['capacity']
        self.seq_len = data.get('seq_len', 1)

        # Restore arrays
        np.copyto(self.states, data['states'])
        np.copyto(self.best_actions, data['best_actions'])


class DIPOMemoryWrapper:
    """Combines ReplayMemory and DiffusionMemory, compatible with main.py interface."""

    def __init__(self, state_dim, action_dim, capacity, device, seq_len=1):
        self.replay_memory = DIPOReplayMemory(state_dim, action_dim, capacity, device, seq_len)
        self.diffusion_memory = DIPODiffusionMemory(state_dim, action_dim, capacity, device, seq_len)
        self.device = device
        self.config = {'capacity': capacity}  # For checks

    def put(self, local_obs_seq, global_obs_seq, action_seq, reward_seq, next_local_obs_seq, next_global_state_seq,
            done_seq):
        # Flatten simple dims if 1
        # Main.py passes full sequences.

        mask = 1.0 - done_seq

        # Append to both
        self.replay_memory.append(local_obs_seq, action_seq, reward_seq, next_local_obs_seq, mask)
        self.diffusion_memory.append(local_obs_seq, action_seq)

    def sample(self, batch_size, **kwargs):
        return self.replay_memory.sample(batch_size)

    def __len__(self):
        return len(self.replay_memory)

    def is_full(self):
        return self.replay_memory.full or len(self.replay_memory) >= self.replay_memory.capacity

    def get_fill_ratio(self):
        return len(self.replay_memory) / self.replay_memory.capacity

    def save(self, path):
        # Save both buffers
        base_path = path.replace('.npy', '').replace('.pkl', '')
        self.replay_memory.save(base_path + '_replay.pkl')
        self.diffusion_memory.save(base_path + '_diff.pkl')

    def load(self, path):
        base_path = path.replace('.npy', '').replace('.pkl', '')
        try:
            self.replay_memory.load(base_path + '_replay.pkl')
            self.diffusion_memory.load(base_path + '_diff.pkl')
        except (FileNotFoundError, EOFError):
            pass
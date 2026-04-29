import os
import sys
import pickle
import numpy as np
import torch


# Make sure we can import the original DIPO repo package layout: DIPO/agent/*.py
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_DIPO_ROOT = os.path.join(_CURRENT_DIR, 'DIPO')
if _DIPO_ROOT not in sys.path:
    sys.path.insert(0, _DIPO_ROOT)

from agent.DiPo import DiPo  # noqa: E402
from agent.replay_memory import ReplayMemory, DiffusionMemory  # noqa: E402


class _ActionSpace:
    """Minimal action-space adapter for DiPo (shape/high/low only)."""

    def __init__(self, action_dim, low, high):
        self.shape = (int(action_dim),)
        self.low = np.full(self.shape, low, dtype=np.float32)
        self.high = np.full(self.shape, high, dtype=np.float32)


class _RepoMemoryBridge:
    """Bridge main.py sequence transitions into original DiPo flat transition memory."""

    def __init__(self, owner):
        self.owner = owner

    def put(self, local_obs_seq, global_obs_seq, action_seq, reward_seq, next_local_obs_seq, next_global_state_seq, done_seq):
        agent_id = self.owner.agent_id
        local_dim = self.owner.local_state_dim
        start = agent_id * local_dim
        end = (agent_id + 1) * local_dim

        local_seq = np.asarray(local_obs_seq, dtype=np.float32)[:, start:end]
        next_local_seq = np.asarray(next_local_obs_seq, dtype=np.float32)[:, start:end]

        # Flatten a sequence into a single state vector, keeping temporal information.
        state = local_seq.reshape(-1)
        next_state = next_local_seq.reshape(-1)

        action = np.asarray(action_seq, dtype=np.float32)[-1, agent_id, :].reshape(-1)
        reward = float(np.asarray(reward_seq, dtype=np.float32)[-1, agent_id])
        done = float(np.asarray(done_seq, dtype=np.float32)[-1, 0])
        mask = 0.0 if done > 0.5 else float(self.owner.args.gamma)

        self.owner.core.append_memory(state, action, reward, next_state, mask)


class DIPORepoAgent:
    """Adapter that runs the original DIPO/agent/DiPo.py in this project training loop."""

    def __init__(self, local_state_dim, global_state_dim, action_dim, args, device, agent_id, network_manager=None, seq_len=1):
        self.args = args
        self.device = device
        self.agent_id = agent_id
        self.local_state_dim = int(local_state_dim)
        self.seq_len = int(seq_len)

        low, high = args.action_bounds
        action_space = _ActionSpace(action_dim=action_dim, low=low, high=high)

        state_dim = self.local_state_dim * self.seq_len
        memory_size = int(getattr(args, 'memory_capacity', 10000))

        self.replay_memory = ReplayMemory(state_dim, action_dim, memory_size, self.device)
        self.repo_diffusion_memory = DiffusionMemory(state_dim, action_dim, memory_size, self.device)

        # Build an args object expected by original DiPo implementation.
        class _RepoArgs:
            pass

        repo_args = _RepoArgs()
        repo_args.policy_type = getattr(args, 'policy_type', 'Diffusion')
        repo_args.noise_ratio = getattr(args, 'noise_ratio', 1.0)
        repo_args.beta_schedule = getattr(args, 'beta_schedule', 'cosine')
        repo_args.n_timesteps = getattr(args, 'n_timesteps', 100)
        repo_args.diffusion_lr = float(args.learning_rates.get('diffusion', 3e-4))
        repo_args.critic_lr = float(args.learning_rates.get('critic', 3e-4))
        repo_args.action_lr = float(args.learning_rates.get('action', 0.03))
        repo_args.action_gradient_steps = int(getattr(args, 'action_gradient_steps', 20))
        repo_args.ratio = float(getattr(args, 'ratio', 0.1))
        repo_args.ac_grad_norm = float(getattr(args, 'ac_grad_norm', 1.0))
        repo_args.tau = float(getattr(args, 'tau', 0.005))
        repo_args.update_actor_target_every = int(getattr(args, 'update_actor_target_every', 1))

        self.core = DiPo(
            args=repo_args,
            state_dim=state_dim,
            action_space=action_space,
            memory=self.replay_memory,
            diffusion_memory=self.repo_diffusion_memory,
            device=self.device,
        )

        # Keep main.py compatibility.
        self.actor = self.core.actor
        self.diffusion_memory = _RepoMemoryBridge(self)
        self.all_agents = None

    def select_action(self, obs_seq, is_training, episode=0):
        if torch.is_tensor(obs_seq):
            seq_np = obs_seq.detach().cpu().numpy()
        else:
            seq_np = np.asarray(obs_seq, dtype=np.float32)

        # Expected incoming shape in main.py: [1, seq_len, local_dim].
        if seq_np.ndim == 3:
            seq_np = seq_np[0]

        state = np.asarray(seq_np, dtype=np.float32).reshape(-1)
        action = self.core.sample_action(state, eval=not is_training)
        return action

    def learn(self, agent_id, i_episode):
        # Scheme 1 fairness: warm up until replay memory is full (e.g. 1000 episodes * 10 steps = 10000 samples).
        if self._memory_size() < int(getattr(self.args, 'memory_capacity', 10000)):
            return None

        self.core.train(iterations=1, batch_size=int(self.args.batch_size), log_writer=None)
        return None

    def _memory_size(self):
        return self.replay_memory.capacity if self.replay_memory.full else self.replay_memory.idx

    def save_model(self, actor_path, critic_path, alliance_path=None):
        actor_file = actor_path if actor_path.endswith('.pt') else actor_path + '.pt'
        critic_file = critic_path if critic_path.endswith('.pt') else critic_path + '.pt'
        torch.save(self.core.actor.state_dict(), actor_file)
        torch.save(self.core.critic.state_dict(), critic_file)

    def load_model(self, actor_path, critic_path, alliance_path=None):
        actor_file = actor_path if actor_path.endswith('.pt') else actor_path + '.pt'
        critic_file = critic_path if critic_path.endswith('.pt') else critic_path + '.pt'

        if os.path.exists(actor_file):
            self.core.actor.load_state_dict(torch.load(actor_file, map_location=self.device))
        if os.path.exists(critic_file):
            self.core.critic.load_state_dict(torch.load(critic_file, map_location=self.device))

        self.core.actor_target.load_state_dict(self.core.actor.state_dict())
        self.core.critic_target.load_state_dict(self.core.critic.state_dict())

    def save_experience(self, path):
        base = path.rsplit('.', 1)[0]
        payload = {
            'replay': {
                'states': self.replay_memory.states,
                'actions': self.replay_memory.actions,
                'rewards': self.replay_memory.rewards,
                'next_states': self.replay_memory.next_states,
                'masks': self.replay_memory.masks,
                'idx': self.replay_memory.idx,
                'full': self.replay_memory.full,
            },
            'diff': {
                'states': self.repo_diffusion_memory.states,
                'best_actions': self.repo_diffusion_memory.best_actions,
                'idx': self.repo_diffusion_memory.idx,
                'full': self.repo_diffusion_memory.full,
            },
        }
        with open(base + '_repo_dipo_buffer.pkl', 'wb') as f:
            pickle.dump(payload, f)

    def load_experience(self, path):
        base = path.rsplit('.', 1)[0]
        file_path = base + '_repo_dipo_buffer.pkl'
        if not os.path.exists(file_path):
            return

        with open(file_path, 'rb') as f:
            payload = pickle.load(f)

        replay = payload.get('replay', {})
        diff = payload.get('diff', {})

        np.copyto(self.replay_memory.states, replay.get('states', self.replay_memory.states))
        np.copyto(self.replay_memory.actions, replay.get('actions', self.replay_memory.actions))
        np.copyto(self.replay_memory.rewards, replay.get('rewards', self.replay_memory.rewards))
        np.copyto(self.replay_memory.next_states, replay.get('next_states', self.replay_memory.next_states))
        np.copyto(self.replay_memory.masks, replay.get('masks', self.replay_memory.masks))
        self.replay_memory.idx = int(replay.get('idx', 0))
        self.replay_memory.full = bool(replay.get('full', False))

        np.copyto(self.repo_diffusion_memory.states, diff.get('states', self.repo_diffusion_memory.states))
        np.copyto(self.repo_diffusion_memory.best_actions, diff.get('best_actions', self.repo_diffusion_memory.best_actions))
        self.repo_diffusion_memory.idx = int(diff.get('idx', 0))
        self.repo_diffusion_memory.full = bool(diff.get('full', False))

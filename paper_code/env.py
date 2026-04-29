import itertools
import math
import tkinter as tk
import random
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict


@dataclass
class EnvConfig:
    """环境配置参数"""
    canvas_width: int = 405
    canvas_height: int = 400
    box_width: int = 15
    box_height: int = 40
    box_gap: int = 5
    action_bounds: Tuple[float, float] = (7.0, 9.0)
    linearity_threshold: float = 0.98
    local_obs_dim: int = 3  # 每个智能体的局部观察维度
    global_state_dim: int = None  # 全局状态维度（将在运行时设置）
    action_dim: int = 1

    # 扰动配置参数
    noise_std: float = 0.3              # 操作噪声标准差 1
    skew_range: Tuple[float, float] = (0.8, 1.0)  # 支架偏斜导致的动作效率范围 2
    undulation_amp: float = 0.4         # 煤层起伏导致的位置漂移幅值 3

    # 扰动开关 (由用户在初始化时选择)
    enable_noise: bool = False        # 是否启用操作噪声
    enable_skew: bool = False         # 是否启用支架严重偏斜
    enable_undulation: bool = False   # 是否启用煤层起伏极大

    # 添加奖励权重配置
    reward_weights: Dict[str, float] = field(default_factory=lambda: {
        'linearity': 0.8,  # 线性度权重
        'movement': 0.5,  # 移动奖励权重
    })

    # 位置标识值
    edge_agent_marker: float = -1.0  # 边缘智能体标识
    middle_agent_marker: float = 1.0  # 中间智能体标识


class MultiAgentEnv:
    def __init__(self, box_num: int, render: bool = True, 
                 enable_noise: bool = False, 
                 enable_skew: bool = False, 
                 enable_undulation: bool = False):
        """
        初始化多智能体环境
        :param box_num: 智能体数量
        :param render: 是否渲染
        :param enable_noise: 是否启用操作噪声
        :param enable_skew: 是否启用支架偏斜
        :param enable_undulation: 是否启用煤层起伏
        """
        self.config = EnvConfig()
        # 设置具体的扰动开关
        self.config.enable_noise = enable_noise
        self.config.enable_skew = enable_skew
        self.config.enable_undulation = enable_undulation
        
        self.num_agents = box_num
        self.render_enabled = render

        # 状态和动作维度
        self.local_obs_dim = 1  # 每个智能体的局部观察维度
        self.action_dim = 1

        # 初始化环境状态
        self.state = {
            'positions': {
                'top': [0.0] * self.num_agents,  # 初始化为0
                'left': [i * (self.config.box_width + self.config.box_gap)
                         for i in range(self.num_agents)]
            },
            'canvas_objects': {
                'boxes': [],
                'labels': []
            }
        }

        # 计算全局状态维度
        self.global_state_dim = len(self.state['positions']['top']) + 1  # 位置 + 线性度

        # 初始化渲染器
        self.renderer = self._init_renderer() if render else None

    def _init_renderer(self) -> Optional[dict]:
        """初始化渲染器"""
        root = tk.Tk()
        canvas = tk.Canvas(
            root,
            width=self.config.canvas_width,
            height=self.config.canvas_height,
            bg='white'
        )
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        return {
            'root': root,
            'canvas': canvas
        }

    def reset(self) -> Tuple[List[float], List[float]]:
        """重置环境到初始状态"""
        # 重置位置
        self.state['positions'] = self._generate_initial_positions()
        # print("self.state['positions']", self.state['positions'])

        # 重置渲染器
        if self.render_enabled:
            self._reset_canvas()

        # 获取观察和状态
        local_obs, global_state = self.get_obs()
        return local_obs, global_state

    def _generate_initial_positions(self) -> dict:
        """生成初始位置"""
        return {
            'top': [
                round(15 * random.random(), 3)
                for _ in range(self.num_agents)
            ],
            'left': [
                i * (self.config.box_width + self.config.box_gap) + 5
                for i in range(self.num_agents)
            ]
        }

    def _reset_canvas(self):
        """重置画布状态"""
        canvas = self.renderer['canvas']
        canvas.delete('all')  # 清除所有对象

        self.state['canvas_objects'] = {
            'boxes': [],
            'labels': []
        }

        # 创建新的视觉对象
        for i in range(self.num_agents):
            top = self.state['positions']['top'][i]
            left = self.state['positions']['left'][i]

            # 创建矩形
            box = canvas.create_rectangle(
                left, top,
                left + self.config.box_width,
                top + self.config.box_height,
                fill='#3498db',  # 使用蓝色填充（天蓝色）
                outline='#2c3e50',  # 使用深蓝色轮廓
                width=2  # 增加轮廓宽度，使其更明显
            )

            # 创建标签
            label = canvas.create_text(
                left + self.config.box_width / 2,
                top + self.config.box_height / 2,
                text=str(i + 1),
                fill='white',  # 白色文本
                font=('Arial', 9, 'bold'),  # 使用粗体字体增强可读性
            )

            self.state['canvas_objects']['boxes'].append(box)
            self.state['canvas_objects']['labels'].append(label)

    def get_obs(self) -> Tuple[List[float], List[float]]:
        """获取所有智能体的状态"""
        true_positions = self.state['positions']['top']
        
        # --- [新增] 传感器噪声逻辑 ---
        if self.config.enable_noise:
            # 如果启用了噪声，基于真实位置叠加高斯噪声作为观测位置
            # 这里的噪声只影响Agent看到的数值，不影响物理位置
            obs_positions = [p + np.random.normal(0, self.config.noise_std) for p in true_positions]
        else:
            obs_positions = list(true_positions)
            
        # 基于观测计算最大高度（Agent认为的最大高度）
        obs_max_height = float(np.max(obs_positions))
        obs_list = []

        # 每个智能体的局部观察 (使用观测数据)
        for i in range(self.num_agents):
            current_obs_pos = obs_positions[i]
            distance_to_max = float(obs_max_height - current_obs_pos)  # 与最大高度的距离

            local_obs = [
                round(distance_to_max, 3) 
            ]
            obs_list.append(local_obs)
            
        # 全局状态 (使用真实数据 - 上帝视角)
        # Critic网络通常使用真实状态进行训练
        true_max_height = float(np.max(true_positions))
        global_state = [float(true_max_height - true_positions[i]) for i in range(self.num_agents)]

        obs_list = [[round(x, 1) for x in agent_obs] for agent_obs in obs_list]
        obs = list(itertools.chain(*obs_list))
        global_state = [round(x, 1) for x in global_state]

        return obs, global_state

    def linearity_detection(self) -> Tuple[float, float]:
        """检测智能体位置的线性程度"""
        temp = 0
        position = self.state['positions']['top']
        # print("position     lin", position)
        max_pos = np.max(position)
        for i, state in enumerate(position):
            temp += abs(position[i] - max_pos)
        temp = np.round(temp, 4)

        real_linearity = -temp / self.num_agents
        relative_linearity = math.exp(-(temp / self.num_agents) * 0.25)

        return relative_linearity, real_linearity

    def compute_reward(self, actions, linearity):
        """计算奖励"""
        mov = sum((action - self.config.action_bounds[0]) / (self.config.action_bounds[1] - self.config.action_bounds[0]) for action in actions)
        mov /= self.num_agents  # 计算所有智能体动作的平均偏移
        mov *= 0.6  # 给偏移量设置一个权重（例如，0.6）

        # 计算奖励：结合线性度和动作的偏移量
        reward = self.config.reward_weights['linearity'] * linearity + self.config.reward_weights['movement'] * mov
        return reward

    def step(self, joint_action: List[float]) -> Tuple[List[float], List[float], List[float], float, bool]:
        """执行环境步进"""
        # 更新位置
        actual_actions = []

        for agent_i, action in enumerate(joint_action):
            # Ensure base action is within bounds before adding external perturbations
            actual_action = np.clip(action, self.config.action_bounds[0], self.config.action_bounds[1])
            
            # --- 扰动应用逻辑 ---
            
            # 1. 支架严重偏斜 (Support Skew)
            # 偏斜影响动作的传导效率，直接作用于 action
            if self.config.enable_skew:
                # 模拟偏斜导致的推移效率降低 (乘以一个 < 1 的系数)
                skew_efficiency = np.random.uniform(self.config.skew_range[0], self.config.skew_range[1])
                actual_action *= skew_efficiency
            
            # 2. 实际操作噪声 (Operational Noise)
            # [已移除] 传感器噪声不应直接作用于动作，而是作用于观测
            # if self.config.enable_noise:
            #     noise = np.random.normal(0, self.config.noise_std)
            #     actual_action += noise
                
            # 3. 煤层起伏极大 (Undulating Coal Seam)
            # 地形导致的位置漂移，独立于动作
            if self.config.enable_undulation:
                # 模拟由于地形导致的随机漂移/阻力
                undulation_drift = np.random.uniform(-self.config.undulation_amp, self.config.undulation_amp)
                actual_action += undulation_drift
            
            self.state['positions']['top'][agent_i] += actual_action
            actual_actions.append(actual_action)

        # 获取新状态
        next_local_obs, next_global = self.get_obs()
        relative_linearity, real_linearity = self.linearity_detection()

        done = real_linearity > self.config.linearity_threshold

        reward = self.compute_reward(joint_action, relative_linearity)
        rewards = [reward] * self.num_agents

        # 渲染更新
        if self.render_enabled:
            try:
                self._update_render(actual_actions)
            except tk.TclError:
                print("渲染窗口已关闭，停止渲染。")
                self.render_enabled = False

        return next_local_obs, next_global, rewards, real_linearity, done

    def _update_render(self, joint_action: List[float]):
        """更新渲染状态"""
        canvas = self.renderer['canvas']
        for i, action in enumerate(joint_action):
            canvas.move(self.state['canvas_objects']['boxes'][i], 0, action)
            canvas.move(self.state['canvas_objects']['labels'][i], 0, action)
        canvas.update()

    def render(self):
        """启动渲染循环"""
        if self.render_enabled:
            self.renderer['root'].mainloop()

    def close(self):
        """关闭环境"""
        if self.render_enabled:
            self.renderer['root'].destroy()

    @property
    def action_space(self) -> Tuple[float, float]:
        """动作空间范围"""
        return self.config.action_bounds

    @property
    def observation_space(self) -> Tuple[int, int, int]:
        """观察空间维度"""
        return self.local_obs_dim, self.global_state_dim, self.config.action_dim
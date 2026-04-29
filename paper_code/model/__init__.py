import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Tuple, Optional, List
from debug_utils import debug_print


def init_weights(m):
    """
    Apply orthogonal initialization to the weights of the model.
    """
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif isinstance(m, (nn.LSTM, nn.GRU)):
        for name, param in m.named_parameters():
            if 'weight_ih' in name:
                nn.init.orthogonal_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)


# ------------------------------
# 神经网络基类（基础工具）
# ------------------------------
class NetworkBase(nn.Module):
    """神经网络基类：提供统一的权重初始化方法和设备管理"""

    def __init__(self):
        super(NetworkBase, self).__init__()
        self._device = torch.device('cpu')  # 默认设备

    @property
    def device(self) -> torch.device:
        """获取模型当前设备"""
        return self._device

    def to(self, device: torch.device, *args, **kwargs) -> nn.Module:
        """重写to方法，跟踪设备变化"""
        self._device = device
        return super().to(device, *args, **kwargs)

    def init_layers(self, layers: List[nn.Module]) -> None:
        """
        初始化网络层权重
        :param layers: 待初始化的层列表（支持Linear、LSTM、GRU、RNN）
        """
        for layer in layers:
            if isinstance(layer, nn.Linear):
                # 线性层：正交初始化权重，偏置置零
                nn.init.orthogonal_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)
            elif isinstance(layer, (nn.GRU, nn.LSTM, nn.RNN)):
                # RNN类层：分别初始化输入权重、隐状态权重、偏置
                for name, param in layer.named_parameters():
                    if 'weight_ih' in name:  # 输入到隐状态的权重
                        nn.init.orthogonal_(param)
                    elif 'weight_hh' in name:  # 隐状态到隐状态的权重
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:  # 偏置项
                        # 初始化遗忘门偏置为1.0，帮助保留历史信息
                        if 'lstm' in str(type(layer)).lower():
                            # LSTM的bias分为四段: input, forget, cell, output
                            chunks = param.chunk(4, 0)
                            nn.init.constant_(chunks[0], 0.0)  # input gate
                            nn.init.constant_(chunks[1], 1.0)  # forget gate
                            nn.init.constant_(chunks[2], 0.0)  # cell gate
                            nn.init.constant_(chunks[3], 0.0)  # output gate
                        else:
                            nn.init.constant_(param, 0.0)


class LstmLayer(nn.Module):
    def __init__(self, input_width: int, state_width: int, num_layers: int = 1,
                 batch_first: bool = True, dropout: float = 0.0, recurrent_dropout: float = 0.0):
        super(LstmLayer, self).__init__()
        self.input_width = input_width
        self.state_width = state_width
        self.num_layers = num_layers
        self.batch_first = batch_first

        self.lstm_core = nn.LSTM(
            input_size=input_width,
            hidden_size=state_width,
            num_layers=num_layers,
            batch_first=batch_first,
            bias=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # 循环dropout（对隐状态应用dropout）
        self.recurrent_dropout = nn.Dropout(recurrent_dropout) if recurrent_dropout > 0 else None

        # 状态缓存：避免无用的detach操作
        self.hidden_state: Optional[torch.Tensor] = None
        self.cell_state: Optional[torch.Tensor] = None

    def reset_state(self, batch_size: int = 1, device: Optional[torch.device] = None) -> None:
        """重置LSTM状态"""
        device = device or next(self.parameters()).device
        self.hidden_state = torch.zeros(self.num_layers, batch_size, self.state_width, device=device)
        self.cell_state = torch.zeros(self.num_layers, batch_size, self.state_width, device=device)

    def forward(self, x: torch.Tensor, reset_state: bool = False) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        current_batch_size = x.size(0)

        # 调试信息：打印输入的形状
        # debug_print(f"=== LSTM Layer ===")
        # debug_print(f"输入形状: {x.shape}")
        # debug_print(f"当前批次大小: {current_batch_size}")

        # 重置状态或状态批量大小不匹配时重新初始化
        if reset_state or self.hidden_state is None or self.hidden_state.size(1) != current_batch_size:
            # debug_print(f"🚀 重置LSTM状态: batch_size={current_batch_size}")
            self.reset_state(batch_size=current_batch_size, device=x.device)
        else:
            # debug_print(f"✅ 使用现有LSTM状态")
            pass

        # 应用循环dropout到隐状态
        if self.recurrent_dropout is not None and self.training:
            hidden_state = self.recurrent_dropout(self.hidden_state)
            cell_state = self.recurrent_dropout(self.cell_state)
        else:
            hidden_state, cell_state = self.hidden_state, self.cell_state

        # LSTM核心计算
        output, (h_n, c_n) = self.lstm_core(x, (hidden_state, cell_state))

        # 在训练模式下更新状态
        if self.training:
            self.hidden_state = h_n.detach()  # 保持与梯度流无关
            self.cell_state = c_n.detach()
        else:
            self.hidden_state = h_n  # 评估模式下保持状态不detach
            self.cell_state = c_n

        return output, (h_n, c_n)


class NoLstmLayer(nn.Module):
    """无LSTM的特征提取层，用于替代LSTM层做对比实验"""

    def __init__(self, input_width: int, state_width: int, dropout: float = 0.0):
        super(NoLstmLayer, self).__init__()
        self.input_width = input_width
        self.state_width = state_width
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.fc = nn.Linear(input_width, state_width)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor, reset_state: bool = False) -> Tuple[torch.Tensor, None]:
        """
        前向传播，模拟LSTM的输出格式但不使用时序依赖
        :param x: 输入张量 [batch, seq_len, input_width]
        :param reset_state: 占位参数，保持接口一致
        :return: 输出特征 [batch, seq_len, state_width]
        """
        batch_size, seq_len, input_dim = x.shape
        # 展平处理每个时间步
        x_reshaped = x.reshape(batch_size * seq_len, input_dim)
        output = self.fc(x_reshaped)
        output = self.activation(output)
        if self.dropout is not None:
            output = self.dropout(output)
        # 恢复时序维度
        output = output.reshape(batch_size, seq_len, self.state_width)
        return output, None

    def reset_state(self, batch_size: int = 1, device: Optional[torch.device] = None) -> None:
        """占位方法，保持接口一致"""
        pass


# ------------------------------
# 联盟网络（Alliance）- 支持时序输入输出
# ------------------------------
class Alliance(NetworkBase):
    """联盟网络：输入时序全局状态，输出带时序维度的二值化联盟掩码"""

    def __init__(self, all_state_dim: int, num_agent: int, seq_len: int = 10,
                 use_lstm: bool = True,
                 dropout: float = 0.2, recurrent_dropout: float = 0.2):
        super(Alliance, self).__init__()

        self.config = {
            'dims': {
                'state': all_state_dim,  # 全局状态维度
                'hidden': [64, 64],  # 隐藏层维度
                'output': num_agent,  # 输出维度=智能体数量
                'seq_len': seq_len  # 时序长度
            },
            'dropout': dropout,
            'use_lstm': use_lstm
        }

        # 根据开关选择特征提取器
        if use_lstm:
            self.feature_extractor = LstmLayer(
                input_width=self.config['dims']['state'],
                state_width=16,  # LSTM隐藏层维度
                batch_first=True,
                dropout=dropout,
                recurrent_dropout=recurrent_dropout
            )
        else:
            self.feature_extractor = NoLstmLayer(
                input_width=self.config['dims']['state'],
                state_width=16,  # 保持与LSTM输出维度一致
                dropout=dropout
            )

        # 特征融合与掩码生成网络 - 增加层归一化
        self.feature_net = nn.Sequential(
            nn.Linear(16, self.config['dims']['hidden'][0]),
            nn.LayerNorm(self.config['dims']['hidden'][0]),  # 第一层层归一化
            nn.ReLU(),
            nn.Dropout(self.config['dropout']),
            nn.Linear(self.config['dims']['hidden'][0], self.config['dims']['hidden'][1]),
            nn.LayerNorm(self.config['dims']['hidden'][1]),  # 第二层层归一化
            nn.ReLU(),
            nn.Dropout(self.config['dropout'])
        )

        # 时序掩码输出层
        self.mask_layer = nn.Sequential(
            nn.Linear(self.config['dims']['hidden'][1], self.config['dims']['output']),
            nn.Sigmoid()
        )

        # 初始化权重
        # 根据特征提取器类型初始化对应层
        if use_lstm:
            self.init_layers([self.feature_extractor.lstm_core])
        else:
            self.init_layers([self.feature_extractor.fc])
        self.init_layers([layer for layer in self.feature_net if isinstance(layer, nn.Linear)])
        self.init_layers([layer for layer in self.mask_layer if isinstance(layer, nn.Linear)])

    def forward(self, x: torch.Tensor, reset_state: bool = False) -> torch.Tensor:
        """
        前向传播：输入时序全局状态，输出时序联盟掩码
        :param x: 时序全局状态，形状[batch, seq_len, state_dim]
        :return: 联盟掩码，形状[batch, seq_len, num_agent]
        """
        # 特征提取（LSTM或NoLSTM）
        features, _ = self.feature_extractor(x, reset_state=reset_state)  # [batch, seq_len, 16]

        # 处理每个时间步的特征
        batch_size, seq_len, feat_dim = features.shape
        features_reshaped = features.reshape(batch_size * seq_len, feat_dim)  # [batch*seq_len, 16]

        # 特征提取与掩码生成
        features_processed = self.feature_net(features_reshaped)  # [batch*seq_len, 64]
        mask_logits = self.mask_layer(features_processed)  # [batch*seq_len, num_agent]

        # 重塑回时序维度
        mask = mask_logits.reshape(batch_size, seq_len, self.config['dims']['output'])  # [batch, seq_len, num_agent]

        # 二值化输出（硬阈值+梯度保留技巧）
        binary_mask = (mask > 0.5).float() + mask - mask.detach()
        return binary_mask

    def reset_lstm_state(self, batch_size: int = 1) -> None:
        """重置状态（如果使用LSTM）"""
        if self.config['use_lstm']:
            self.feature_extractor.reset_state(batch_size=batch_size)


# ------------------------------
# 评论家网络（Critic）
# ------------------------------
class Critic(NetworkBase):
    def __init__(self, state_dim: int, action_dim: int, num_agents: int,
                 with_mask: bool = True,
                 use_lstm: bool = True,
                 lstm_state_width: int = 32,
                 dropout: float = 0.2,
                 recurrent_dropout: float = 0.2):
        super(Critic, self).__init__()
        self.config = {
            'with_mask': with_mask,
            'dims': {
                'state': state_dim,
                'action': action_dim * num_agents,
                'lstm_state': lstm_state_width,
                'hidden': [256, 256]
            },
            'dropout': dropout,
            'use_lstm': use_lstm
        }

        # 根据开关选择特征提取器
        if use_lstm:
            self.feature_extractor = LstmLayer(
                input_width=self.config['dims']['state'],
                state_width=self.config['dims']['lstm_state'],
                batch_first=True,
                dropout=dropout,
                recurrent_dropout=recurrent_dropout
            )
        else:
            self.feature_extractor = NoLstmLayer(
                input_width=self.config['dims']['state'],
                state_width=self.config['dims']['lstm_state'],
                dropout=dropout
            )

        # 双Q网络 - 增加更多层归一化
        input_dim = self.config['dims']['lstm_state'] + self.config['dims']['action']

        # Q1网络
        self.q1_net = nn.Sequential(
            nn.Linear(input_dim, self.config['dims']['hidden'][0]),
            nn.LayerNorm(self.config['dims']['hidden'][0]),  # 第一层层归一化
            nn.ReLU(),
            nn.Dropout(self.config['dropout']),
            nn.Linear(self.config['dims']['hidden'][0], self.config['dims']['hidden'][1]),
            nn.LayerNorm(self.config['dims']['hidden'][1]),  # 第二层层归一化
            nn.ReLU(),
            nn.Dropout(self.config['dropout']),
            nn.Linear(self.config['dims']['hidden'][1], 1)
        )

        # Q2网络
        self.q2_net = nn.Sequential(
            nn.Linear(input_dim, self.config['dims']['hidden'][0]),
            nn.LayerNorm(self.config['dims']['hidden'][0]),  # 第一层层归一化
            nn.ReLU(),
            nn.Dropout(self.config['dropout']),
            nn.Linear(self.config['dims']['hidden'][0], self.config['dims']['hidden'][1]),
            nn.LayerNorm(self.config['dims']['hidden'][1]),  # 第二层层归一化
            nn.ReLU(),
            nn.Dropout(self.config['dropout']),
            nn.Linear(self.config['dims']['hidden'][1], 1)
        )

        self.state_weight_net = nn.Sequential(
                    nn.Linear(self.config['dims']['lstm_state'], 128),
                    nn.LayerNorm(128),
                    nn.ReLU(),
                    nn.Dropout(self.config['dropout']),
                    nn.Linear(128, 1)  # 每个时间步的权重
                )

        # 初始化权重
        if use_lstm:
            self.init_layers([self.feature_extractor.lstm_core])
        else:
            self.init_layers([self.feature_extractor.fc])

        self.init_layers([layer for layer in self.state_weight_net if isinstance(layer, nn.Linear)])
        self.init_layers([layer for layer in self.q1_net if isinstance(layer, nn.Linear)])
        self.init_layers([layer for layer in self.q2_net if isinstance(layer, nn.Linear)])

    def forward(self, state_seq, action, mask=None, reset_lstm=False):
        """前向传播计算时序Q值 [batch, seq_len, 1]"""
        masked_action = action.clone()
        if self.config['with_mask'] and mask is not None:
            if mask.size(1) != action.size(1):
                mask = torch.nn.functional.interpolate(
                    mask.transpose(1, 2),
                    size=action.size(1),
                    mode='nearest'
                ).transpose(1, 2)
            masked_action = action * mask

        # 特征提取（LSTM或NoLSTM）
        features, _ = self.feature_extractor(state_seq, reset_state=reset_lstm)  # [batch, seq_len, lstm_state]
        # 计算每个时间步的状态权重
        state_weights = self.state_weight_net(features)  # [batch, seq_len, 1]
        weighted_feature = features * state_weights  # [batch, seq_len, lstm_state]

        # 拼接特征与动作
        sa_feature = torch.cat((weighted_feature, masked_action), dim=-1)  # [batch, seq_len, lstm_state+action_dim]

        # 计算Q值
        q1 = self.q1_net(sa_feature)  # [batch, seq_len, 1]
        q2 = self.q2_net(sa_feature)  # [batch, seq_len, 1]

        return q1, q2

    def reset_lstm_state(self, batch_size: int = 1) -> None:
        """重置状态（如果使用LSTM）"""
        if self.config['use_lstm']:
            self.feature_extractor.reset_state(batch_size=batch_size)


# ------------------------------
# 演员网络（Actor）
# ------------------------------
class Actor(NetworkBase):
    def __init__(self, state_dim: int, action_min: torch.Tensor, action_max: torch.Tensor,
                 use_lstm: bool = True,
                 lstm_state_width: int = 32,
                 dropout: float = 0.2,
                 recurrent_dropout: float = 0.2):
        super(Actor, self).__init__()
        self.config = {
            'action_bounds': (action_min, action_max),
            'dims': {
                'state': state_dim,
                'lstm_state': lstm_state_width,
                'hidden': [128, 64]  # 增加隐藏层维度以支持更多归一化层
            },
            'dropout': dropout,
            'use_lstm': use_lstm
        }

        # 根据开关选择特征提取器
        if use_lstm:
            self.feature_extractor = LstmLayer(
                input_width=self.config['dims']['state'],
                state_width=self.config['dims']['lstm_state'],
                batch_first=True,
                dropout=dropout,
                recurrent_dropout=recurrent_dropout
            )
        else:
            self.feature_extractor = NoLstmLayer(
                input_width=self.config['dims']['state'],
                state_width=self.config['dims']['lstm_state'],
                dropout=dropout
            )

        # 动作生成网络 - 增加更多层和归一化
        self.action_net = nn.Sequential(
            nn.Linear(self.config['dims']['lstm_state'], self.config['dims']['hidden'][0]),
            nn.LayerNorm(self.config['dims']['hidden'][0]),  # 第一层层归一化
            nn.ReLU(),
            nn.Dropout(self.config['dropout']),
            nn.Linear(self.config['dims']['hidden'][0], self.config['dims']['hidden'][1]),
            nn.LayerNorm(self.config['dims']['hidden'][1]),  # 第二层层归一化
            nn.ReLU(),
            nn.Dropout(self.config['dropout']),
            nn.Linear(self.config['dims']['hidden'][1], 1)  # 为每个时序步输出单个动作值
        )

        # 初始化权重
        if use_lstm:
            self.init_layers([self.feature_extractor.lstm_core])
        else:
            self.init_layers([self.feature_extractor.fc])
        self.init_layers([layer for layer in self.action_net if isinstance(layer, nn.Linear)])

    def forward(self, state_seq: torch.Tensor, reset_lstm: bool = False) -> torch.Tensor:
        # 特征提取（LSTM或NoLSTM）
        features, _ = self.feature_extractor(state_seq, reset_state=reset_lstm)

        # 为每个时间步生成动作
        batch_size, seq_len, feat_dim = features.shape
        features_reshaped = features.reshape(batch_size * seq_len, feat_dim)
        action_logit_reshaped = self.action_net(features_reshaped)
        action_logit = action_logit_reshaped.reshape(batch_size, seq_len, 1)

        # 映射到动作空间
        action_tanh = torch.tanh(action_logit)
        action_min, action_max = self.config['action_bounds']
        action = action_min + (action_tanh + 1.0) * (action_max - action_min) / 2.0

        return action

    def reset_lstm_state(self, batch_size: int = 1) -> None:
        """重置状态（如果使用LSTM）"""
        if self.config['use_lstm']:
            self.feature_extractor.reset_state(batch_size=batch_size)


# ------------------------------
# SHAQ Network Components
# ------------------------------
class SHAQNetwork(NetworkBase):
    """Local Q-Network for each agent in SHAQ"""
    def __init__(self, state_dim, n_actions, use_lstm=True, lstm_hidden=64):
        super(SHAQNetwork, self).__init__()
        self.use_lstm = use_lstm
        self.lstm_hidden = lstm_hidden
        
        # 统一使用feature_extractor
        if use_lstm:
            self.feature_extractor = LstmLayer(
                input_width=state_dim,
                state_width=lstm_hidden,
                batch_first=True
            )
        else:
            self.feature_extractor = NoLstmLayer(
                input_width=state_dim,
                state_width=lstm_hidden
            )
            
        self.fc2 = nn.Linear(lstm_hidden, n_actions)
        
        # Init layers
        if use_lstm:
             self.init_layers([self.feature_extractor.lstm_core])
        else:
             self.init_layers([self.feature_extractor.fc])
        self.init_layers([self.fc2])

    def reset_lstm_state(self, batch_size: int = 1) -> None:
        if self.use_lstm:
            self.feature_extractor.reset_state(batch_size=batch_size)

    def forward(self, x, hidden=None, reset_state=True):
        # x: [batch, seq_len, state_dim]
        # hidden argument is ignored as we use internal state management via LstmLayer
        
        features, _ = self.feature_extractor(x, reset_state=reset_state) # [batch, seq_len, hidden]
        q_values = self.fc2(features) # [batch, seq_len, n_actions]
        return q_values, None


class SHAQMixer(NetworkBase):
    """
    SHAQ Mixer implementation based on https://github.com/hsvgbkhgbv/shapley-q-learning
    """
    def __init__(self, n_agents, state_dim, mixing_embed_dim=32, hypernet_layers=1, sample_size=5):
        super(SHAQMixer, self).__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.embed_dim = mixing_embed_dim
        self.sample_size = sample_size
        self.hypernet_layers = hypernet_layers

        if hypernet_layers == 1:
            self.hyper_w_1 = nn.Linear(self.state_dim, self.embed_dim * 2)
            self.hyper_w_final = nn.Linear(self.state_dim, self.embed_dim)
        elif hypernet_layers == 2:
            self.hyper_w_1 = nn.Sequential(nn.Linear(self.state_dim, self.embed_dim),
                                           nn.ReLU(),
                                           nn.Linear(self.embed_dim, self.embed_dim * 2))
            self.hyper_w_final = nn.Sequential(nn.Linear(self.state_dim, self.embed_dim),
                                           nn.ReLU(),
                                           nn.Linear(self.embed_dim, self.embed_dim))

        self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)
        self.hyper_b_2 = nn.Sequential(nn.Linear(self.state_dim, self.embed_dim),
                                       nn.ReLU(),
                                       nn.Linear(self.embed_dim, 1))

    def sample_grandcoalitions(self, batch_size):
        # Create sequence set (lower triangular matrix)
        seq_set = torch.tril(torch.ones(self.n_agents, self.n_agents, device=self.device), diagonal=0)
        
        # Sample random permutations
        # We need [batch_size * sample_size, n_agents]
        # Since torch.multinomial doesn't support batching well for permutations without replacement easily in older versions properly or implies specific logic
        # The repo uses: th.multinomial(th.ones(...)/n, n, replacement=False)
        # This samples indices [0..n-1] without replacement.
        weights = torch.ones(batch_size * self.sample_size, self.n_agents, device=self.device) / self.n_agents
        grand_coalitions_pos = torch.multinomial(weights, self.n_agents, replacement=False)
        
        individual_map = torch.zeros(batch_size * self.sample_size * self.n_agents, self.n_agents, device=self.device)
        # Scatter ones to indicate position
        individual_map.scatter_(1, grand_coalitions_pos.contiguous().view(-1, 1), 1)
        individual_map = individual_map.contiguous().view(batch_size, self.sample_size, self.n_agents, self.n_agents)
        
        # Matrix multiplication to get subcoalitions based on sequence
        subcoalition_map = torch.matmul(individual_map, seq_set)

        # Construct grand_coalitions indices
        offset = (torch.arange(batch_size * self.sample_size, device=self.device) * self.n_agents).reshape(-1, 1)
        grand_coalitions_pos_alter = grand_coalitions_pos + offset
        
        grand_coalitions = torch.zeros(batch_size * self.sample_size * self.n_agents, dtype=torch.long, device=self.device)
        grand_coalitions[grand_coalitions_pos_alter.flatten()] = torch.arange(batch_size * self.sample_size * self.n_agents, device=self.device)
        
        grand_coalitions = grand_coalitions.reshape(batch_size * self.sample_size, self.n_agents) - offset
        grand_coalitions = grand_coalitions.unsqueeze(1).expand(batch_size * self.sample_size, 
                                                            self.n_agents, 
                                                            self.n_agents).contiguous().view(batch_size, 
                                                                                        self.sample_size, 
                                                                                        self.n_agents, 
                                                                                        self.n_agents)
                                                                                        
        return subcoalition_map, individual_map, grand_coalitions

    def get_alpha_estimate(self, states, agent_qs):
        # states: [batch, state_dim]
        # agent_qs: [batch, n_agents, 1]
        
        batch_size = states.size(0)

        # get subcoalition map including agent i
        subcoalition_map, individual_map, grand_coalitions = self.sample_grandcoalitions(batch_size) # shape = (b, n_s, n, n)

        # reshape the grand coalition map
        grand_coalitions = grand_coalitions.unsqueeze(-1).expand(batch_size, 
                                                               self.sample_size, 
                                                               self.n_agents, 
                                                               self.n_agents, 
                                                               1) # shape = (b, n_s, n, n, 1)

        # remove agent i from the subcoalition map
        subcoalition_map_no_i = subcoalition_map - individual_map
        subcoalition_map_no_i = subcoalition_map_no_i.unsqueeze(-1).expand(batch_size, 
                                                                         self.sample_size, 
                                                                         self.n_agents, 
                                                                         self.n_agents, 
                                                                         1) # shape = (b, n_s, n, n, 1)
        
        # reshape actions for further process on coalitions
        # agent_qs shape input is [Batch, N, 1] usually or [Batch, N]
        if agent_qs.dim() == 2:
            agent_qs = agent_qs.unsqueeze(-1)
            
        reshape_agent_qs = agent_qs.unsqueeze(1).unsqueeze(2).expand(batch_size, 
                                                                   self.sample_size, 
                                                                   self.n_agents, 
                                                                   self.n_agents, 
                                                                   1).gather(3, grand_coalitions) 
        # shape = (b, n, 1) -> (b, 1, 1, n, 1) -> (b, n_s, n, n, 1)

        # get actions of its coalition members for each agent
        agent_qs_coalition = reshape_agent_qs * subcoalition_map_no_i 

        # get actions vector of its coalition members for each agent
        subcoalition_map_no_i_ = subcoalition_map_no_i.sum(dim=-2).clone()
        subcoalition_map_no_i_[subcoalition_map_no_i.sum(dim=-2)==0] = 1
        agent_qs_coalition_norm_vec = agent_qs_coalition.sum(dim=-2) / subcoalition_map_no_i_ # shape = (b, n_s, n, 1)

        # get action vector of each agent
        agent_qs_individual = agent_qs.unsqueeze(1).expand_as(agent_qs_coalition_norm_vec) # shape = (b, n_s, n, 1)

        reshape_agent_qs_coalition_norm_vec = agent_qs_coalition_norm_vec.contiguous().view(-1, 1)
        reshape_agent_qs_individual = agent_qs_individual.contiguous().view(-1, 1) 
        
        reshape_states = states.unsqueeze(1).unsqueeze(2).expand(batch_size, self.sample_size, self.n_agents, self.state_dim).contiguous().view(-1, self.state_dim)

        inputs = torch.cat([reshape_agent_qs_coalition_norm_vec, reshape_agent_qs_individual], dim=-1).unsqueeze(1) # shape = (b*n_s*n, 1, 2)

        # First layer
        w1 = torch.abs(self.hyper_w_1(reshape_states))
        b1 = self.hyper_b_1(reshape_states)
        w1 = w1.view(-1, 2, self.embed_dim)
        b1 = b1.view(-1, 1, self.embed_dim)

        hidden = F.elu(torch.bmm(inputs, w1) + b1)
        
        # Second layer
        w_final = torch.abs(self.hyper_w_final(reshape_states))
        w_final = w_final.view(-1, self.embed_dim, 1)
        b2 = self.hyper_b_2(reshape_states).view(-1, 1, 1)
        
        # Compute final output
        y = torch.bmm(hidden, w_final) + b2
        
        # Reshape and return
        alpha_estimates = torch.abs(y).view(batch_size, self.sample_size, self.n_agents) 

        # normalise among the sample_size
        alpha_estimates = alpha_estimates.mean(dim=1) # shape = (b, n)

        return alpha_estimates

    def forward(self, agent_qs, states, max_filter=None, target=False):
        # Modified forward to match signature needed but keep logic
        # agent_qs: [batch, seq_len, n_agents] or [batch, n_agents, 1]
        # states: [batch, seq_len, state_dim]
        
        # We process everything flat
        bs = agent_qs.size(0)
        sl = agent_qs.size(1) if agent_qs.dim() > 2 else 1
        
        flat_agent_qs = agent_qs.reshape(-1, self.n_agents, 1)
        flat_states = states.reshape(-1, self.state_dim)
        
        if target:
            # Target VDN mode (?) or SHAQ target logic
            # Repo says: if target: return th.sum(agent_qs, dim=2, keepdim=True)
            return torch.sum(agent_qs, dim=-1 if agent_qs.dim() == 2 else -1, keepdim=True)
            
        else:
            # Calculate Alphas
            alpha_estimates = self.get_alpha_estimate(flat_states, flat_agent_qs)
            # restrict range [1, inf)
            alpha_estimates = alpha_estimates + 1
            
            alpha_estimates = alpha_estimates.contiguous().view(bs, sl, self.n_agents)
            
            if max_filter is None:
                max_filter = torch.zeros_like(agent_qs) # Assume no max filtering by default if not provided
            
            non_max_filter = 1 - max_filter
            
            # Weighted Sum
            # (alpha * non_max + max) * qs
            q_tot = ((alpha_estimates * non_max_filter + max_filter) * agent_qs).sum(dim=-1, keepdim=True)
            return q_tot


# ------------------------------
# SQDDPG Neural Networks
# ------------------------------
class SQDDPG_Network(NetworkBase):
    """
    SQDDPG网络：实现了SQDDPG算法所需的策略网络和价值网络结构
    """
    def __init__(self, obs_dim: int, act_dim: int, hid_dim: int, n_agents: int, 
                 use_lstm: bool = False, device: Optional[torch.device] = None):
        super(SQDDPG_Network, self).__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hid_dim = hid_dim
        self.n_ = n_agents
        self.use_lstm = use_lstm
        if device:
             self._device = device
        else:
             self._device = torch.device('cpu')
        
        # Policy Network (Action Dicts) - 策略网络组件
        self.action_dicts = nn.ModuleList()
        # Value Network (Value Dicts) - 价值网络组件
        self.value_dicts = nn.ModuleList()
        
        # 特征提取器 (每个智能体一个)
        self.feature_extractors = nn.ModuleList()

        for i in range(self.n_):
            # 1. 特征提取器
            if use_lstm:
                fe = LstmLayer(input_width=obs_dim, state_width=hid_dim, batch_first=True)
                self.init_layers([fe.lstm_core])
            else:
                fe = NoLstmLayer(input_width=obs_dim, state_width=hid_dim)
                self.init_layers([fe.fc])
            self.feature_extractors.append(fe)

            # 2. Policy Net components for agent i
            # 输入来自特征提取器 (hid_dim)
            self.action_dicts.append(nn.ModuleDict({
                'layer_2': nn.Linear(hid_dim, hid_dim),
                'action_head': nn.Linear(hid_dim, act_dim)
            }))
            
            # 3. Value Net components for agent i
            # 输入维度为所有智能体的 (特征维度+动作维度) 之和
            # 注意：如果使用LSTM，我们使用LSTM输出的hidden state作为特征
            val_input_dim = (self.hid_dim + self.act_dim) * self.n_
            self.value_dicts.append(nn.ModuleDict({
                'layer_1': nn.Linear(val_input_dim, self.hid_dim),
                'layer_2': nn.Linear(self.hid_dim, self.hid_dim),
                'value_head': nn.Linear(self.hid_dim, 1)
            }))
            
        self.init_layers(list(self.action_dicts) + list(self.value_dicts))

    def reset_lstm_state(self, batch_size: int = 1) -> None:
        if self.use_lstm:
            for fe in self.feature_extractors:
                fe.reset_state(batch_size=batch_size)

    def get_features(self, obs: torch.Tensor, reset_state=True):
        """
        提取特征
        :param obs: [Batch, Seq, N, ObsDim] 或 [Batch, N, ObsDim]
        :return: [Batch, Seq, N, HidDim]
        """
        if obs.dim() == 4: # [Batch, Seq, N, ObsDim]
            batch_size, seq_len, n_agents, feature_dim = obs.shape
        else:
            # Assuming [Batch, N, ObsDim]
            batch_size, n_agents, feature_dim = obs.shape
            seq_len = 1
            obs = obs.unsqueeze(1) # [Batch, 1, N, ObsDim]

        features_list = []
        for i in range(self.n_):
            agent_obs = obs[:, :, i, :]
            feat, _ = self.feature_extractors[i](agent_obs, reset_state=reset_state)
            features_list.append(feat)

        return torch.stack(features_list, dim=2) # [Batch, Seq, N, HidDim]

    def policy(self, obs: torch.Tensor, reset_state=True):
        # obs: [Batch, Seq, N, ObsDim] or [Batch, N, ObsDim] usually handled by calling code
        # But here logic requires extracting features first.
        # obs dimensions check
        if obs.dim() == 4: # [Batch, Seq, N, ObsDim]
            batch_size, seq_len, n_agents, feature_dim = obs.shape
        else: 
            # Assuming [Batch, N, ObsDim] - unsqueeze seq dim
             batch_size, n_agents, feature_dim = obs.shape
             seq_len = 1
             obs = obs.unsqueeze(1)

        actions = []
        for i in range(self.n_):
            # Extract obs for agent i: [Batch, Seq, ObsDim]
            agent_obs = obs[:, :, i, :]
            
            # Feature Extraction
            feat, _ = self.feature_extractors[i](agent_obs, reset_state=reset_state) 
            # feat: [Batch, Seq, HidDim]
            
            # Policy Head
            x = F.relu(self.action_dicts[i]['layer_2'](feat))
            action = torch.tanh(self.action_dicts[i]['action_head'](x)) # [Batch, Seq, ActDim]
            actions.append(action)
            
        return torch.stack(actions, dim=2) # [Batch, Seq, N, ActDim]

# -----------------------------------------------------------------------------#
# ----------------------------- DIPO Components ------------------------------#
# -----------------------------------------------------------------------------#

import copy
import time

def dipo_init_weights(m):
    def truncated_normal_init(t, mean=0.0, std=0.01):
        torch.nn.init.normal_(t, mean=mean, std=std)
        while True:
            cond = torch.logical_or(t < mean - 2 * std, t > mean + 2 * std)
            if not torch.sum(cond):
                break
            t = torch.where(cond, torch.nn.init.normal_(torch.ones(t.shape), mean=mean, std=std), t)
        return t

    if type(m) == nn.Linear:
        input_dim = m.in_features
        truncated_normal_init(m.weight, std=1 / (2 * np.sqrt(input_dim)))
        m.bias.data.fill_(0.0)

class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

def cosine_beta_schedule(timesteps, s=0.008, dtype=torch.float32):
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas_clipped = np.clip(betas, a_min=0, a_max=0.999)
    return torch.tensor(betas_clipped, dtype=dtype)

def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=2e-2, dtype=torch.float32):
    betas = np.linspace(beta_start, beta_end, timesteps)
    return torch.tensor(betas, dtype=dtype)

def vp_beta_schedule(timesteps, dtype=torch.float32):
    t = np.arange(1, timesteps + 1)
    T = timesteps
    b_max = 10.
    b_min = 0.1
    alpha = np.exp(-b_min / T - 0.5 * (b_max - b_min) * (2 * t - 1) / T ** 2)
    betas = 1 - alpha
    return torch.tensor(betas, dtype=dtype)

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


class WeightedLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, pred, targ, weights=1.0):
        loss = self._loss(pred, targ)
        weighted_loss = (loss * weights).mean()
        return weighted_loss

class WeightedL1(WeightedLoss):
    def _loss(self, pred, targ):
        return torch.abs(pred - targ)

class WeightedL2(WeightedLoss):
    def _loss(self, pred, targ):
        return F.mse_loss(pred, targ, reduction='none')

Losses = {
    'l1': WeightedL1,
    'l2': WeightedL2,
}

class EMA():
    def __init__(self, beta):
        super().__init__()
        self.beta = beta
    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)
    def update_average(self, old, new):
        if old is None: return new
        return old * self.beta + (1 - self.beta) * new


class DIPOCritic(NetworkBase):
    def __init__(self, state_dim, action_dim, hidden_dim=256, use_lstm=False, lstm_hidden=32):
        super(DIPOCritic, self).__init__()
        self.use_lstm = use_lstm
        
        if use_lstm:
            self.feature_extractor = LstmLayer(
                input_width=state_dim,
                state_width=lstm_hidden,
                batch_first=True
            )
            input_dim = lstm_hidden + action_dim
            self.init_layers([self.feature_extractor.lstm_core])
        else:
            self.feature_extractor = NoLstmLayer(
                input_width=state_dim,
                state_width=lstm_hidden 
            )
            input_dim = lstm_hidden + action_dim
            # To be safe and consistent with LSTM path, we use the intermediate projection.
            self.init_layers([self.feature_extractor.fc])
            

        self.q1_model = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                      Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      Mish(),
                                      nn.Linear(hidden_dim, 1))

        self.q2_model = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                      Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      Mish(),
                                      nn.Linear(hidden_dim, 1))

        self.apply(dipo_init_weights)

    def forward(self, state, action, reset_state=False):
        # state: [Batch, Seq, StateDim] or [Batch, StateDim]
        # action: [Batch, Seq, ActionDim] or [Batch, ActionDim]
        
        features, _ = self.feature_extractor(state, reset_state=reset_state)
        # features: [Batch, Seq, Hidden]
        
        # If action has no seq dim but feature does (broadcasting?), usually they match.
        if features.dim() == 3 and action.dim() == 2:
            action = action.unsqueeze(1).expand(-1, features.size(1), -1)
            
        x = torch.cat([features, action], dim=-1)
        return self.q1_model(x), self.q2_model(x)

    def reset_lstm_state(self, batch_size=1):
        if self.use_lstm:
            self.feature_extractor.reset_state(batch_size=batch_size)


class DIPOBackbone(NetworkBase):
    def __init__(self, state_dim, action_dim, hidden_size=256, time_dim=32):
        super(DIPOBackbone, self).__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, hidden_size),
            Mish(),
            nn.Linear(hidden_size, time_dim),
        )

        input_dim = state_dim + action_dim + time_dim
        self.layer = nn.Sequential(nn.Linear(input_dim, hidden_size),
                                       Mish(),
                                       nn.Linear(hidden_size, hidden_size),
                                       Mish(),
                                       nn.Linear(hidden_size, action_dim))
        self.apply(dipo_init_weights)

    def forward(self, x, time, state):
        # x: Noisy Action [Batch, Seq, ActDim]
        # time: [Batch]
        # state: Features [Batch, Seq, StateDim]
        
        t = self.time_mlp(time) # [Batch, TimeDim]
        
        if x.dim() == 3: # Sequence mode
            if t.dim() == 2:
                t = t.unsqueeze(1).expand(-1, x.size(1), -1)
        
        out = torch.cat([x, t, state], dim=-1)
        out = self.layer(out)

        return out


class DIPOMLP(NetworkBase):
    def __init__(self, state_dim, action_dim, hidden_size=256, use_lstm=False, lstm_hidden=32):
        super(DIPOMLP, self).__init__()
        self.use_lstm = use_lstm
        
        if use_lstm:
            self.feature_extractor = LstmLayer(state_dim, lstm_hidden, batch_first=True)
            input_dim = lstm_hidden
            self.init_layers([self.feature_extractor.lstm_core])
        else:
            self.feature_extractor = NoLstmLayer(state_dim, lstm_hidden)
            input_dim = lstm_hidden
            self.init_layers([self.feature_extractor.fc])

        self.mid_layer = nn.Sequential(nn.Linear(input_dim, hidden_size),
                                       Mish(),
                                       nn.Linear(hidden_size, hidden_size),
                                       Mish())
        
        self.final_layer = nn.Linear(hidden_size, action_dim)

        self.apply(dipo_init_weights)

    def forward(self, state, eval=False, reset_state=False):
        features, _ = self.feature_extractor(state, reset_state=reset_state)
        # Process ONLY last step if NoLSTM? Or standard?
        # Standard MLP predicts from current state.
        # If sequence state, usually we take last step feature or process all?
        # DIPO logic: "MLP(state)".
        # Let's take Last Step Feature for MLP if input is sequence.
        if features.dim() == 3: # [Batch, Seq, Hidden]
            features = features[:, -1, :] 
            
        out = self.mid_layer(features)
        out = self.final_layer(out)

        if not eval:
            out += torch.randn_like(out) * 0.1

        return out
    
    def reset_lstm_state(self, batch_size=1):
        if self.use_lstm:
            self.feature_extractor.reset_state(batch_size=batch_size)

    def loss(self, action, state):
        return F.mse_loss(self.forward(state, eval=True), action, reduction='mean')


class DIPODiffusion(NetworkBase):
    def __init__(self, state_dim, action_dim, noise_ratio,
                 beta_schedule='vp', n_timesteps=1000,
                 loss_type='l2', clip_denoised=True, predict_epsilon=True,
                 use_lstm=False, lstm_hidden=32):
        super(DIPODiffusion, self).__init__()

        self.use_lstm = use_lstm
        if use_lstm:
            self.feature_extractor = LstmLayer(state_dim, lstm_hidden, batch_first=True)
            backbone_state_dim = lstm_hidden
            self.init_layers([self.feature_extractor.lstm_core])
        else:
            self.feature_extractor = NoLstmLayer(state_dim, lstm_hidden)
            backbone_state_dim = lstm_hidden
            self.init_layers([self.feature_extractor.fc])

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model = DIPOBackbone(backbone_state_dim, action_dim)

        self.max_noise_ratio = noise_ratio
        self.noise_ratio = noise_ratio

        if beta_schedule == 'linear':
            betas = linear_beta_schedule(n_timesteps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(n_timesteps)
        elif beta_schedule == 'vp':
            betas = vp_beta_schedule(n_timesteps)

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)

        self.register_buffer('posterior_log_variance_clipped',
                             torch.log(torch.clamp(posterior_variance, min=1e-20)))
        self.register_buffer('posterior_mean_coef1',
                             betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                             (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))

        self.loss_fn = Losses[loss_type]()

    def reset_lstm_state(self, batch_size=1):
        if self.use_lstm:
            self.feature_extractor.reset_state(batch_size=batch_size)

    # ------------------------------------------ sampling ------------------------------------------#

    def predict_start_from_noise(self, x_t, t, noise):
        if self.predict_epsilon:
            return (
                    extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                    extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
            )
        else:
            return noise

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
                extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, s):
        x_recon = self.predict_start_from_noise(x, t=t, noise=self.model(x, t, s))

        if self.clip_denoised:
            x_recon.clamp_(-1., 1.)
        else:
            assert RuntimeError()

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, t, s):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, s=s)
        noise = torch.randn_like(x)
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise * self.noise_ratio


    @torch.no_grad()
    def p_sample_loop(self, state, shape):
        device = self.betas.device
        batch_size = shape[0]
        x = torch.randn(shape, device=device)

        for i in reversed(range(0, self.n_timesteps)):
            timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, timesteps, state)

        return x

    @torch.no_grad()
    def sample(self, state, eval=False, reset_state=False):
        # state: [Batch, Seq, StateDim]
        features, _ = self.feature_extractor(state, reset_state=reset_state)
        
        self.noise_ratio = 0 if eval else self.max_noise_ratio
        
        batch_size = features.shape[0]
        # Handle sequence actions: if features has [Batch, Seq, Hidden], actions should match
        if features.dim() == 3:
            seq_len = features.shape[1]
            shape = (batch_size, seq_len, self.action_dim)
        else:
            shape = (batch_size, self.action_dim)
            
        action = self.p_sample_loop(features, shape)
        return action.clamp_(-1., 1.)

    # ------------------------------------------ training ------------------------------------------#

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sample = (
                extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

        return sample

    def p_losses(self, x_start, state, t, weights=1.0):
        # state here is processed features.
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        x_recon = self.model(x_noisy, t, state)
        assert noise.shape == x_recon.shape

        if self.predict_epsilon:
            loss = self.loss_fn(x_recon, noise, weights)
        else:
            loss = self.loss_fn(x_recon, x_start, weights)
        return loss


    def loss(self, x, state, weights=1.0, reset_state=False):
        # process state first
        features, _ = self.feature_extractor(state, reset_state=reset_state)
        
        batch_size = len(x)
        t = torch.randint(0, self.n_timesteps, (batch_size,), device=x.device).long()
        return self.p_losses(x, features, t, weights)

    def forward(self, state, eval=False):
        return self.sample(state, eval)
DIPOActor = DIPODiffusion

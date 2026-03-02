from feedback_diffusion import *
from helpers import SinusoidalPosEmb
import numpy as np
import torch
import torch.nn as nn
import collections
import random


class ReplayBuffer:
    def __init__(self, capacity):
        """
        中文说明：经验回放池。

        参数说明：
        - capacity: int，回放池最大容量。
        """
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, latent_action_probs, reward, next_state, next_latent_action_probs):
        """
        中文说明：向回放池添加一条转移样本。

        参数说明：
        - state: ndarray，当前状态 s。
        - action: int，当前动作 a。
        - latent_action_probs: ndarray，当前潜在动作概率/向量。
        - reward: float，即时奖励 r。
        - next_state: ndarray，下一状态 s'。
        - next_latent_action_probs: ndarray，下一步潜在动作概率/向量。
        """
        self.buffer.append((state, action, latent_action_probs, reward, next_state, next_latent_action_probs))

    def sample(self, batch_size):
        """
        中文说明：随机采样一个 batch。

        参数说明：
        - batch_size: int，采样批大小。
        """
        transitions = random.sample(self.buffer, batch_size)
        state, action, latent_action_probs, reward, next_state, next_latent_action_probs = zip(*transitions)
        return np.array(state), action, np.array(latent_action_probs), reward, np.array(next_state), np.array(
            next_latent_action_probs)
        # return np.array(state), action, latent_action_probs, reward, np.array(next_state), next_latent_action_probs

    def size(self):
        return len(self.buffer)

    def clear(self):
        self.buffer.clear()


class MLP_PolicyNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, t_dim=16):
        """
        中文说明：用于扩散 Actor 的 MLP 策略网络。

        参数说明：
        - state_dim: int，状态维度。
        - hidden_dim: int，隐藏层维度。
        - action_dim: int，动作维度。
        - t_dim: int，时间步嵌入维度。
        """
        super(MLP_PolicyNet, self).__init__()
        # 中文：扩散时间步的正弦位置编码
        self.time_FCN = SinusoidalPosEmb(t_dim)
        #
        # self.time_FCN1 = SinusoidalPosEmb(t_dim)
        # self.time_FCN2 = nn.Linear(t_dim, t_dim * 2)
        # self.time_FCN3 = nn.Linear(t_dim * 2, t_dim)
        # self.time_FCN = nn.Sequential(
        #     SinusoidalPosEmb(t_dim),
        #     nn.Linear(t_dim, t_dim * 2),
        #     nn.ReLU,
        #     nn.Linear(t_dim * 2, t_dim)
        # )

        self.fc1 = nn.Linear(state_dim + action_dim + t_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x, time_step, state):
        """
        中文说明：前向传播，输出动作概率。

        参数说明：
        - x: Tensor，当前动作表示（扩散变量）。
        - time_step: Tensor，扩散时间步。
        - state: Tensor，环境状态。
        """
        t = self.time_FCN(time_step)
        # t = self.time_FCN1(time_step)
        # t = F.relu(self.time_FCN2(t))
        # t = self.time_FCN3(t)

        state = state.reshape(state.size(0), -1)  # 中文：展平状态输入
        x = torch.cat([x, t, state], dim=1)  # 中文：拼接 [动作表示, 时间嵌入, 状态]
        # x = self.mid_layer(x)
        # return self.final_layer(x)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.softmax(self.fc3(x), dim=1)


class QValueNet(torch.nn.Module):
    """ Two hidden layers """
    def __init__(self, state_dim, hidden_dim, action_dim):
        """
        中文说明：Q 值网络（Critic）。

        参数说明：
        - state_dim: int，状态维度。
        - hidden_dim: int，隐藏层维度。
        - action_dim: int，动作维度（输出每个离散动作的 Q 值）。
        """
        super(QValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class FDSAC:
    ''' 处理离散动作的SAC算法 '''

    def __init__(self, state_dim, hidden_dim, action_dim, actor_lr, critic_lr, alpha,
                 alpha_lr, target_entropy, tau, gamma, denoising_steps_, device):
        """
        中文说明：FDSAC 智能体初始化。

        参数说明：
        - state_dim: int，状态维度。
        - hidden_dim: int，隐藏层维度。
        - action_dim: int，动作维度。
        - actor_lr: float，Actor 学习率。
        - critic_lr: float，Critic 学习率。
        - alpha: float，初始熵温度系数。
        - alpha_lr: float，温度参数学习率。
        - target_entropy: float，目标熵。
        - tau: float，软更新系数。
        - gamma: float，奖励折扣因子。
        - denoising_steps_: int，扩散去噪步数。
        - device: torch.device，计算设备。
        """
        # 中文：定义策略 Actor（扩散模型）
        self.actor = Diffusion(state_dim=state_dim,
                               action_dim=action_dim,
                               model=MLP_PolicyNet(state_dim, hidden_dim, action_dim),
                               beta_schedule='vp',
                               denoising_steps=denoising_steps_).to(device)
        self.critic_1 = QValueNet(state_dim, hidden_dim, action_dim).to(device)  # 中文：Critic 1（Q0）
        self.critic_2 = QValueNet(state_dim, hidden_dim, action_dim).to(device)  # 中文：Critic 2（Q1）

        self.target_1 = QValueNet(state_dim, hidden_dim, action_dim).to(device)  # 中文：目标网络 1
        self.target_2 = QValueNet(state_dim, hidden_dim, action_dim).to(device)  # 中文：目标网络 2

        # 中文：目标网络初始参数与对应 Critic 同步
        self.target_1.load_state_dict(self.critic_1.state_dict())
        self.target_2.load_state_dict(self.critic_2.state_dict())

        # 中文：优化器
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(), lr=critic_lr)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=critic_lr)

        # 中文：使用 log(alpha) 提升训练稳定性
        self.log_alpha = torch.tensor(np.log(alpha), dtype=torch.float)
        self.log_alpha.requires_grad = True  # 中文：允许对 alpha 求梯度
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        self.target_entropy = target_entropy  # 中文：目标熵
        self.gamma = gamma
        self.tau = tau
        self.device = device
        self.history_loss = []

    def take_action(self, state, latent_actions):
        """
        中文说明：根据当前状态与潜在动作向量选择离散动作。

        参数说明：
        - state: ndarray，当前状态。
        - latent_actions: ndarray，潜在动作概率/向量。

        返回值：
        - action: int，选择的动作索引。
        - probs: ndarray，Actor 输出动作概率分布。
        """
        state = torch.tensor(np.array([state]), dtype=torch.float).to(self.device)
        latent_actions = torch.tensor(np.array([latent_actions]), dtype=torch.float).to(self.device)
        probs = self.actor(state, latent_actions)
        action_list = probs.tolist()
        action = np.argmax(action_list[0])  # 中文：按最大概率贪心选动作
        return action, probs.detach().cpu().numpy()  # Get the action index and latent_ation_probs
        # action_dist = torch.distributions.Categorical(probs)  # Normalization
        # action = action_dist.sample()  # Get the index tensor of the maximal probability
        # return action.item(), probs.detach().cpu().numpy()  # Get the action index and latent_ation_probs

    def calc_target_q(self, rewards, next_states, next_latent_actions):
        """
        中文说明：计算目标 Q 值。

        参数说明：
        - rewards: Tensor，即时奖励 r。
        - next_states: Tensor，下一状态 s'。
        - next_latent_actions: Tensor，下一潜在动作向量。

        返回值：
        - q_target: Tensor，SAC 目标 Q 值。
        """
        next_probs = self.actor(next_states, next_latent_actions)
        next_log_probs = torch.log(next_probs + 1e-8)  # 中文：防止 log(0)

        # 中文：策略熵 H(pi(.|s'))
        entropy = -torch.sum(next_probs * next_log_probs, dim=1, keepdim=True)

        target1_q1_value = self.target_1(next_states)
        target2_q2_value = self.target_2(next_states)

        # 中文：离散动作下对 min(Q1,Q2) 按策略概率求期望
        min_q_value = torch.sum(next_probs * torch.min(target1_q1_value, target2_q2_value), dim=1, keepdim=True)
        # 中文：软值函数 V(s') = E[minQ] + alpha * entropy
        next_value = min_q_value + self.log_alpha.exp() * entropy
        # q_target = rewards + self.gamma * next_value * (1 - dones)
        # 中文：此处未使用 done，按持续任务场景计算目标
        q_target = rewards + self.gamma * next_value
        return q_target

    def soft_update(self, net, target_net):
        """
        中文说明：软更新目标网络参数。

        参数说明：
        - net: nn.Module，源网络。
        - target_net: nn.Module，目标网络。
        """
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) + param.data * self.tau)

    def update(self, transition_dict):
        """
        中文说明：使用一批经验样本更新 Actor/Critic/温度参数。

        参数说明：
        - transition_dict: dict，训练 batch，字段包含：
          states, actions, latent_action_probs, rewards, next_states, next_latent_action_probs。
        """
        states = torch.tensor(transition_dict['states'], dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(self.device)  # 中文：离散动作索引
        latent_actions = torch.tensor(transition_dict['latent_action_probs'], dtype=torch.float).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'], dtype=torch.float).to(self.device)
        next_latent_actions = torch.tensor(transition_dict['next_latent_action_probs'], dtype=torch.float).to(
            self.device)
        # dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)

        # 中文：更新两个 Critic 网络
        target_q_values = self.calc_target_q(rewards, next_states, next_latent_actions)  # 中文：计算目标 Q
        critic_1_q_values = self.critic_1(states).gather(1, actions)
        critic_1_loss = torch.mean(F.mse_loss(critic_1_q_values, target_q_values.detach()))
        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward()
        self.critic_1_optimizer.step()

        critic_2_q_values = self.critic_2(states).gather(1, actions)
        critic_2_loss = torch.mean(F.mse_loss(critic_2_q_values, target_q_values.detach()))
        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward()
        self.critic_2_optimizer.step()

        # 中文：更新 Actor 网络
        probs = self.actor(states, latent_actions)
        log_probs = torch.log(probs + 1e-8)  # 中文：防止 log(0)
        entropy = -torch.sum(probs * log_probs, dim=1, keepdim=True)  # 中文：策略熵（正值）
        q1_value = self.critic_1(states)
        q2_value = self.critic_2(states)
        min_qvalue = torch.sum(probs * torch.min(q1_value, q2_value), dim=1, keepdim=True)  # 中文：Q 期望
        actor_loss = torch.mean(-self.log_alpha.exp() * entropy - min_qvalue)
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 中文：更新温度参数 alpha（通过 log_alpha）
        alpha_loss = torch.mean((entropy - self.target_entropy).detach() * self.log_alpha.exp())
        self.log_alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.log_alpha_optimizer.step()

        # print(alpha_loss.item())
        # print(entropy[-1])
        # print(self.log_alpha.exp())

        # 中文：软更新目标 Critic
        self.soft_update(self.critic_1, self.target_1)
        self.soft_update(self.critic_2, self.target_2)

        self.history_loss.append(critic_2_loss.item())  # 中文：记录历史 loss

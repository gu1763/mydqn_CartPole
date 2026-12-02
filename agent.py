"""
agent.py —— DQN 智能体

这个文件把 DQN 算法的各个部件组装在一起：

    QNetwork        ← 近似 Q(s, a) 的函数（model.py）
    ReplayBuffer    ← 经验回放池（replay_buffer.py）
    DQNAgent        ← 本文件：动作选择 + 学习更新

DQN 的核心思想：
    用神经网络参数 θ 表示 Q(s, a; θ)，
    用「TD 目标」y = r + γ · max_a' Q(s', a'; θ⁻) 作为回归目标，
    最小化 (Q(s, a; θ) - y)² 来更新 θ。

    其中 θ⁻ 是「目标网络」的参数，它故意更新得很慢，
    否则目标和预测在同一个网络里相互追逐，训练会发散。
    这个技巧叫 fixed Q-targets。
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from replay_buffer import ReplayBuffer
from model import QNetwork 


class DQNAgent:
    """
    DQN 智能体的完整实现。

    对外只需要三个方法：
        select_action(state)               → 选动作（训练时带 ε 探索）
        push(s, a, r, s', done)            → 把经验存进回放池
        train()                            → 采样并做一次梯度更新，返回 loss
    """

    def __init__(self, state_dim, action_dim, lr=0.001, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.9995,
                 buffer_size=10000, batch_size=64, target_update=100):
        """
        参数说明：
            state_dim       状态维度（CartPole 是 4）
            action_dim      动作个数（CartPole 是 2）
            lr              学习率，Adam 优化器的步长
            gamma           折扣因子 γ ∈ [0,1)，越接近 1 越看重长期回报
                            CartPole 需要长期规划，0.99 是常用值
            epsilon_start   ε-贪心的初始探索率，1.0 表示一开始完全随机
            epsilon_end     ε 的下限，保证永远保留一点探索
            epsilon_decay   ε 每训练一步的衰减系数。
                            0.9995 是 27 组网格 + 5 种子复验选出来的：
                            从 1.0 降到 0.01 需要约 9,200 步（0.995 只要 918 步），
                            CartPole 早期一回合才 20 步，衰减太快会在
                            还没见过足够状态时就停止探索，导致训练反复崩塌。
            buffer_size     经验回放池容量
            batch_size      每次更新采样的样本数
            target_update   每隔多少步把策略网络的参数同步给目标网络
        """
        self.action_dim = action_dim
        self.gamma = gamma
        # ε：以这个概率随机选动作（探索），否则选 Q 值最大的动作（利用）
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        # 记录训练了多少步，用来判断何时同步目标网络
        self.step_count = 0

         # 网络
        # 策略网络：每步都在更新，用来选动作、算当前 Q 值
        self.policy_net = QNetwork(state_dim, action_dim)
        # 目标网络：参数更新很慢，只用来算 TD 目标，提供稳定的回归目标
        self.target_net = QNetwork(state_dim, action_dim)
        # 两个网络结构相同，但一开始权重是各自随机初始化的。
        # 这里把策略网络的权重复制给目标网络，让它们从同一点出发。
        self.target_net.load_state_dict(self.policy_net.state_dict())   # 将目标网络的参数初始化为策略网络的参数
        # eval() 把目标网络切到推理模式。
        # 对纯全连接网络影响不大（没有 Dropout / BatchNorm），
        # 但这是好习惯：明确它不参与训练、不需要梯度。
        self.target_net.eval() #不做训练
        
        # 优化器
        # Adam 是自适应学习率优化器，对 DQN 这种噪声大的目标通常比 SGD 稳。
        # 注意传的是 policy_net.parameters()，目标网络不参与梯度更新。
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

        # 损失函数：均方误差 MSE，对应 DQN 论文里的 (y - Q)²。
        # 也可以用 nn.SmoothL1Loss()（Huber），对异常值更鲁棒。
        self.loss_fn = nn.MSELoss()
        
        # 经验回放
        self.buffer = ReplayBuffer(buffer_size)

    def select_action(self, state):
        """
        ε-贪心策略选动作。

        以 ε 的概率随机探索（保证能发现没走过的状态），
        以 1-ε 的概率利用当前 Q 网络选最优动作。
        ε 会随训练逐渐衰减，所以早期多探索、后期多利用。
        """
        if random.random() < self.epsilon:
            # Explore: 随机动作。
            # randint 是闭区间 [0, action_dim-1]，正好覆盖所有动作下标。
            return random.randint(0, self.action_dim - 1)  # Explore: random action
        else:
            # Exploit: 选 Q 值最大的动作。
            # 这里不需要计算梯度（只是推理），用 no_grad 关掉可省内存和时间。
            with torch.no_grad():
                # 环境给的 state 是 numpy 数组，形状 (4,)。
                # 网络要求输入带 batch 维度，所以 unsqueeze(0) 变成 (1, 4)，
                # 表示「1 条样本、每条 4 个特征」。
                state = torch.FloatTensor(state).unsqueeze(0)  
                #把环境给出的 state 转成网络能吃的张量，并加一个 batch 维度。
                # 前向传播，输出形状 (1, action_dim)，
                # 每个元素是对应动作的 Q 值估计
                q_values = self.policy_net(state)   #前向传播，得到每个action的Q值
            # argmax 取 Q 值最大的下标；.item() 把单元素张量转成 Python int
            return q_values.argmax().item()  # Exploit: best action

    def push(self, state, action, reward, next_state, done):
        """把一条经验存进回放池（只是转发一层，方便外部调用）"""
        self.buffer.push(state, action, reward, next_state, done)

    def train(self, batch_size=None):
        """
        执行一次 DQN 梯度更新，返回本次 loss（float）。

        batch_size 不传时用构造时设定的值，
        这样外部既可以 agent.train() 也可以 agent.train(128)。
        """
        if batch_size is None:
            batch_size = self.batch_size
        # 样本还不够一个 batch 就直接返回 None，等攒够了再更新
        if len(self.buffer) < batch_size:
            return None # Not enough samples to update

        # 从回放池随机抽一个 batch
        states, actions, rewards, next_states, dones = self.buffer.sample(batch_size)

        # 当前Q值
        # 网络对 batch 里每个状态输出所有动作的 Q 值，形状 (batch, action_dim)
        q_values = self.policy_net(states)

        # 只取「实际执行过的那个动作」的 Q 值：
        #   actions.unsqueeze(1) 把 (batch,) 变成 (batch, 1)
        #   gather(1, ...) 沿第 1 维（动作维）按索引取值
        #   squeeze(1) 把 (batch, 1) 再压回 (batch,)
        # 这样 q_values 就是每个样本「所选动作」的预测价值
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)  
        # actions.unsqueeze(1)把实际值行过的动作下标变成n*1的张量，
        # gather函数根据动作下标取出对应的Q值，squeeze(1)把多余的维度去掉。

        # 目标Q值
        # 用目标网络算，而不是策略网络 —— 这是 DQN 稳定训练的关键（fixed Q-targets）。
        # 而且目标值本身不参与求导，所以整段包在 no_grad 里。
        with torch.no_grad():
            # 用policy_net选动作
            next_actions = self.policy_net(next_states).argmax(1)
            # 用target_net算Q值
            next_q_values = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)

        # Loss
        # 均方误差：让预测的 Q(s,a) 逼近 TD 目标 y
        loss = self.loss_fn(q_values, target_q_values)

        # 更新
        # zero_grad 清掉上一步累积的梯度（PyTorch 默认是累加的）
        self.optimizer.zero_grad()
        # 反向传播，算出每个参数对 loss 的梯度
        loss.backward()
        # 梯度裁剪，防止梯度爆炸
        # 把整个参数向量的梯度范数限制在 max_norm 以内，
        # DQN 的 TD 目标噪声大，偶尔会出现很大的梯度把网络带偏
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10)
        # 按梯度更新一次参数
        self.optimizer.step()
        
        # 更新epsilon
        # 每训练一步衰减一点，但不低于 epsilon_end。
        # 注意：这里在「训练」时衰减，而不是每走一步环境就衰减，
        # 所以样本没攒够 batch 的那些步不会影响 ε。
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        # 更新target network
        # 每隔 target_update 步，把策略网络的权重复制给目标网络（硬更新）。
        # 两次同步之间目标网络保持不变，TD 目标因此相对稳定。
        self.step_count += 1
        if self.step_count % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        # .item() 把单元素张量转成 Python float，方便记录和画图
        return loss.item()
    
    def save(self, path="results/dqn_cartpole.pth"):
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'step_count': self.step_count,
        }, path)

    def load(self, path="results/dqn_cartpole.pth"):
        checkpoint = torch.load(path)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.step_count = checkpoint['step_count']
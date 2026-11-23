"""
replay_buffer.py —— 经验回放池（Experience Replay Buffer）

为什么需要经验回放？两个原因：

1. 打破样本之间的时序相关性
   智能体连续采到的 (s, a, r, s') 前后高度相关，
   如果直接拿它们做梯度下降，网络会出现「遗忘」现象——
   刚学的新经验会把之前学的覆盖掉。随机抽样让一个 batch 内的样本
   近似独立同分布，满足梯度下降对数据的前提假设。

2. 提高样本利用率
   在环境里跑一步代价不低，一条经验如果只用一次就丢掉太浪费。
   回放池让每条经验可以被反复采样、训练很多次。

DQN 论文里这个技巧叫 experience replay，是它相比普通 Q-learning
能稳定训练的关键之一。
"""

import random
from collections import deque
import torch
import numpy as np


class ReplayBuffer:
    """
    定长的先进先出（FIFO）队列，存放 (state, action, reward, next_state, done) 五元组。
    容量满了以后，新样本会挤掉最老的样本。
    """

    def __init__(self, capacity=10000):
        # deque 是双端队列，maxlen 参数指定最大长度。
        # 当元素数量达到 capacity 后，append 会自动从另一端弹出最老的元素，
        # 所以不需要我们自己写「满了就删」的逻辑。
        # 为什么用 deque 而不是 list：deque 的 popleft 是 O(1)，
        # list 每次 pop(0) 都要整体搬移，是 O(n)。
        self.buffer = deque(maxlen=capacity)    #建queue，容量为capacity

    def push(self, state, action, reward, next_state, done):
        """
        存入一条转移（transition）。

        参数:
            state:      numpy 数组，形状 (state_dim,)，当前状态
            action:     int，执行的动作下标
            reward:     float，这次动作拿到的即时奖励
            next_state: numpy 数组，执行动作后到达的状态
            done:       bool，该回合是否结束（terminated 或 truncated）
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        随机抽取 batch_size 条经验，并转换成 PyTorch 张量。

        返回五个张量：
            states      (batch_size, state_dim)  float32
            actions     (batch_size,)            int64   ← 当索引用，必须是整数类型
            rewards     (batch_size,)            float32
            next_states (batch_size, state_dim)  float32
            dones       (batch_size,)            float32（0.0 / 1.0）
        """
        # random.sample 是「无放回」抽样，保证同一个 batch 里不会出现重复样本，
        # 比有放回抽样（random.choices）更不容易让网络对某条经验过拟合。
        batch = random.sample(self.buffer, batch_size)

        # zip(*batch) 做的是「转置」：
        # 把 [(s1,a1,r1,ns1,d1), (s2,a2,...), ...] 变成
        # ( (s1,s2,...), (a1,a2,...), (r1,r2,...), ... )
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            # np.array(list_of_ndarray) 把一堆 (4,) 的向量堆成 (batch, 4) 的二维数组，
            # 再转成 float32 张量（网络权重的默认类型就是 float32，类型不一致会报错）
            torch.FloatTensor(np.array(states)),

            # 动作是整数下标，必须用 LongTensor（即 int64）。
            # 后面在 agent.py 里要用它做 gather 的索引，
            # PyTorch 规定索引张量只能是 int64，传 float 会直接报错。
            torch.LongTensor(actions),

            torch.FloatTensor(rewards),

            torch.FloatTensor(np.array(next_states)),

            # done 原本是 bool，转成 float 后就是 0.0 / 1.0。
            # 这样在算 TD 目标时可以直接写 (1 - dones) 来「屏蔽掉终止状态之后的未来价值」。
            torch.FloatTensor(dones)
        )

    def __len__(self):
        """
        让 len(buffer) 能用。
        agent.py 里用 if len(self.buffer) < batch_size 判断样本是否攒够了，
        不够就跳过这一步的更新。
        """
        return len(self.buffer)

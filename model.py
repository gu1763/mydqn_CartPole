"""
model.py —— Q 网络定义

DQN（Deep Q-Network）用神经网络来近似动作价值函数 Q(s, a)：
    输入一个状态 s，输出「每个可选动作」的 Q 值。
Q 值的含义是：从当前状态出发、选这个动作、之后一直按最优策略走，
能拿到的折扣累计回报的期望。

CartPole 里 state_dim = 4（小车位置/速度、杆角度/角速度），
action_dim = 2（向左推 / 向右推）。
"""

import torch
import torch.nn as nn
class DuelingQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU()
        )
        self.value = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.advantage = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, x):
        feat = self.feature(x)
        value = self.value(feat)
        advantage = self.advantage(feat)
        # Q = V + A - mean(A)
        q = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q
    
class QNetwork(nn.Module):
    """
    全连接 Q 网络：state_dim → hidden_dim → hidden_dim → action_dim

    为什么继承 nn.Module：
        它是 PyTorch 所有网络的基类，继承后才能：
          * 被 .parameters() 收集全部参数（优化器要靠这个拿到权重）
          * 被 .train() / .eval() 统一切换训练/推理模式
          * 用 .state_dict() / .load_state_dict() 保存和加载权重
          * 自动追踪子模块，.to(device) 能一键搬运所有层
    """

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        # 必须先调用父类构造函数。
        # nn.Module.__init__ 会初始化 _parameters、_modules 等内部字典，
        # 没有它，下面 self.net = ... 会直接报错：
        # "cannot assign module before Module.__init__() call"
        super().__init__()

        # nn.Sequential 是「按顺序执行」的容器，内部自动实现了 forward：
        # 上一层输出直接作为下一层输入，依次穿过。
        # 它等价于手写：
        #     x = self.fc1(x); x = self.relu1(x)
        #     x = self.fc2(x); x = self.relu2(x)
        #     x = self.fc3(x)
        # 好处是层会被自动注册成子模块，net.parameters() 能拿到全部权重。
        self.net = nn.Sequential( #三层线性，两层relu，纯线性串联
            # ---- 第 1 层：输入层 ----
            # 把 state_dim 维状态向量映射到 hidden_dim 维特征空间
            # 权重形状 (hidden_dim, state_dim)，偏置形状 (hidden_dim,)
            # 这一层参数量 = state_dim * hidden_dim + hidden_dim = 4*128+128 = 640
            nn.Linear(state_dim, hidden_dim),

            # 激活函数，逐元素计算 max(0, x)
            # 没有非线性激活，多层线性叠加在数学上仍等价于单层线性变换，
            # 网络就没有拟合复杂函数的能力了（这是深度学习的基本前提）
            # ReLU 没有可学习参数，所以 state_dict 里不会出现它
            nn.ReLU(),

            # ---- 第 2 层：隐藏层 ----
            # hidden_dim → hidden_dim，特征维度保持不变，继续提取组合特征
            # 参数量 = 128*128 + 128 = 16512
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            # ---- 第 3 层：输出层 ----
            # 输出 action_dim 个分量，第 i 个分量 = 「选动作 i」的 Q 值估计
            # 参数量 = 128*2 + 2 = 258
            #
            # 注意：这里故意不加激活函数。
            # Q 值可以是任意实数（可正可负、可超过 1），
            # 加 sigmoid/tanh 反而会把值域压死，导致无法表示真实的回报大小。
            nn.Linear(hidden_dim, action_dim)
        )
        # 总参数量 = 640 + 16512 + 258 = 17410，

    def forward(self, x):
        """
        前向传播：状态 → 每个动作的 Q 值。

        参数:
            x: 形状 (batch_size, state_dim) 的状态张量
               单条状态要先用 .unsqueeze(0) 补一个 batch 维度变成 (1, state_dim)
        返回:
            形状 (batch_size, action_dim) 的 Q 值张量
        """
        return self.net(x)

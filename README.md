# DQN 玩 CartPole 与 LunarLander

用 PyTorch 从零实现 DQN（Deep Q-Network），在 Gymnasium 的两个经典控制环境上训练：

- **CartPole-v1** —— 小车平衡杆子，4 维状态、2 个动作
- **LunarLander-v3** —— 月球着陆器，8 维状态、4 个动作，需要 Box2D 物理引擎

不依赖任何强化学习框架（没有 stable-baselines3、没有 RLlib），核心算法全部手写，适合用来理解 DQN 的每个部件。

代码结构对环境是通用的：换环境只需改 `gym.make()` 的名字和几个超参，网络、回放池、智能体都不动。

---

## 目录

- [效果](#效果)
- [环境要求](#环境要求)
- [安装](#安装)
- [运行](#运行)
- [项目结构](#项目结构)
- [算法原理](#算法原理)
- [关键实现细节](#关键实现细节)
- [参数调优](#参数调优)
- [常见问题](#常见问题)
- [后续可以做的事](#后续可以做的事)

---

## 效果

### CartPole-v1

![CartPole demo](results/demo.gif)

训练 500 回合左右，智能体可以稳定把杆子立住直到时间上限（每回合 500 分）。

典型曲线：前 30 回合奖励在 20 分上下（基本随机），
第 100 回合左右升到 300+，第 150 回合后大部分回合接近满分。
`results/reward_curve.png` 里左图是奖励、右图是损失。

DQN 在 CartPole 上有一定的随机性，同样的超参跑两次结果可能差很多，
详见[参数调优](#参数调优)。

### LunarLander-v3

![LunarLander demo](results/demo_lunarlander.gif)

在 1000 回合的训练后，10 次评测平均得分 **225.7**（官方「已解决」线是 200）：

```
[37, 285, 275, 67, 263, 272, 250, 243, 286, 278]  →  平均 225.7
```

曲线图见 `results/lunarlander_curve.png`。

LunarLander 比 CartPole 难得多：奖励范围 -300~+300（坠毁 -100 以下，平稳着陆 +200 以上），
状态 8 维、动作 4 个，训练时间也长一个数量级。

---

## 环境要求

| 依赖 | 版本 | 说明 |
|---|---|---|
| Python | ≥ 3.9 | 本项目在 3.12.10 上测试 |
| torch | ≥ 2.0 | CPU 版即可，网络很小 |
| gymnasium | ≥ 0.28 | Gymnasium 新版 API（`reset` 返回二元组、`step` 返回五元组） |
| numpy | ≥ 1.24 | 数据处理 |
| matplotlib | ≥ 3.7 | 画曲线 |
| imageio | ≥ 2.31 | 录制 demo GIF |
| pygame-ce | ≥ 2.1 | CartPole 的 rgb_array 渲染依赖它 |
| Box2D | ≥ 2.3 | LunarLander 的物理引擎 |

> 注意用的是 **`gymnasium`** 而不是旧的 `gym`，两者 API 不兼容。
> 如果你搜到的教程用 `env.reset()` 只返回一个值，那是旧版 Gym 的写法。

---

## 安装

推荐用虚拟环境，避免污染全局 Python：

```powershell
cd C:\Users\30232\Desktop\mydqn

# 创建并激活虚拟环境
python -m venv .venv
.venv\Scripts\Activate.ps1

# 安装依赖（CPU 版 torch 体积小很多）
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` 里已经包含了两个环境需要的全部依赖：

```
gymnasium[classic-control,box2d]>=0.29
torch>=2.0
numpy>=1.24
matplotlib>=3.7
imageio>=2.31
```

其中 `classic-control` 会装 `pygame-ce`（CartPole 渲染用），
`box2d` 是 LunarLander 的物理引擎，两个都别漏。

验证：

```powershell
.venv\Scripts\python.exe -c "import torch, gymnasium, numpy, matplotlib, imageio, pygame, Box2D; print('ok')"
```

> **重要**：装包用的 `pip` 和运行用的 `python` 必须是同一个环境。
> 如果 `pip install` 之后仍然 `ModuleNotFoundError`，先执行
> `.venv\Scripts\python.exe -c "import sys; print(sys.executable)"`
> 确认它指向 `.venv`，然后统一用 `.venv\Scripts\python.exe -m pip install ...` 安装。

---

## 运行

```powershell
.venv\Scripts\python.exe train.py
```

`train.py` 末尾默认配置的是 **LunarLander**（1000 回合）。想跑 CartPole 就改那一段，
或者直接传参：

```powershell
# CartPole
.venv\Scripts\python.exe -c "from train import train; train(num_episodes=500, solved_threshold=475.0)"

# LunarLander
.venv\Scripts\python.exe -c "from train import train; train(num_episodes=1000, solved_threshold=200.0, agent_kwargs=dict(buffer_size=50000, target_update=200, epsilon_decay=0.998, batch_size=128))"
```

训练过程中每 10 回合打印一次进度（下面是 CartPole 的例子）：

```
Episode 10, Avg Reward: 22.3, Epsilon: 0.607
Episode 20, Avg Reward: 28.1, Epsilon: 0.368
...
Episode 150, Avg Reward: 479.9, Epsilon: 0.010
```

训练结束后：

- `results/<env>.pth` —— 训练好的权重
- `results/<env>_curve.png` —— 奖励曲线 + 损失曲线

### 录制 demo

```python
from agent import DQNAgent
from utils import record_video

agent = DQNAgent(8, 4)                      # LunarLander: 8 维状态, 4 个动作
agent.load("results/dqn_lunarlander.pth")
record_video(agent, env_name="LunarLander-v3",
             save_path="results/demo_lunarlander.gif")
```

`record_video` 会自动把 ε 临时置 0（录 demo 时不该有随机动作），录完再恢复。

---

## 项目结构

```
mydqn/
├── model.py           # Q 网络定义（三层全连接 MLP）
├── replay_buffer.py   # 经验回放池（deque 实现）
├── agent.py           # DQN 智能体：选动作、存经验、梯度更新
├── train.py           # 训练循环 + 结果可视化
├── results/
│   └── reward_curve.png
└── README.md
```

### 各文件职责

**`model.py` — Q 网络**

```
输入 state (4 维)
  → Linear(4, 128) → ReLU
  → Linear(128, 128) → ReLU
  → Linear(128, 2)
输出 2 个动作各自的 Q 值
```

总共 17,410 个参数。用 `nn.Sequential` 串联，因为这里没有分支结构。

**`replay_buffer.py` — 经验回放池**

用 `collections.deque(maxlen=capacity)` 实现定长 FIFO 队列。
满了以后自动挤掉最老的样本。训练时随机抽 batch，打破样本间的时序相关性。

**`agent.py` — DQN 智能体**

核心是 `train()` 方法，一次完整的前向 + 反向传播：

1. 从回放池采 `batch_size` 条经验
2. 算当前 Q 值 `Q(s, a)`（只取实际执行过的动作）
3. 用目标网络算 TD 目标 `y = r + γ·max Q(s', a')·(1-done)`
4. MSE 损失 + 反向传播 + 梯度裁剪
5. 衰减 ε，每 `target_update` 步同步目标网络

**`train.py` — 训练入口**

标准的三段式循环：选动作 → 交互存经验 → 学习一步。

---

## 算法原理

### Q-Learning 与贝尔曼方程

Q 值 `Q(s, a)` 表示：在状态 `s` 执行动作 `a`，之后一直按最优策略走，
能拿到的折扣累计回报的期望。

它满足贝尔曼最优方程：

```
Q*(s, a) = E[ r + γ · max Q*(s', a') ]
```

Q-Learning 就是不断用右边去逼近左边的估计值：

```
Q(s, a) ← Q(s, a) + α · [ (r + γ·max Q(s', a')) - Q(s, a) ]
                                 └────── TD 目标 ──────┘
```

### DQN 的两个改动

传统 Q-Learning 用表格存 Q 值，状态一多就存不下。
DQN 用神经网络 `Q(s, a; θ)` 来近似，并加了两个关键技巧让它能稳定训练：

**① 经验回放（Experience Replay）**

把经验 `(s, a, r, s', done)` 存进池子，训练时随机抽样。
解决的问题是：连续采到的样本高度相关，直接拿去做梯度下降会让网络「遗忘」。
随机抽样让 batch 内样本近似独立同分布。

**② 目标网络（Fixed Q-Targets）**

复制一份参数更新很慢的网络专门算 TD 目标。
如果目标和预测是同一个网络，每次更新都会同时改变目标，
相当于「自己追自己」，训练容易发散。

### 探索与利用的平衡（ε-贪心）

- **利用**：选当前 Q 值最大的动作 —— 但早期 Q 值全是随机初始化的噪声，不可靠
- **探索**：随机选动作 —— 能发现更好的策略，但拿不到高分

做法是 `ε` 概率随机、`1-ε` 概率贪心，并让 `ε` 随训练从 1.0 衰减到 0.01。

---

## 关键实现细节

几个容易忽略但很关键的点：

### 1. `gather` 取对应动作的 Q 值

```python
q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
```

网络输出的是「所有动作」的 Q 值 `(batch, 2)`，但我们只该用**实际执行过的那个动作**的 Q 值去和 TD 目标比较。
`gather` 沿动作维按 `actions` 里的下标取值，把 `(batch, 2)` 变成 `(batch,)`。

如果偷懒直接对整个输出算 loss，会把没执行的动作也一起训练，是错的。

### 2. `(1 - dones)` 截断未来

```python
target_q_values = rewards + self.gamma * next_q_values * (1 - dones)
```

终止状态之后没有未来了，目标应该就是 `r` 本身。
`done` 存成 float 后是 0/1，乘上去正好把未来项清零。

### 3. `LongTensor` 而不是 `FloatTensor`

动作是下标，PyTorch 规定索引张量必须是 int64。
经验回放池里 `actions` 用 `torch.LongTensor`，其他用 `FloatTensor`，类型错了会直接报错。

### 4. `no_grad` 的位置

- `select_action` 里推 Q 值：不需要梯度
- 算 TD 目标时：目标值不该参与求导，否则会把梯度回传进目标网络

### 5. 梯度裁剪

```python
torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10)
```

DQN 的 TD 目标噪声大，偶尔会出现很大的梯度把网络带偏。裁剪能显著提高稳定性。

---

## 参数调优

`DQNAgent.__init__` 里所有超参都可以改：

| 参数 | 默认值 | 作用 | 调大/调小的影响 |
|---|---|---|---|
| `lr` | 0.001 | 学习率 | 太大训练发散，太小收敛慢 |
| `gamma` | 0.99 | 折扣因子 | 越接近 1 越看重长期回报 |
| `epsilon_decay` | 0.9995 | ε 每步衰减系数 | 越小探索结束得越快 |
| `buffer_size` | 10000 | 回放池容量 | 太小样本相关性高，太大占内存 |
| `batch_size` | 64 | 每次采样数 | 太大慢，太小梯度噪声大 |
| `target_update` | 100 | 目标网络同步间隔 | 太频繁失去稳定作用，太慢学习滞后 |

### 调参实验结论

下面的数字来自实际跑出来的实验（`experiments/` 目录），不是经验值。

**实验设置**

- 网格搜索：`lr ∈ {0.001, 0.01, 0.1}` × `batch_size ∈ {32, 64, 128}` × `target_update ∈ {50, 100, 200}`，共 27 组，每组 200 回合，单种子初筛
- 复验：初筛前几名用 500 回合 × 5 个随机种子重跑
- 并行：12 个进程，每个 `torch.set_num_threads(1)`，27 组约 3 分钟跑完

**最终选定的超参**

```python
DQNAgent(
    state_dim, action_dim,
    lr=0.001,
    gamma=0.99,
    epsilon_decay=0.9995,   # 关键改动
    batch_size=64,
    target_update=100,
    buffer_size=10000,
)
```

**5 种子复验（500 回合）**

| lr | bs | tu | ε_decay | 平均末100 | 最差末100 | 平均 std |
|---|---|---|---|---|---|---|
| 0.001 | 64 | 100 | 0.9995 | **325.9** | 201.6 | 174.6 |
| 0.001 | 128 | 100 | 0.9995 | 319.7 | 207.7 | 165.2 |
| 0.001 | 64 | 50 | 0.9995 | 300.2 | 239.3 | 168.3 |

`bs=64` 和 `bs=128` 差 6 分，小于种子间波动（约 ±80），统计上并列；选 64 是因为快约 30%。

**三条经得起检验的结论**

1. **`lr` 必须用 0.001**。0.01 平均只有 130-270，0.1 全线崩溃（最好的 109，最差的 11.2，等于随机乱推）。
2. **`batch_size=32` 明显差**，500 回合复验里只有 245.7，最差种子掉到 53.2。
3. **`target_update` 影响很小**，50 / 100 / 200 的差异在噪声内。

**epsilon_decay 的对比（固定 bs=128、tu=100，3 种子 × 500 回合）**

| epsilon_decay | 衰减到 0.01 需要 | 平均末100 | std |
|---|---|---|---|
| 0.995 | ~918 步 | 305.8 | 178.0 |
| 0.999 | ~4,600 步 | 321.7 | 144.7 |
| 0.9995 | ~9,200 步 | **337.2** | 151.8 |

方向明确，但提升幅度（+30 分）小于种子间波动，所以它是「改善」不是「根治」。

**复现实验**

```powershell
# 27 组网格搜索（约 3 分钟）
.venv\Scripts\python.exe experiments\run_grid.py

# 候选配置多回合多种子复验
$env:CANDIDATES_JSON='[{"lr":0.001,"batch_size":64,"target_update":100,"epsilon_decay":0.9995}]'
$env:SEEDS_JSON='[0,1,2,3,4]'
.venv\Scripts\python.exe experiments\run_verify.py
```

> **注意**：`train()` 的 `seed` 参数会同时固定 `random`、`numpy`、`torch`
> 和 **环境** 的随机性（第一回合 `env.reset(seed=seed)`）。
> 少了最后一项，同配置同种子跑两次结果会差很多，实验数据就不可信了。

### 还没解决的问题：训练震荡

即便用最优组合，500 回合内依然不稳定：

```
seed 0: 401.4    seed 1: 242.7    seed 2: 420.4
seed 3: 207.7    seed 4: 326.4
```

最好 420、最差 208，相差一倍。**这不是调参能解决的**，是 DQN 固有的 Q 值高估问题。要进一步改善需要改算法：

- 损失函数换成 `nn.SmoothL1Loss()`（Huber，对离群点更鲁棒，DQN 原论文用的就是它）
- 目标网络改成软更新：`θ⁻ ← τ·θ + (1-τ)·θ⁻`，τ 取 0.005
- 实现 **Double DQN**：用 `policy_net` 选动作、`target_net` 算价值，缓解高估

### 关于损失曲线

`losses` 会累积到十几万个点，横轴都到 180,000 了，画出来又慢又糊。
建议改成每 N 步记录一次均值：

```python
if len(losses) % 100 == 0:
    losses.append(loss)
```

---

## 常见问题

**Q: `python train.py` 没有任何输出？**

检查文件是不是空的：`Get-Item train.py | Select-Object Length`。
如果是 0，说明编辑器里写了但没按 `Ctrl+S` 保存到磁盘。

**Q: `ModuleNotFoundError: No module named 'torch'`？**

venv 里没装。注意全局 Python 和 venv 是隔离的，在全局装过的包 venv 看不到。
统一用 `.venv\Scripts\python.exe -m pip install ...` 安装。

**Q: `NameError: name 'torch' is not defined`？**

`from model import QNetwork` 只导入 `QNetwork` 这一个名字，
`model.py` 里的 `import torch` 属于那个模块自己的命名空间，不会传给你。
需要自己再写一行 `import torch`。

**Q: `TypeError: DQNAgent.train() missing 1 required positional argument`？**

`train()` 的 `batch_size` 已经设了默认值 `None`，正常不会再报。
如果报了，检查 `agent.py` 里是不是还写着 `def train(self, batch_size):`。

**Q: `FileNotFoundError: results/reward_curve.png`？**

`train.py` 里已有 `os.makedirs("results", exist_ok=True)`。
如果被删了，手动建目录或把这一行加回去。

**Q: 训练很慢？**

CPU 上 500 回合通常几十秒到几分钟。想加速可以：
- 减少 `num_episodes`
- 改成每 2~4 步训练一次（`if step % 4 == 0: agent.train()`）

**Q: Windows 控制台中文乱码？**

```powershell
$env:PYTHONIOENCODING="utf-8"
```

---

## 后续可以做的事

按难度递增：

1. **保存/加载模型**：`torch.save(agent.policy_net.state_dict(), "dqn.pth")`
2. **加一个 `test.py`**：加载权重，跑 10 回合不开探索（`epsilon=0`），看平均分
3. **改成 Double DQN**：用策略网络选动作、目标网络算价值，缓解 Q 值高估
4. **改成 Dueling DQN**：把 Q 拆成 `V(s)` 和优势 `A(s,a)` 两支，需要手写 `forward`
5. **加优先经验回放（PER）**：按 TD 误差给样本加权采样
6. **换个环境**：`LunarLander-v2`（连续状态、4 个动作）、`MountainCar-v0`（稀疏奖励）

---

## 参考

- [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602) —— DQN 原始论文
- [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236) —— Nature 版，提出目标网络
- [Gymnasium 官方文档](https://gymnasium.farama.org/)
- [PyTorch 官方教程](https://pytorch.org/tutorials/)

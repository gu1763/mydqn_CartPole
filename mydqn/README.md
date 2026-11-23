# DQN 玩 CartPole

用 PyTorch 从零实现 DQN（Deep Q-Network），在 Gymnasium 的 `CartPole-v1` 上训练小车平衡杆子。

不依赖任何强化学习框架（没有 stable-baselines3、没有 RLlib），核心算法全部手写，适合用来理解 DQN 的每个部件。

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

训练 500 回合左右，智能体可以稳定把杆子立住直到时间上限（每回合 500 分）。

典型曲线：前 30 回合奖励在 20 分上下（基本随机），
第 100 回合左右升到 300+，第 150 回合后大部分回合接近满分。
`results/reward_curve.png` 里左图是奖励、右图是损失。

DQN 在 CartPole 上有一定的随机性，同样的超参跑两次结果可能差很多，
详见[参数调优](#参数调优)。

---

## 环境要求

| 依赖 | 版本 | 说明 |
|---|---|---|
| Python | ≥ 3.9 | 本项目在 3.12.10 上测试 |
| torch | ≥ 2.0 | CPU 版即可，CartPole 的网络很小 |
| gymnasium | ≥ 0.28 | Gymnasium 新版 API（`reset` 返回二元组、`step` 返回五元组） |
| numpy | ≥ 1.24 | 数据处理 |
| matplotlib | ≥ 3.7 | 画曲线 |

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
.venv\Scripts\python.exe -m pip install gymnasium numpy matplotlib
```

验证：

```powershell
.venv\Scripts\python.exe -c "import torch, gymnasium, numpy, matplotlib; print('ok')"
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

训练过程中每 10 回合打印一次进度：

```
Episode 10, Avg Reward: 22.3, Epsilon: 0.607
Episode 20, Avg Reward: 28.1, Epsilon: 0.368
...
Episode 150, Avg Reward: 479.9, Epsilon: 0.010
```

训练结束后：

- `results/reward_curve.png` —— 奖励曲线 + 损失曲线
- 自动弹出 matplotlib 窗口显示图片

想跑 500 回合以上、或者中途看效果，修改 `train.py` 里的 `num_episodes`。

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
| `epsilon_decay` | 0.995 | ε 每步衰减系数 | 越小探索结束得越快 |
| `buffer_size` | 10000 | 回放池容量 | 太小样本相关性高，太大占内存 |
| `batch_size` | 64 | 每次采样数 | 太大慢，太小梯度噪声大 |
| `target_update` | 100 | 目标网络同步间隔 | 太频繁失去稳定作用，太慢学习滞后 |

### 关于训练不稳定

**`epsilon_decay=0.995` 衰减偏快**：约 900 步就衰减到 0.01，
而 CartPole 早期一回合才 20 步左右，等于第 40 回合就几乎不探索了。
agent 还没见过足够多的状态就开始贪心，容易卡在局部最优，
表现为「学到 400 分左右，然后突然崩回 100 分」。

如果遇到这种震荡，可以试：

```python
agent = DQNAgent(
    state_dim, action_dim,
    epsilon_decay=0.9995,   # 探索期拉长到约 9000 步
    buffer_size=50000,      # 样本更多样
    target_update=500,      # 目标网络更稳定
)
```

进一步还可以：

- 损失函数换成 `nn.SmoothL1Loss()`（Huber，对离群点更鲁棒，DQN 原论文用的就是它）
- 目标网络改成软更新：`θ⁻ ← τ·θ + (1-τ)·θ⁻`，τ 取 0.005
- 固定随机种子让结果可复现：`torch.manual_seed(42)`、`np.random.seed(42)`、`random.seed(42)`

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

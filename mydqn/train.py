"""
train.py —— 训练入口

在 CartPole-v1 上训练 DQN，最后把奖励曲线和损失曲线画出来存到 results/。

CartPole 规则：
    一根杆子立在小车上，每步可以向左或向右推。
    杆子倾斜超过 12 度、或小车移出画面，回合结束。
    每撑过一步得 1 分，满分 500 分。
    所以「平均奖励 475+」就说明基本学会了平衡。

运行：
    .venv\\Scripts\\python.exe train.py
"""

import os

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from agent import DQNAgent


def train():
    # 创建环境。
    # render_mode 不设置 → 不开窗口渲染，训练速度快很多。
    # 想肉眼看效果可以传 render_mode="human"（需要装 pygame）。
    env = gym.make('CartPole-v1')

    # 从环境里读出状态维度和动作个数，而不是硬编码 4 和 2。
    # observation_space.shape 是 (4,)，取 [0] 得到 4。
    # action_space.n 是离散动作个数，这里是 2。
    # 这样换个环境（比如 LunarLander）代码也不用改。
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # 实例化智能体：两个网络、优化器、回放池都在这里建好
    agent = DQNAgent(state_dim, action_dim)

    num_episodes = 500     # 最多训练多少回合
    rewards = []           # 每个回合的总奖励，用来画图
    losses = []            # 每次梯度更新的 loss，用来画图

    for episode in range(num_episodes):
        # reset() 返回 (初始状态, 额外信息字典)。
        # Gymnasium 的新 API 是二元组，旧版 Gym 只返回状态，
        # 所以这里用 state, _ 接住第二个返回值。
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            # ---- 1. 选动作 ----
            # ε-贪心：训练初期多半随机，后期多半按 Q 值最大的来
            action = agent.select_action(state)

            # ---- 2. 与环境交互 ----
            # Gymnasium 把「回合结束」拆成两个信号：
            #   terminated: 真正终止（杆子倒了 / 小车出界）
            #   truncated : 被外部截断（比如超过时间上限）
            # 两者任意一个为真，都表示这个回合结束了。
            # 但要注意语义差别：truncated 时的 next_state 其实是有效的，
            # 理论上不该把它的未来价值清零。这里为了简洁统一当成 done 处理，
            # 对 CartPole 影响很小（它不会 truncated）。
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # ---- 3. 存经验 ----
            # 把 (s, a, r, s', done) 塞进回放池，
            # 之后训练时随机抽样用，打破时序相关性
            agent.push(state, action, reward, next_state, done)

            # ---- 4. 学习一步 ----
            # 样本不足一个 batch 时返回 None，跳过
            # 每走一步就更新一次，这也是 DQN 常见的做法
            loss = agent.train()
            if loss is not None:
                losses.append(loss)

            # ---- 5. 前进 ----
            state = next_state
            total_reward += reward

        rewards.append(total_reward)
        
        # 每 10 回合打印一次最近 10 回合的平均奖励，观察学习进度
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(rewards[-10:]) #截取后十条
            print(f"Episode {episode+1}, Avg Reward: {avg_reward:.1f}, Epsilon: {agent.epsilon:.3f}")
        
        # 解决条件：连续100episode平均reward > 475
        # 用最近 100 回合的平均值判断，比只看 10 回合稳，避免偶然撞高分就停。
        # 满分是 500，475 是官方常用的「已解决」阈值。
        if len(rewards) >= 100 and np.mean(rewards[-100:]) > 475:
            print(f"Solved at episode {episode+1}!")
            break
        
    # 释放环境资源
    env.close()

    # 确保输出目录存在，否则 plt.savefig 会抛 FileNotFoundError。
    # exist_ok=True：目录已存在也不报错（可重复运行）
    os.makedirs("results", exist_ok=True)

    # 画两张子图：左奖励、右损失
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(rewards)
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Reward")
    ax1.set_title("Training Reward")
    
    # 平滑曲线
    # 原始奖励抖动很大，看不清趋势。
    # np.convolve 用长度 10 的滑动窗口求平均（mode='valid' 只保留完整窗口），
    # 结果长度是 len(rewards)-9，所以横坐标从 9 开始对齐。
    if len(rewards) > 10:
        smoothed = np.convolve(rewards, np.ones(10)/10, mode='valid')
        ax1.plot(range(9, len(rewards)), smoothed, 'r-', label='Smoothed')
        ax1.legend()
    
    # loss 曲线。
    # 注意 losses 长度 = 训练步数，可能几十万，直接画会很慢也很密。
    # 想看清楚可以改成 ax2.plot(losses[::100]) 或对 loss 做滑动平均。
    ax2.plot(losses)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Loss")
    ax2.set_title("Training Loss")
    
    # 自动调整子图间距，避免标签重叠
    plt.tight_layout()
    # 保存到文件（dpi=150 保证清晰度）
    plt.savefig("results/reward_curve.png", dpi=150)
    # 弹窗显示。如果只想存文件不想弹窗，把这行注释掉，
    # 或者设环境变量 MPLBACKEND=Agg 用无界面后端。
    plt.show()

if __name__ == "__main__":
    # 只有直接运行 train.py 时才执行训练；
    # 被别的文件 import 时不会自动开跑。
    train()

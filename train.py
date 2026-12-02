"""
train.py —— 训练入口

在 CartPole-v1 上训练 DQN，训练结束后：
    1. 把权重存到 results/dqn_cartpole.pth
    2. 用 utils.plot_training 画四联图到 results/reward_curve.png

CartPole 规则：
    一根杆子立在小车上，每步可以向左或向右推。
    杆子倾斜超过 12 度、或小车移出画面，回合结束。
    每撑过一步得 1 分，满分 500 分。
    所以「平均奖励 475+」就说明基本学会了平衡。

运行：
    .venv\\Scripts\\python.exe train.py
"""

import os
import random

import gymnasium as gym
import numpy as np
import torch

from agent import DQNAgent
from utils import plot_training


def train(num_episodes=500,
          model_path="results/dqn_cartpole.pth",
          plot_path="results/reward_curve.png",
          show_plot=False,
          agent_kwargs=None,
          seed=None,
          verbose=True,
          save_model=True,
          make_plot=True,
          solved_threshold=475.0):
    """
    训练 DQN。

    参数:
        num_episodes  最多训练多少回合（提前解决会 break）
        model_path    训练完保存权重的路径
        plot_path     曲线图保存路径
        show_plot     是否弹窗看图。默认 False，方便在脚本/后台跑
        agent_kwargs  传给 DQNAgent 的超参字典，例如 {"lr": 5e-4}
                      不传就用 agent.py 里的默认值
        seed          随机种子。固定后结果可复现（注意：CPU 上也无法做到
                      100% 一致，但方差会小很多）
        verbose       是否每 10 回合打印进度。批量实验时设 False 免得刷屏
        save_model    是否保存 .pth。筛选实验时设 False 省时间
        make_plot     是否画图。筛选实验时设 False 省时间

    返回:
        (rewards, losses, agent)
    """
    # 固定随机种子。
    # 涉及三个随机源：PyTorch 的权重初始化、NumPy、Python 的 random（ε-贪心和大 sample）
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    # 创建环境。
    # 注意：新版 gymnasium 里 LunarLander 只有 v3，v2 已废弃（会抛 DeprecatedEnv）。
    # render_mode 不设置 → 不开窗口渲染，训练速度快很多。
    # 想肉眼看效果可以传 render_mode="human"（需要装 pygame）。
    env = gym.make("LunarLander-v3")

    # 从环境里读出状态维度和动作个数，而不是硬编码 4 和 2。
    # observation_space.shape 是 (4,)，取 [0] 得到 4。
    # action_space.n 是离散动作个数，这里是 2。
    # 这样换个环境（比如 LunarLander）代码也不用改。
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # 实例化智能体：两个网络、优化器、回放池都在这里建好。
    # agent_kwargs 用来覆盖默认超参，为空时等同于 DQNAgent(state_dim, action_dim)
    agent = DQNAgent(state_dim, action_dim, **(agent_kwargs or {}))

    rewards = []           # 每个回合的总奖励，用来画图
    losses = []            # 每次梯度更新的 loss，用来画图

    # 环境的随机性（初始状态、状态转移）是 gymnasium 自己的 RNG 管的，
    # 只设 torch/numpy/random 的种子管不到它。
    # 所以第一回合 reset 时要把 seed 传进去，否则同配置跑两次的初始状态不同，
    # 结果没法复现，实验对比就没有意义了。
    first_reset = True

    for episode in range(num_episodes):
        # reset() 返回 (初始状态, 额外信息字典)。
        # Gymnasium 的新 API 是二元组，旧版 Gym 只返回状态，
        # 所以这里用 state, _ 接住第二个返回值。
        if first_reset and seed is not None:
            state, _ = env.reset(seed=seed)
            first_reset = False
        else:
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
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # ---- 3. 存经验 ----
            # 把 (s, a, r, s', done) 塞进回放池，
            # 之后训练时随机抽样用，打破时序相关性
            agent.push(state, action, reward, next_state, done)

            # ---- 4. 学习一步 ----
            # 样本不足一个 batch 时返回 None，跳过
            loss = agent.train()
            if loss is not None:
                losses.append(loss)

            # ---- 5. 前进 ----
            state = next_state
            total_reward += reward

        rewards.append(total_reward)

        # 每 10 回合打印一次最近 10 回合的平均奖励，观察学习进度
        if verbose and (episode + 1) % 10 == 0:
            avg_reward = np.mean(rewards[-10:]) #截取后十条
            print(f"Episode {episode+1}, Avg Reward: {avg_reward:.1f}, "
                  f"Epsilon: {agent.epsilon:.3f}", flush=True)

        # 解决条件：连续100episode平均reward > solved_threshold
        # 用最近 100 回合的平均值判断，比只看 10 回合稳，避免偶然撞高分就停。
        # 阈值因环境而异：
        #   CartPole-v1    满分 500，官方「已解决」线是 475
        #   LunarLander-v3 解决线是 200（奖励范围大约 -300 ~ +300）
        if len(rewards) >= 100 and np.mean(rewards[-100:]) > solved_threshold:
            if verbose:
                print(f"Solved at episode {episode+1}!")
            break

    # 释放环境资源
    env.close()

    # 保存权重。父目录不一定存在（results/ 可能被删），所以先确保目录在。
    if save_model:
        os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
        agent.save(model_path)
        if verbose:
            print(f"模型已保存: {model_path}")

    # 画四联图（原始奖励 / 平滑奖励 / 损失 / 奖励分布）。
    # 目录创建、空数据判断、坐标对齐都在 plot_training 里处理了。
    if make_plot:
        plot_training(rewards, losses, save_path=plot_path, show=show_plot)
        if verbose:
            print(f"曲线图已保存: {plot_path}")

    # 打印最终成绩，方便直接写进 README
    if verbose:
        print(f"\n训练结束: {len(rewards)} 回合")
        print(f"  最后 10 回合平均奖励: {np.mean(rewards[-10:]):.1f}")
        print(f"  最后 100 回合平均奖励: {np.mean(rewards[-100:]):.1f}")

    return rewards, losses, agent


if __name__ == "__main__":
    # 只有直接运行 train.py 时才执行训练；
    # 被别的文件 import 时不会自动开跑。
    #
    # 下面这套是 LunarLander-v3 的配置。
    # LunarLander 比 CartPole 难得多：状态 8 维、动作 4 个、奖励范围 -300~+300，
    # 所以回放池要更大、训练回合要更多、探索期要更长。
    train(
        num_episodes=1000,
        model_path="results/dqn_lunarlander.pth",
        plot_path="results/lunarlander_curve.png",
        # 🌙 想回到 CartPole：把上面两行路径改回 cartpole，并把下面换成
        #    num_episodes=500, solved_threshold=475.0, agent_kwargs=None
        agent_kwargs=dict(
            buffer_size=50000,     # 10000 → 50000：状态更复杂，需要更多样本
            target_update=200,     # 100 → 200：目标网络更稳定
            epsilon_decay=0.998,   # 0.9995 → 0.998：动作空间变大，探索可以稍短
            batch_size=128,
        ),
        solved_threshold=200.0,    # LunarLander 的官方解决线
        seed=0,
    )

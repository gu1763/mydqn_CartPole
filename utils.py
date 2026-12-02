"""
utils.py —— 可视化与录屏工具

提供两个函数：
    plot_training(rewards, losses, ...)  → 画 2x2 训练曲线图并保存
    record_video(agent, ...)             → 让训练好的智能体跑几回合，录成 GIF

两个函数都会自动创建输出目录（父目录不存在也不会报错）。
"""

import os

import matplotlib.pyplot as plt
import numpy as np


def _ensure_parent(path):
    """确保 path 的父目录存在。path 可以是相对路径或绝对路径。"""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)


def plot_training(rewards, losses, save_path="results/training.png",
                  window=20, show=False):
    """
    画训练过程四联图：原始奖励、平滑奖励、损失、奖励分布。

    参数:
        rewards   每个回合的总奖励（list / np.array）
        losses    每次梯度更新的 loss（list），为空也能画
        save_path 图片保存路径，父目录会自动创建
        window    平滑窗口大小，太大会过度平滑，太小看不出趋势
        show      是否弹窗显示。True 时会阻塞，脚本/无界面环境设 False

    返回:
        实际保存的文件路径
    """
    _ensure_parent(save_path)

    rewards = list(rewards)
    losses = list(losses)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ---- 左上：原始 reward ----
    # alpha=0.3 让曲线半透明，因为原始奖励抖动很大，画实线会糊成一团
    axes[0, 0].plot(rewards, alpha=0.3, color='blue')
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].set_ylabel("Reward")
    axes[0, 0].set_title("Raw Reward")

    # ---- 右上：平滑 reward ----
    # np.convolve + mode='valid' 只保留完整窗口，
    # 结果长度 = len(rewards) - window + 1。
    # 关键：横坐标要从 window-1 开始，否则平滑线会整体左移，和原始曲线对不上。
    if len(rewards) > window:
        smoothed = np.convolve(rewards, np.ones(window) / window, mode='valid')
        x = np.arange(len(smoothed)) + (window - 1)
        axes[0, 1].plot(x, smoothed, color='red')
        axes[0, 1].set_title(f"Smoothed Reward (window={window})")
    else:
        # 回合数还不如窗口长时画不了平滑线，给个提示而不是留一片空白
        axes[0, 1].text(0.5, 0.5, "too few episodes", ha='center', va='center',
                        transform=axes[0, 1].transAxes)
        axes[0, 1].set_title(f"Smoothed Reward (window={window})")
    axes[0, 1].set_xlabel("Episode")
    axes[0, 1].set_ylabel("Reward")

    # ---- 左下：loss ----
    # losses 的长度是训练步数，可能十几万，画出来会很密，所以用 alpha 压淡
    axes[1, 0].plot(losses, alpha=0.5, color='green')
    axes[1, 0].set_xlabel("Step")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].set_title("Training Loss")

    # ---- 右下：最近 100 回合的奖励分布 ----
    # 空列表传给 hist 会抛异常，所以先判断
    recent = rewards[-100:]
    if recent:
        axes[1, 1].hist(recent, bins=20, color='purple', alpha=0.7)
        axes[1, 1].set_title("Reward Distribution (last 100)")
    else:
        axes[1, 1].text(0.5, 0.5, "no data", ha='center', va='center',
                        transform=axes[1, 1].transAxes)
        axes[1, 1].set_title("Reward Distribution (last 100)")
    axes[1, 1].set_xlabel("Reward")
    axes[1, 1].set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)

    if show:
        plt.show()

    # 关掉这个 figure 释放内存。
    # 用 plt.close(fig) 而不是 plt.close()：后者关的是「当前」figure，
    # 多个图并存时可能关错对象。
    plt.close(fig)
    return save_path


def record_video(agent, env_name="CartPole-v1", num_episodes=3,
                 save_path="results/demo.gif", fps=30, max_frames_per_ep=300):
    """
    让智能体在环境里跑几回合，录成 GIF。

    参数:
        agent              已经训练好的 DQNAgent
        env_name           环境名
        num_episodes       录几个回合
        save_path          GIF 保存路径，父目录自动创建
        fps                播放帧率
        max_frames_per_ep  每回合最多录多少帧。
                           一个满分局是 500 步，3 回合就是 1500 帧，
                           GIF 会大到几十 MB，所以默认截断到 300 帧。

    返回:
        (gif 路径, 每回合得分列表)

    注意:
        CartPole 的 rgb_array 渲染同样依赖 pygame，
        没装会报 DependencyNotInstalled，需要：
            pip install "gymnasium[classic-control]"
    """
    import gymnasium as gym
    import imageio

    _ensure_parent(save_path)

    env = gym.make(env_name, render_mode="rgb_array")

    # 录 demo 时必须关掉探索：ε 还在 0.01 的话，
    # 每 100 步就有 1 步是随机的，看起来像智能体突然「抽风」。
    # 先备份原值，录完再恢复，不破坏调用方的状态。
    eps_backup = getattr(agent, "epsilon", None)
    if eps_backup is not None:
        agent.epsilon = 0.0

    frames = []
    returns = []

    try:
        for ep in range(num_episodes):
            state, _ = env.reset()
            done = False
            total_reward = 0
            n_frames = 0

            while not done:
                # 先渲染当前画面再行动，这样第一帧就是初始状态
                frames.append(env.render())

                action = agent.select_action(state)
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                total_reward += reward
                n_frames += 1
                if n_frames >= max_frames_per_ep:
                    break

            returns.append(total_reward)
            print(f"  demo episode {ep + 1}: return = {total_reward:.0f}, "
                  f"frames = {n_frames}")
    finally:
        # 不管录制过程中有没有异常，都要关环境、恢复 epsilon
        env.close()
        if eps_backup is not None:
            agent.epsilon = eps_backup

    if not frames:
        raise RuntimeError("一帧都没录到，检查环境是否正常")

    imageio.mimsave(save_path, frames, fps=fps)
    return save_path, returns

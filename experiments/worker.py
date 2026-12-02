"""
worker.py —— 单个超参组合的训练进程

由 run_grid.py 用 subprocess 拉起，一次只跑一个配置，
训练完把指标以 JSON 打到 stdout（前缀 RESULT）。

单独用：
    python experiments/worker.py "{\"episodes\":200,\"kwargs\":{\"lr\":0.001}}"
"""

import json
import os
import sys
import time

# 这些环境变量必须在 import torch 之前设置，否则 OpenMP 已经初始化，改不动了。
# 目的是让每个并行进程只用 1 个线程，避免 12 个进程 × N 线程把 CPU 抢爆。
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["SDL_VIDEODRIVER"] = "dummy"

# 把项目根目录加进 sys.path，这样能 import train / agent
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch

torch.set_num_threads(1)

from train import train


def compute_metrics(rewards):
    """从每回合奖励里算出评价指标。"""
    r = np.asarray(rewards, dtype=float)

    last10 = r[-10:]
    last100 = r[-100:] if len(r) >= 100 else r

    # 平滑曲线（窗口 10）的最高点，反映「最好能达到多少」
    if len(r) >= 10:
        smooth10 = np.convolve(r, np.ones(10) / 10, mode="valid")
        best10 = float(smooth10.max())
    else:
        best10 = float(r.mean())

    # 首次「已解决」的回合：最近 100 回合平均 > 475 的那一刻
    solved_ep = None
    if len(r) >= 100:
        roll100 = np.convolve(r, np.ones(100) / 100, mode="valid")
        hits = np.where(roll100 > 475)[0]
        if len(hits):
            # hits[0] 是窗口起点的下标，窗口终点即达成时的回合下标（0-based）
            solved_ep = int(hits[0] + 99)

    return {
        "n_episodes": int(len(r)),
        "last10_mean": round(float(last10.mean()), 2),
        "last100_mean": round(float(last100.mean()), 2),
        "last100_std": round(float(last100.std()), 2),
        "best_window10": round(best10, 2),
        "solved_episode": solved_ep,
    }


if __name__ == "__main__":
    cfg = json.loads(sys.argv[1])
    t0 = time.time()

    rewards, losses, agent = train(
        num_episodes=cfg["episodes"],
        agent_kwargs=cfg.get("kwargs", {}),
        seed=cfg.get("seed"),
        verbose=False,
        save_model=False,   # 筛选阶段不存权重，省 IO
        make_plot=False,    # 筛选阶段不画图，省时间
    )

    result = compute_metrics(rewards)
    result["config"] = cfg.get("kwargs", {})
    result["seed"] = cfg.get("seed")
    result["seconds"] = round(time.time() - t0, 1)

    # 一行 JSON，方便 run_grid.py 解析
    print("RESULT " + json.dumps(result), flush=True)

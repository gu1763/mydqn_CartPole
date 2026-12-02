"""
run_grid.py —— 批量跑超参组合

覆盖 learning_rate.py 里定义的 3×3×3 = 27 组：
    lr           ∈ {0.001, 0.01, 0.1}
    batch_size   ∈ {32, 64, 128}
    target_update∈ {50, 100, 200}

每组在独立子进程里跑，并行度受 CPU 核数限制。
结果写到 results/grid_results.json，每个进程的完整输出在 results/grid_logs/。

用法：
    python experiments/run_grid.py

可通过环境变量调整：
    SCREEN_EPISODES  每组训练多少回合（默认 200）
    PARALLEL         同时跑几个进程（默认 12）
    SEED             随机种子（默认 0）
"""

import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
WORKER = ROOT / "experiments" / "worker.py"

EPISODES = int(os.environ.get("SCREEN_EPISODES", "200"))
PARALLEL = int(os.environ.get("PARALLEL", "12"))
SEED = int(os.environ.get("SEED", "0"))

RESULTS_DIR = ROOT / "results"
LOG_DIR = RESULTS_DIR / "grid_logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

OUT_JSON = RESULTS_DIR / "grid_results.json"


def build_configs():
    """生成 27 组超参组合。"""
    configs = []
    for lr, batch_size, target_update in itertools.product(
        [0.001, 0.01, 0.1], [32, 64, 128], [50, 100, 200]
    ):
        configs.append({
            "lr": lr,
            "batch_size": batch_size,
            "target_update": target_update,
        })
    return configs


def tag(kwargs):
    """给每个配置生成短文件名，例如 lr0.001_bs64_tu50。"""
    return f"lr{kwargs['lr']}_bs{kwargs['batch_size']}_tu{kwargs['target_update']}"


def run_batch(batch):
    """并行启动一批 worker，等全部结束后返回结果列表。"""
    procs = []
    for cfg in batch:
        name = tag(cfg)
        payload = json.dumps({"episodes": EPISODES, "kwargs": cfg, "seed": SEED})
        log_path = LOG_DIR / f"{name}.log"

        # 每个 worker 单独一个进程，stdout/stderr 全写到日志文件
        f = open(log_path, "w", encoding="utf-8")
        p = subprocess.Popen(
            [str(PYTHON), str(WORKER), payload],
            stdout=f, stderr=subprocess.STDOUT,
            cwd=str(ROOT),
        )
        procs.append({"name": name, "cfg": cfg, "proc": p, "log": log_path, "fh": f})

    results = []
    for item in procs:
        item["proc"].wait()
        item["fh"].close()

        text = item["log"].read_text(encoding="utf-8", errors="replace")
        line = next((l for l in text.splitlines() if l.startswith("RESULT ")), None)

        if line:
            results.append(json.loads(line[len("RESULT "):]))
        else:
            # 进程崩了，记录为失败，并把日志尾部带出来方便排查
            tail = "\n".join(text.strip().splitlines()[-5:])
            results.append({
                "config": item["cfg"],
                "seed": SEED,
                "error": tail or f"exit code {item['proc'].returncode}",
            })
    return results


def main():
    configs = build_configs()
    total = len(configs)
    print(f"共 {total} 组配置，每组 {EPISODES} 回合，并行 {PARALLEL}，seed={SEED}")
    print(f"python: {PYTHON}")
    print("-" * 60, flush=True)

    all_results = []
    t0 = time.time()

    for start in range(0, total, PARALLEL):
        batch = configs[start:start + PARALLEL]
        idx = start // PARALLEL + 1
        n_waves = (total + PARALLEL - 1) // PARALLEL
        print(f"\n[第 {idx}/{n_waves} 批] 启动 {len(batch)} 个进程...", flush=True)

        batch_results = run_batch(batch)
        all_results.extend(batch_results)

        for r in batch_results:
            cfg = r.get("config", {})
            name = tag(cfg) if cfg else "?"
            if "error" in r:
                print(f"  {name:<24} 失败: {r['error'].splitlines()[-1][:70]}")
            else:
                print(f"  {name:<24} last100={r['last100_mean']:>6.1f} "
                      f"std={r['last100_std']:>5.1f} "
                      f"best10={r['best_window10']:>5.1f} "
                      f"({r['seconds']:.0f}s)")

        # 每批结束就落盘，防止中途被打断丢结果
        OUT_JSON.write_text(json.dumps(all_results, indent=2, ensure_ascii=False),
                            encoding="utf-8")

    elapsed = time.time() - t0
    print("-" * 60)
    print(f"全部完成，用时 {elapsed / 60:.1f} 分钟，结果: {OUT_JSON}")

    # 按「末100均值」排序打印排行榜（失败的排最后）
    ok = [r for r in all_results if "error" not in r]
    bad = [r for r in all_results if "error" in r]
    ok.sort(key=lambda r: (r["last100_mean"], -r["last100_std"]), reverse=True)

    print(f"\n{'排名':<4}{'lr':<8}{'bs':<6}{'tu':<6}{'末100均值':>10}{'标准差':>8}{'最好10回合':>12}")
    print("-" * 60)
    for i, r in enumerate(ok, 1):
        c = r["config"]
        print(f"{i:<4}{c['lr']:<8}{c['batch_size']:<6}{c['target_update']:<6}"
              f"{r['last100_mean']:>10.1f}{r['last100_std']:>8.1f}{r['best_window10']:>12.1f}")
    if bad:
        print(f"\n失败 {len(bad)} 组:")
        for r in bad:
            print(f"  {r['config']}: {r['error'].splitlines()[-1][:80]}")


if __name__ == "__main__":
    main()

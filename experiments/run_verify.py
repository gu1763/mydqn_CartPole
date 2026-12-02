"""
run_verify.py —— 对初筛排名靠前的配置做复验

单次 200 回合的结果噪声很大（DQN 方差本来就高），
所以对候选配置用更多回合、多个随机种子重跑，取平均再定胜负。

结果写到 results/verify_results.json。
"""

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
WORKER = ROOT / "experiments" / "worker.py"

EPISODES = int(os.environ.get("VERIFY_EPISODES", "500"))
PARALLEL = int(os.environ.get("PARALLEL", "12"))

RESULTS_DIR = ROOT / "results"
LOG_DIR = RESULTS_DIR / "verify_logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

OUT_JSON = RESULTS_DIR / "verify_results.json"

# 初筛前 3 名 + 当前默认配置作为基线对照
CANDIDATES = [
    {"lr": 0.001, "batch_size": 128, "target_update": 100},
    {"lr": 0.001, "batch_size": 32,  "target_update": 100},
    {"lr": 0.001, "batch_size": 64,  "target_update": 50},
    {"lr": 0.001, "batch_size": 64,  "target_update": 100},   # 基线
]
SEEDS = [0, 1, 2]

# 允许用环境变量覆盖，方便追加别的对比实验而不改代码
if os.environ.get("CANDIDATES_JSON"):
    CANDIDATES = json.loads(os.environ["CANDIDATES_JSON"])
if os.environ.get("SEEDS_JSON"):
    SEEDS = json.loads(os.environ["SEEDS_JSON"])


def tag(kwargs, seed):
    """
    生成唯一文件名。
    必须把 kwargs 里所有键都编进去，否则不同配置会撞名、
    日志互相覆盖，结果就全乱了（这个坑踩过一次）。
    """
    base = ["lr", "batch_size", "target_update"]
    parts = [f"{k}{kwargs[k]}" for k in base if k in kwargs]
    # 其余非基础参数（如 epsilon_decay）按字母序追加
    for k in sorted(kwargs):
        if k not in base:
            parts.append(f"{k}{kwargs[k]}")
    parts.append(f"s{seed}")
    return "_".join(parts)


def main():
    jobs = []
    for cfg in CANDIDATES:
        for seed in SEEDS:
            jobs.append({"cfg": cfg, "seed": seed, "name": tag(cfg, seed)})

    print(f"复验 {len(jobs)} 组（{len(CANDIDATES)} 配置 × {len(SEEDS)} 种子），"
          f"每组 {EPISODES} 回合，并行 {PARALLEL}")

    results = []
    t0 = time.time()

    for start in range(0, len(jobs), PARALLEL):
        batch = jobs[start:start + PARALLEL]
        procs = []
        for job in batch:
            payload = json.dumps({
                "episodes": EPISODES,
                "kwargs": job["cfg"],
                "seed": job["seed"],
            })
            log_path = LOG_DIR / f"{job['name']}.log"
            fh = open(log_path, "w", encoding="utf-8")
            p = subprocess.Popen(
                [str(PYTHON), str(WORKER), payload],
                stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT),
            )
            procs.append((job, p, fh, log_path))

        for job, p, fh, log_path in procs:
            p.wait()
            fh.close()
            text = log_path.read_text(encoding="utf-8", errors="replace")
            line = next((l for l in text.splitlines() if l.startswith("RESULT ")), None)
            if line:
                r = json.loads(line[len("RESULT "):])
                results.append(r)
                print(f"  {job['name']:<32} last100={r['last100_mean']:>6.1f} "
                      f"std={r['last100_std']:>5.1f}", flush=True)
            else:
                tail = "\n".join(text.strip().splitlines()[-3:])
                print(f"  {job['name']:<32} FAILED: {tail[:60]}", flush=True)
                results.append({"config": job["cfg"], "seed": job["seed"],
                                "error": tail})

    # 按配置聚合
    agg = {}
    for r in results:
        if "error" in r:
            continue
        cfg = r["config"]
        key = tuple(sorted(cfg.items()))
        agg.setdefault(key, {"means": [], "stds": [], "best": [], "solved": []})
        agg[key]["means"].append(r["last100_mean"])
        agg[key]["stds"].append(r["last100_std"])
        agg[key]["best"].append(r["best_window10"])
        if r.get("solved_episode") is not None:
            agg[key]["solved"].append(r["solved_episode"])

    summary = []
    for key, v in agg.items():
        d = dict(key)
        summary.append({
            "kappa": d,
            "lr": d.get("lr"), "batch_size": d.get("batch_size"),
            "target_update": d.get("target_update"),
            "epsilon_decay": d.get("epsilon_decay", 0.995),
            "mean_of_last100": round(sum(v["means"]) / len(v["means"]), 1),
            "worst_last100": round(min(v["means"]), 1),
            "mean_std": round(sum(v["stds"]) / len(v["stds"]), 1),
            "mean_best10": round(sum(v["best"]) / len(v["best"]), 1),
            "solved_count": len(v["solved"]),
            "runs": len(v["means"]),
        })
    summary.sort(key=lambda s: (s["mean_of_last100"], -s["mean_std"]), reverse=True)

    print("\n" + "=" * 88)
    print(f"{'lr':<8}{'bs':<6}{'tu':<6}{'eps_decay':<11}"
          f"{'平均末100':>10}{'最差末100':>10}{'平均std':>9}{'已解决':>8}")
    print("-" * 88)
    for s in summary:
        print(f"{s['lr']:<8}{s['batch_size']:<6}{s['target_update']:<6}"
              f"{s['epsilon_decay']:<11}"
              f"{s['mean_of_last100']:>10.1f}{s['worst_last100']:>10.1f}"
              f"{s['mean_std']:>9.1f}{s['solved_count']:>5}/{s['runs']:<3}")
    print("=" * 88)
    print(f"用时 {(time.time() - t0) / 60:.1f} 分钟")

    OUT_JSON.write_text(json.dumps({"summary": summary, "raw": results}, indent=2,
                                   ensure_ascii=False), encoding="utf-8")
    print(f"结果: {OUT_JSON}")


if __name__ == "__main__":
    main()

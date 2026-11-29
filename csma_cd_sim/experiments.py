# -*- coding: utf-8 -*-
"""实验主程序：跑仿真、出数据表。四种用途合在一个文件里。

    python experiments.py scan      # 主扫描：3 策略 × 4 种站点数 × 25 档负载 → sweep_results.csv
    python experiments.py qtable    # 只重跑 QTable（改统计口径或调参后用，保留其它行）
    python experiments.py compare   # 七策略统一对比（报告表5、图3 用）→ compare7.csv
    python experiments.py tune      # AdaptiveV2 的 success_decay × 窗口上限网格搜索

scan 是全网格重跑，几分钟；tune 只在一个场景上试参数，很快。
所有策略每组都跑 5 个种子取均值——单次仿真的方差能到 ±0.02，看得比这个细
就没有意义了。
"""
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(__file__))

import mlp_strategy  # noqa: F401  导入即把 MLP 注册进策略表
import sim
from sim import Simulation
from strategies import AdaptiveBackoffV2, BackoffStrategy, STRATEGIES

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "results")
WEIGHTS = os.path.join(RESULTS, "mlp_weights.json")

SEEDS = (1, 2, 3, 4, 5)
N_LIST = (5, 10, 20, 50)
G_LIST = tuple(round(0.1 * i, 1) for i in range(1, 26))  # 0.1 ~ 2.5
FIELDS = ["strategy", "N", "G", "utilization", "util_std",
          "coll_per_frame", "drop_rate"]
MAIN_STRATS = ("BEB", "AdaptiveV2", "QTable")
# QTable 要先自学 5000 帧，这段不计入统计；其它策略没有学习期
LEARN = {"QTable": 5000}


# ---------------- 基础设施 ----------------

def run_one(strategy, N, G, seed):
    kw = {"weights_path": WEIGHTS} if strategy == "MLP" else {}
    return Simulation(n_stations=N, offered_load=G, strategy=strategy,
                      strategy_kwargs=kw, seed=seed,
                      n_frames_target=25000,
                      warmup_frames=LEARN.get(strategy, 0)).run()


def summarize(strategy, N, G, seeds=SEEDS):
    rows = [run_one(strategy, N, G, sd) for sd in seeds]
    return {
        "strategy": strategy, "N": N, "G": G,
        "utilization": round(statistics.mean(r["utilization"] for r in rows), 5),
        "util_std": round(statistics.stdev(r["utilization"] for r in rows), 5),
        "coll_per_frame": round(statistics.mean(r["collision_per_success"]
                                                for r in rows), 5),
        "drop_rate": round(statistics.mean(r["drop_rate"] for r in rows), 6),
    }


def make_fixed(a):
    """固定窗口基线：冲突后总是从 2^a 个时隙里均匀抽，不做任何学习。"""
    class Fixed(BackoffStrategy):
        name = "Fixed%d" % (2 ** a)

        def __init__(self, max_retries=16, seed=None):
            super().__init__(max_retries, max_backoff_exp=10, seed=seed)

        def pick_backoff_slots(self):
            return self.rng.randrange(2 ** a)
    return Fixed


for _a in (2, 3, 4, 5, 6, 7):
    STRATEGIES["Fixed%d" % (2 ** _a)] = make_fixed(_a)


# ---------------- scan：主扫描 ----------------

def cmd_scan():
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "sweep_results.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for strat in MAIN_STRATS:
            for N in N_LIST:
                for G in G_LIST:
                    row = summarize(strat, N, G)
                    writer.writerow(row)
                    print(f"{strat:9s} N={N:<3} G={G:<4} "
                          f"S={row['utilization']:.4f} ±{row['util_std']:.4f}")
    print("saved:", out)


# ---------------- qtable：只重跑一组 ----------------

def cmd_qtable():
    """统计口径改过之后，只有带学习期的 QTable 数据受影响，单独重跑它就够。"""
    out = os.path.join(RESULTS, "sweep_results.csv")
    keep = []
    with open(out, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["strategy"] != "QTable":
                keep.append(row)

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in keep:
            writer.writerow(row)
        for N in N_LIST:
            for G in G_LIST:
                row = summarize("QTable", N, G)
                writer.writerow(row)
                print(f"QTable N={N:<3} G={G:<4} S={row['utilization']:.4f}")
    print("done")


# ---------------- compare：七策略对比 ----------------

def cmd_compare():
    """给报告定表用。

    两个非 AI 基线 Fixed4/Fixed8/Fixed16 是故意加进来的：评估 AI 策略之前，
    得先知道"最笨但窗口大小凑巧合适"的常数策略能到多少分，否则容易把
    "只是换了个更合适的窗口大小"当成"学习带来的收益"。
    """
    scen = ((5, 1.2), (5, 2.0), (10, 1.2), (10, 2.5),
            (20, 2.0), (20, 2.5), (50, 2.0), (50, 2.5))
    cols = ["BEB", "AdaptiveV2", "QTable", "MLP",
            "Fixed4", "Fixed8", "Fixed16"]

    rows = []
    print("%-14s" % "场景" + "".join("%10s" % c for c in cols))
    for N, G in scen:
        vals = []
        for c in cols:
            m = statistics.mean(run_one(c, N, G, sd)["utilization"]
                                for sd in SEEDS)
            vals.append(m)
            rows.append([c, N, G, round(m, 4)])
        print("N=%-3d G=%-4.1f" % (N, G) + "".join("%10.4f" % v for v in vals))

    out = os.path.join(RESULTS, "compare7.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "N", "G", "utilization"])
        w.writerows(rows)
    print("\n已存", out)


# ---------------- tune：V2 参数网格 ----------------

def cmd_tune():
    """V2 是冲着过饱和区设计的，所以按 G=2.0 与 2.5 两点的 S 之和排序；
    轻载下大家都贴着 S=G，比不出差别。"""
    tag = "TuneV2"
    best = None
    for decay in (1, 2, 4, 8):
        for maxexp in (6, 8, 10):
            # 临时把带参数的版本挂到策略表上，跑完摘掉
            def factory(seed=None, _d=decay, _m=maxexp):
                return AdaptiveBackoffV2(max_backoff_exp=_m,
                                         success_decay=_d, seed=seed)

            sim.STRATEGIES[tag] = factory
            try:
                row = [sim.Simulation(n_stations=10, offered_load=G, strategy=tag,
                                      seed=1).run()["utilization"]
                       for G in (0.3, 1.2, 2.0, 2.5)]
            finally:
                del sim.STRATEGIES[tag]

            print(f"decay={decay} maxexp={maxexp}: "
                  f"S@G0.3={row[0]:.4f} @1.2={row[1]:.4f} "
                  f"@2.0={row[2]:.4f} @2.5={row[3]:.4f}")
            if best is None or row[2] + row[3] > best[0]:
                best = (row[2] + row[3], decay, maxexp)
    print("BEST (by S@G2.0+2.5):", best)


TASKS = {"scan": cmd_scan, "qtable": cmd_qtable,
         "compare": cmd_compare, "tune": cmd_tune}

if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else "scan"
    if want in TASKS:
        TASKS[want]()
    else:
        print("可用：", ", ".join(TASKS))

# -*- coding: utf-8 -*-
"""对照实验合集：报告里那些"推翻原结论"的证据，全从这个文件跑出来。

用法：
    python ablations.py all       # 全部跑一遍（约 25 分钟）
    python ablations.py table3    # 报告表3 的 S/D 双列（六场景 × 七策略 × 5 种子）
    python ablations.py window    # 实测平均退避窗口 + MLP 采样对比（表4、表6）
    python ablations.py random    # 随机化消融（表2）
    python ablations.py drop      # 丢帧率检查（八场景 × 七策略）
    python ablations.py fixed     # 固定窗口基线全扫
    python ablations.py greedy    # 关掉探索还剩多少性能
    python ablations.py qtable    # 挖 Q 表内部，看学到什么

每张表的结果都会落到 results/ 下对应的 CSV（ab_window / ab_sampling /
ab_random / ab_greedy / table3），check.py report 会拿 DOCX 里的数字回查
这些 CSV，对不上就报错。

为什么需要这些实验：项目推进到一半时发现，只看信道利用率 S 会得出
"固定窗口这种零学习的策略比 AI 还好"的结论。把丢帧率一起看才明白，
那个高分是靠丢帧刷出来的。所以这一整套对照实验的核心目的，是给每个
策略找它"赢在哪、代价是什么"。
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))

import sim
import mlp_strategy  # 副作用：把 MLP 注册进策略表
from sim import Simulation
from strategies import BackoffStrategy, STRATEGIES
from qtable_strategy import QLearningBackoff

HERE = os.path.dirname(__file__)
WEIGHTS = os.path.join(HERE, "results", "mlp_weights.json")

SCEN = ((5, 1.2), (5, 2.0), (10, 1.2), (10, 2.5),
        (20, 2.0), (20, 2.5), (50, 2.0), (50, 2.5))


# ---------------- 几个临时策略 ----------------

def make_fixed(a):
    """固定窗口：冲突后总是从 2^a 个时隙里均匀抽，不学任何东西。"""
    class Fixed(BackoffStrategy):
        name = "Fixed%d" % (2 ** a)

        def __init__(self, max_retries=16, seed=None):
            super().__init__(max_retries, max_backoff_exp=10, seed=seed)

        def pick_backoff_slots(self):
            return self.rng.randrange(2 ** a)
    return Fixed


for _a in (2, 3, 4, 5, 6, 7):
    STRATEGIES["Fixed%d" % (2 ** _a)] = make_fixed(_a)


class PureRand(BackoffStrategy):
    """纯随机：动作均匀抽 0..10，完全不查表。"""
    name = "PureRand"

    def pick_backoff_slots(self):
        a = self.rng.randrange(11)
        return self.rng.randrange(2 ** a)


class MLPGreedy(mlp_strategy.MLPBackoff):
    """同一个网络，但推理取 argmax 不采样。"""
    name = "MLPGreedy"

    def pick_backoff_slots(self):
        q = mlp_strategy.mlp_forward(self._features(), self.W1, self.b1,
                                     self.W2, self.b2)
        a = max(range(len(q)), key=lambda k: q[k])
        self.window = 2 ** a
        return self.rng.randrange(self.window)


STRATEGIES[PureRand.name] = PureRand
STRATEGIES[MLPGreedy.name] = MLPGreedy


def run(strategy, N, G, seeds=(1, 2, 3), frames=25000):
    """跑一组，返回 (S 均值, 丢帧率均值, 冲突率均值)。"""
    us, ds, cs = [], [], []
    for sd in seeds:
        kw = {}
        if strategy in ("MLP", "MLPGreedy"):
            kw["weights_path"] = WEIGHTS
        r = Simulation(n_stations=N, offered_load=G, strategy=strategy,
                       strategy_kwargs=kw, seed=sd, n_frames_target=frames,
                       warmup_frames=5000 if strategy.startswith("Q") else 0).run()
        us.append(r["utilization"])
        ds.append(r["drop_rate"])
        cs.append(r["collision_per_success"])
    n = len(seeds)
    return sum(us) / n, sum(ds) / n, sum(cs) / n


def table(heads, rows, fmt="%9.4f"):
    print("%-14s" % "场景" + "".join("%10s" % h for h in heads))
    for label, vals in rows:
        print("%-14s" % label + "".join(fmt % v for v in vals))


def save_csv(name, header, rows):
    """把对照实验的结果也落成 CSV，免得报告里的数字只能在控制台翻。"""
    import csv
    path = os.path.join(HERE, "results", name)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("saved:", path)


# ---------------- 1. 固定窗口基线 ----------------

def exp_fixed():
    """不做任何学习的常数窗口，能拿到多少分？给 AI 找一个诚实参照系。"""
    print("\n=== 固定窗口基线：冲突后恒定窗口，无学习 ===")
    heads = ["BEB", "Fixed4", "Fixed8", "Fixed16", "Fixed32", "QTable"]
    for N, G in SCEN:
        vals = []
        for s in ("BEB", "Fixed4", "Fixed8", "Fixed16", "Fixed32", "QTable"):
            vals.append(run(s, N, G)[0])
        table(heads, [("N=%d, G=%.1f" % (N, G), vals)])


# ---------------- 2. 丢帧率（关键实验） ----------------

def exp_drop():
    """把丢帧率一起打出来。固定窗口的高 S 是不是靠丢帧换的，看这张表。"""
    print("\n=== 丢帧率检查：高利用率是不是靠丢帧刷出来的 ===")
    for N, G in SCEN:
        print("N=%-3d G=%-4.1f" % (N, G))
        for s in ("BEB", "AdaptiveV2", "QTable", "MLP",
                  "Fixed4", "Fixed8", "Fixed16"):
            S, D, _ = run(s, N, G)
            print("    %-12s S=%.4f  丢帧率=%.4f" % (s, S, D))


# ---------------- 3. 退避窗口实测 ----------------

class WindowCounter:
    """包一层计数，记录每次冲突后选的退避时隙数。"""

    def __init__(self):
        self.total = 0
        self.n = 0

    def mean(self):
        return self.total / self.n if self.n else 0.0


def measure_window(strategy, N, G, seeds=(1, 2, 3)):
    acc = WindowCounter()
    for sd in seeds:
        kw = {"weights_path": WEIGHTS} if strategy == "MLP" else {}
        sm = Simulation(n_stations=N, offered_load=G, strategy=strategy,
                        strategy_kwargs=kw, seed=sd, n_frames_target=20000,
                        warmup_frames=5000 if strategy == "QTable" else 0)
        for st in sm.stations:
            orig = st.pick_backoff_slots

            def wrapped(orig=orig):
                v = orig()
                acc.total += v
                acc.n += 1
                return v

            st.pick_backoff_slots = wrapped
        sm.run()
    return acc.mean(), acc.n


def exp_window():
    """策略实际选出的平均退避窗口——比 S 更接近机制的量。"""
    print("\n=== 实测平均退避窗口（时隙） ===")
    print("%-14s %12s %12s" % ("场景", "平均窗口", "决策次数"))
    rows_w = []
    for N, G in ((5, 2.0), (20, 2.5), (50, 2.0)):
        for s in ("BEB", "AdaptiveV2", "QTable", "MLP"):
            m, n = measure_window(s, N, G)
            print("N=%-3d G=%-4.1f %-10s %12.2f %12d" % (N, G, s, m, n))
            rows_w.append([s, N, G, "%.2f" % m, n])
        print()
    save_csv("ab_window.csv", ["strategy", "N", "G", "mean_window", "decisions"], rows_w)

    print("=== MLP 温度采样 vs 纯 argmax（随机化红利到底有多大） ===")
    print("%-14s %10s %10s %10s" % ("场景", "T=0.3采样", "argmax", "差"))
    rows_s = []
    for N, G in SCEN:
        a = run("MLP", N, G, seeds=(1, 2, 3, 4, 5), frames=20000)[0]
        b = run("MLPGreedy", N, G, seeds=(1, 2, 3, 4, 5), frames=20000)[0]
        print("N=%-3d G=%-4.1f %10.4f %10.4f %+10.4f" % (N, G, a, b, a - b))
        rows_s.append([N, G, "%.4f" % a, "%.4f" % b])
    save_csv("ab_sampling.csv", ["N", "G", "sample_T03", "argmax"], rows_s)


# ---------------- 4. 随机化消融 ----------------

def exp_random():
    """QTable 赢，是表学得准，还是"在 11 档窗口里随机撒"本身就够？"""
    print("\n=== 随机化消融：纯随机 vs 查表 ===")
    heads = ["QTable", "PureRand", "Fixed16", "BEB"]
    rows = []
    for N, G in ((20, 2.5), (50, 2.0), (50, 2.5), (5, 2.0), (10, 1.2)):
        vals = [run(s, N, G, seeds=(1, 2, 3, 4, 5))[0] for s in
                ("QTable", "PureRand", "Fixed16", "BEB")]
        table(heads, [("N=%d, G=%.1f" % (N, G), vals)])
        rows.append([N, G] + ["%.4f" % v for v in vals])
    save_csv("ab_random.csv", ["N", "G", "QTable", "PureRand", "Fixed16", "BEB"], rows)


# ---------------- 5. 探索红利 ----------------

def exp_greedy():
    """把 ε 按死成 0，看"探索红利"这条论断还成立不成立。"""
    print("\n=== 探索红利：带 ε-greedy vs 纯贪心 ===")
    tag = "QGreedyOnly"

    def greedy(seed=None):
        return QLearningBackoff(epsilon=0.0, epsilon_min=0.0, seed=seed)

    STRATEGIES[tag] = greedy
    try:
        print("%-14s %10s %10s %10s" % ("场景", "带探索", "纯贪心", "差"))
        rows = []
        for N, G in ((20, 2.5), (50, 2.0), (50, 2.5), (20, 2.0)):
            a = run("QTable", N, G, seeds=(1, 2, 3, 4, 5))[0]
            b = run(tag, N, G, seeds=(1, 2, 3, 4, 5))[0]
            print("N=%-3d G=%-4.1f %10.4f %10.4f %+10.4f" % (N, G, a, b, b - a))
            rows.append([N, G, "%.4f" % a, "%.4f" % b])
        save_csv("ab_greedy.csv", ["N", "G", "with_explore", "greedy_only"], rows)
    finally:
        del STRATEGIES[tag]


# ---------------- 6. Q 表内部 ----------------

def exp_qtable():
    """看清 Q 表学到了什么：多少格子被访问过，值有多分散。"""
    print("\n=== Q 表内部结构 ===")
    for N, G in ((50, 2.5), (5, 2.0)):
        sm = Simulation(n_stations=N, offered_load=G, strategy="QTable",
                        seed=1, n_frames_target=25000, warmup_frames=5000)
        sm.run()
        Q = sm.stations[0].Q
        print("N=%d G=%.1f（取 0 号站的表）" % (N, G))
        maxs, spreads, argmaxes = [], [], Counter()
        for i in range(len(Q)):
            for p in range(len(Q[i])):
                row = Q[i][p]
                if max(row) == 0.0 and min(row) == 0.0:
                    continue
                maxs.append(max(row))
                spreads.append(max(row) - min(row))
                argmaxes[max(range(len(row)), key=lambda k: row[k])] += 1
        print("  非空格子 %d / 56" % len(maxs))
        if maxs:
            print("  格内最大 Q：min=%.3f mean=%.3f max=%.3f" %
                  (min(maxs), sum(maxs) / len(maxs), max(maxs)))
            print("  格内极差：mean=%.3f max=%.3f" %
                  (sum(spreads) / len(spreads), max(spreads)))
            print("  各格 argmax 落在：" +
                  ", ".join("2^%d×%d" % (a, c) for a, c in sorted(argmaxes.items())))
        print()


# ---------------- 7. 表3 的 S/D 双列（同源数据） ----------------

def exp_table3():
    """报告表3 用的六场景 S/D 双列，S 和 D 都取同样 5 个种子。

    表3 最早是 S 来自 compare7.csv（5 种子）、D 来自 s_vs_drop.csv（3 种子），
    题注却写「5 种子均值」，口径对不上。这个任务把两列一次跑完落盘。
    """
    print("\n=== 表3 数据：六场景 × 七策略 × 5 种子（S 与 D 同源） ===")
    print("%-12s %-6s %-6s %10s %10s" % ("策略", "N", "G", "S", "D"))
    scen = ((5, 2.0), (10, 2.5), (20, 2.0), (20, 2.5), (50, 2.0), (50, 2.5))
    strats = ("BEB", "AdaptiveV2", "QTable", "MLP", "Fixed4", "Fixed8", "Fixed16")
    rows = []
    for N, G in scen:
        for s in strats:
            S, D, _ = run(s, N, G, seeds=(1, 2, 3, 4, 5))
            print("%-12s %-6d %-6.1f %10.4f %10.4f" % (s, N, G, S, D))
            rows.append([s, N, G, "%.4f" % S, "%.4f" % D])
    save_csv("table3.csv", ["strategy", "N", "G", "utilization", "drop_rate"], rows)


TASKS = {
    "fixed": exp_fixed,
    "drop": exp_drop,
    "window": exp_window,
    "random": exp_random,
    "greedy": exp_greedy,
    "qtable": exp_qtable,
    "table3": exp_table3,
}

if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else "all"
    if want == "all":
        for k in ("table3", "window", "random", "greedy", "fixed", "drop", "qtable"):
            TASKS[k]()
    elif want in TASKS:
        TASKS[want]()
    else:
        print("可用的实验：", ", ".join(TASKS), "或 all")

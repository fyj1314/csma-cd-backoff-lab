# -*- coding: utf-8 -*-
"""所有画图都在这里，三种图各一个函数。

    python plots.py curves      # 图1：四面板 S-G 曲线（读 sweep_results.csv）
    python plots.py collision   # 图2、图4：冲突率关系（读 sweep_results.csv）
    python plots.py tradeoff    # 图3：利用率-丢帧率权衡（现跑仿真，慢一些）
    python plots.py all

curves / collision 是后处理，只读 CSV；tradeoff 要现场扫 7 个策略×5 个负载×2 个站点数，
因为 sweep_results.csv 里只有三个主策略。图片统一存 results/。
"""
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(__file__)
CSV_IN = os.path.join(HERE, "results", "sweep_results.csv")
WEIGHTS = os.path.join(HERE, "results", "mlp_weights.json")

MAIN = ("BEB", "AdaptiveV2", "QTable")
COLORS = {"BEB": "tab:blue", "AdaptiveV2": "tab:orange", "QTable": "tab:green"}
MARKERS = {"BEB": "o", "AdaptiveV2": "s", "QTable": "^"}
STYLES = (("BEB", "o-"), ("AdaptiveV2", "s--"), ("QTable", "^:"))


def load_rows():
    with open(CSV_IN, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------- 图1：S-G 曲线 ----------------

def plot_curves():
    # data[(策略, N)] = ([G...], [S...])
    data = defaultdict(lambda: ([], []))
    for row in load_rows():
        key = (row["strategy"], int(row["N"]))
        data[key][0].append(float(row["G"]))
        data[key][1].append(float(row["utilization"]))

    n_list = sorted({n for _, n in data})
    fig, axes = plt.subplots(1, len(n_list), figsize=(4.2 * len(n_list), 3.8),
                             sharey=True)
    for ax, N in zip(axes, n_list):
        for strat, style in STYLES:
            gs, ss = data.get((strat, N), ([], []))
            if gs:
                ax.plot(gs, ss, style, ms=3.5, label=strat)
        ax.axline((0, 0), slope=1, color="gray", lw=0.8, ls=":", label="S=G")
        ax.set_title(f"N = {N} 站")
        ax.set_xlabel("总负载 G（归一化）")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("信道利用率 S")
    fig.suptitle("CSMA/CD：教材BEB vs 自适应V2(倍增+快衰减) vs Q-table在线学习退避")
    fig.tight_layout()
    out = os.path.join(HERE, "results", "s_g_curves.png")
    fig.savefig(out, dpi=200)
    print("saved:", out)


# ---------------- 图2、图4：冲突率关系 ----------------

def plot_collision():
    rows = load_rows()

    # 散点：全部 N/G 组合下 S 与冲突率的关系
    fig1, ax = plt.subplots(figsize=(7.2, 5.4))
    for strat in MAIN:
        sel = [r for r in rows if r["strategy"] == strat]
        xs = [float(r["coll_per_frame"]) for r in sel]
        ys = [float(r["utilization"]) for r in sel]
        ax.scatter(xs, ys, s=14, alpha=0.6, c=COLORS[strat], label=strat)
    ax.set_xlabel("每成功帧冲突次数（冲突率代理）")
    ax.set_ylabel("信道利用率 S")
    ax.set_title("信道利用率与冲突率的关系（全部 N/G 组合，5 种子均值）")
    ax.grid(alpha=0.3)
    ax.legend()
    fig1.tight_layout()
    out1 = os.path.join(HERE, "results", "s_vs_collision.png")
    fig1.savefig(out1, dpi=200)
    print("saved:", out1)

    # 双轴：固定 N=20，S 与冲突率随 G 此消彼长
    fig2, ax1 = plt.subplots(figsize=(7.2, 5.4))
    ax2 = ax1.twinx()
    for strat in MAIN:
        sel = sorted((r for r in rows if r["strategy"] == strat and r["N"] == "20"),
                     key=lambda r: float(r["G"]))
        gs = [float(r["G"]) for r in sel]
        ss = [float(r["utilization"]) for r in sel]
        cs = [float(r["coll_per_frame"]) for r in sel]
        ax1.plot(gs, ss, "-", c=COLORS[strat], marker=MARKERS[strat], ms=4,
                 label=f"{strat} S")
        ax2.plot(gs, cs, "--", c=COLORS[strat], alpha=0.55, label=f"{strat} 冲突/帧")
    ax1.set_xlabel("总负载 G（归一化）")
    ax1.set_ylabel("信道利用率 S")
    ax2.set_ylabel("每成功帧冲突次数", alpha=0.7)
    ax1.set_title("N=20：利用率（实线）与冲突率（虚线）随负载的变化")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
    ax1.grid(alpha=0.3)
    fig2.tight_layout()
    out2 = os.path.join(HERE, "results", "s_coll_vs_G_N20.png")
    fig2.savefig(out2, dpi=200)
    print("saved:", out2)


# ---------------- 图3：利用率 vs 丢帧率 ----------------

def plot_tradeoff():
    """这张图比单纯比 S 诚实：只看 S 会被"靠丢帧刷高利用率"的策略骗到。"""
    import mlp_strategy  # noqa: F401  注册 MLP
    from sim import Simulation
    from strategies import BackoffStrategy, STRATEGIES

    def make_fixed(a):
        class Fixed(BackoffStrategy):
            name = "Fixed%d" % (2 ** a)

            def __init__(self, max_retries=16, seed=None):
                super().__init__(max_retries, max_backoff_exp=10, seed=seed)

            def pick_backoff_slots(self):
                return self.rng.randrange(2 ** a)
        return Fixed

    for _a in (2, 3, 4):
        STRATEGIES["Fixed%d" % (2 ** _a)] = make_fixed(_a)

    strats = ["BEB", "AdaptiveV2", "QTable", "MLP", "Fixed4", "Fixed8", "Fixed16"]
    style = {
        "BEB": ("#1f77b4", "o", "-"),
        "AdaptiveV2": ("#ff7f0e", "s", "-"),
        "QTable": ("#2ca02c", "^", "-"),
        "MLP": ("#d62728", "D", "-"),
        "Fixed4": ("#9467bd", ".", "--"),
        "Fixed8": ("#8c564b", ".", "--"),
        "Fixed16": ("#7f7f7f", ".", "--"),
    }
    gs_all = (0.5, 1.0, 1.5, 2.0, 2.5)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    rows = []
    for ax, N in zip(axes, (20, 50)):
        table = {s: [] for s in strats}
        for G in gs_all:
            for s in strats:
                kw = {"weights_path": WEIGHTS} if s == "MLP" else {}
                us, ds = [], []
                for sd in (1, 2, 3, 4, 5):
                    r = Simulation(n_stations=N, offered_load=G, strategy=s,
                                   strategy_kwargs=kw, seed=sd,
                                   n_frames_target=25000,
                                   warmup_frames=5000 if s == "QTable" else 0).run()
                    us.append(r["utilization"])
                    ds.append(r["drop_rate"])
                table[s].append((sum(ds) / len(ds), sum(us) / len(us), G))
        for s in strats:
            xs = [p[0] * 100 for p in table[s]]
            ys = [p[1] for p in table[s]]
            c, m, ls = style[s]
            ax.plot(xs, ys, ls, color=c, marker=m, ms=4, lw=1.2, label=s)
            for x, y, G in zip(xs, ys, gs_all):
                rows.append([s, N, G, round(y, 4), round(x / 100, 4)])
        ax.set_title("N = %d 站" % N)
        ax.set_xlabel("丢帧率（%）")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
    axes[0].set_ylabel("信道利用率 S")
    fig.suptitle("利用率-丢帧率权衡：左上角才是可部署区（S 高且丢帧少）")
    fig.tight_layout()
    png = os.path.join(HERE, "results", "s_vs_drop.png")
    fig.savefig(png, dpi=200)
    print("saved:", png)

    out = os.path.join(HERE, "results", "s_vs_drop.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "N", "G", "utilization", "drop_rate"])
        w.writerows(rows)
    print("saved:", out)


TASKS = {"curves": plot_curves, "collision": plot_collision,
         "tradeoff": plot_tradeoff}

if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else "all"
    if want == "all":
        for k in ("curves", "collision", "tradeoff"):
            TASKS[k]()
    elif want in TASKS:
        TASKS[want]()
    else:
        print("可用：", ", ".join(TASKS), "或 all")

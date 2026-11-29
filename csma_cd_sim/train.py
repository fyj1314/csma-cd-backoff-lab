# -*- coding: utf-8 -*-
"""方案 B（神经网络退避）的三条路线，都在这个文件里。

    python train.py oracle     # 路线一（终稿）：状态网格 + 反事实标注 → 4-16-11 网络
    python train.py distill    # 路线二：按 (N,G) 场景蒸馏 QTable 专家头（28 个头）
    python train.py legacy     # 路线三：早期的单网络 + 上下文特征（失败版，留作反面对比）

路线一为什么站得住：标签不是从别的策略身上学来的，而是直接对一个可解释的
代价模型求最优——代价里含"撞车概率"和"空转等待"两项，冲突一次约等于
浪费 47 个时隙，据此扫描 11 档窗口取 argmin。网络只是把这个查表过程
拟合下来。

路线二栽了三次（报告 4.2 有记）：
  1. 用解析 oracle 标签只有 {3,4,5} 三档，策略被压平；
  2. 全局 Q 表蒸馏，同一站内状态在不同 (N,G) 下标签互相矛盾，学生退化成常数；
  3. 把 (N,G) 塞进输入的单网络，6 维特征分不开 28 个场景的阶梯决策面。
终版改成"每场景一个专家头 + 推理时按 (N,G) 挑最近邻"，本质是按网络画像
分发专用模型。
"""
import csv
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))

from sim import Simulation
from qtable_strategy import N_ACTIONS
import mlp_strategy  # 副作用：把 MLP 注册进策略表（评估阶段要用）
from mlp_strategy import build_features, train_mlp

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "results")
WEIGHTS = os.path.join(RESULTS, "mlp_weights.json")
WEIGHTS_LEGACY = os.path.join(RESULTS, "mlp_weights_distilled.json")
EXPERTS_DIR = os.path.join(RESULTS, "mlp_experts")

EVAL_GS = (0.5, 1.0, 1.2, 1.5, 2.0, 2.5)
EVAL_NS = (5, 10, 20, 50)
SCENARIOS = [(N, G) for N in EVAL_NS
             for G in (0.3, 0.7, 1.0, 1.2, 1.5, 2.0, 2.5)]


def eval_mlp(weights_path, label, out_csv=None):
    """把训练好的权重接进仿真，按统一的场景网格评估。"""
    rows = []
    for N in EVAL_NS:
        for G in EVAL_GS:
            utils = []
            for sd in (1, 2, 3, 4, 5):
                r = Simulation(n_stations=N, offered_load=G, strategy="MLP",
                               strategy_kwargs={"weights_path": weights_path},
                               seed=sd, n_frames_target=25000).run()
                utils.append(r["utilization"])
            m = sum(utils) / len(utils)
            rows.append((N, G, m))
            print(f"{label} N={N:<3} G={G:<4} S={m:.4f}")
    if out_csv:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["N", "G", "utilization"])
            w.writerows(rows)
        print("  CSV 已存", out_csv)
    return rows


# ================= 路线一：解析 oracle 标注 =================

def collect_states():
    """状态空间网格采样：冲突次数 0..6 × 冲突率 0~1 步长 0.05 × 窗口 7 档。

    窗口只取 1,2,4,...,64——策略里的窗口总是 2 的幂，取别的值没意义。
    特征统一走 build_features，保证训练和在线推理同一口径（这一点早期
    搞错过：训练时第 3 维是窗口、推理时是冲突率分桶，网络白白学了一半噪声）。
    """
    feats = []
    for i in range(7):
        for pi in range(21):
            for w in (1, 2, 4, 8, 16, 32, 64):
                feats.append(build_features(i, pi * 0.05, w))
    return feats


def oracle_label(x):
    """反事实扫描 11 档窗口的期望代价，返回最优动作 a。

    risk(a) = 1 - (1 - 1/2^a)^m  —— 窗口越大，和 m 个竞争站撞同一时隙的概率越低
    idle(a) = (2^a - 1)/2        —— 窗口越大，平均要白等越久
    冲突一次约浪费 47 个时隙；i 大说明当前窗口不够用，给大窗口减税。
    """
    i_n, p, _, _ = x
    m = max(0.3, p * 10.0)
    best_a, best_cost = 0, float("inf")
    for a in range(11):
        w = 2 ** a
        risk = 1.0 - (1.0 - 1.0 / w) ** m
        idle = (w - 1) / 2.0
        cost = 47.0 * risk + idle - 0.5 * i_n * a
        if cost < best_cost:
            best_cost, best_a = cost, a
    return best_a


def cmd_oracle():
    print("[1/4] 状态空间网格采样 ...")
    feats = collect_states()
    print(f"  共 {len(feats)} 条状态")

    print("[2/4] 反事实 oracle 标注 ...")
    dataset = [(x, oracle_label(x)) for x in feats]
    print("  标签分布:", dict(sorted(Counter(a for _, a in dataset).items())))

    print("[3/4] 训练 MLP (4-16-11) ...")
    W1, b1, W2, b2 = train_mlp(dataset, epochs=60, lr=0.05)
    os.makedirs(RESULTS, exist_ok=True)
    with open(WEIGHTS, "w", encoding="utf-8") as f:
        json.dump({"W1": W1, "b1": b1, "W2": W2, "b2": b2}, f)
    print(f"  权重已存 {WEIGHTS}")

    print("[4/4] 接入仿真评估 ...")
    eval_mlp(WEIGHTS, "MLP", os.path.join(RESULTS, "mlp_eval.csv"))


# ================= 路线二：按场景蒸馏专家头 =================

T_TEACHER = 1.0


def teacher_dist(q_row):
    """教师软标签：把一行 Q 值变成概率分布。

    用软标签而不是 argmax，学生学的是"各档位的相对优劣"，推理时按
    softmax 采样还能保住一点随机化收益。
    """
    mx = max(q_row)
    exps = [math.exp((v - mx) / T_TEACHER) for v in q_row]
    s = sum(exps)
    return [e / s for e in exps]


def train_distill(dataset, epochs=80, lr=0.05, hidden=8, seed=0):
    """拟合教师软标签分布：输出过 softmax 后与 target 做 MSE。

    dataset: [(x: 4 维特征, target: 11 维概率分布), ...]
    """
    rng = random.Random(seed)
    W1 = [[rng.uniform(-0.5, 0.5) for _ in range(hidden)] for _ in range(4)]
    b1 = [0.0] * hidden
    W2 = [[rng.uniform(-0.5, 0.5) for _ in range(N_ACTIONS)] for _ in range(hidden)]
    b2 = [0.0] * N_ACTIONS

    for ep in range(epochs):
        rng.shuffle(dataset)
        total = 0.0
        for x, target in dataset:
            z1 = [b1[j] + sum(W1[i][j] * x[i] for i in range(4))
                  for j in range(hidden)]
            h = [max(0.0, v) for v in z1]
            out = [b2[k] + sum(W2[j][k] * h[j] for j in range(hidden))
                   for k in range(N_ACTIONS)]
            mx = max(out)
            exps = [math.exp(v - mx) for v in out]
            s = sum(exps)
            probs = [e / s for e in exps]
            total += sum((probs[k] - target[k]) ** 2 for k in range(N_ACTIONS))
            d_probs = [2.0 * (probs[k] - target[k]) for k in range(N_ACTIONS)]
            # softmax 反传：d_out[k] = p[k] * (dp[k] - Σ dp·p)
            dot = sum(d_probs[k] * probs[k] for k in range(N_ACTIONS))
            d_out = [probs[k] * (d_probs[k] - dot) for k in range(N_ACTIONS)]
            d_W2 = [[d_out[k] * h[j] for k in range(N_ACTIONS)]
                    for j in range(hidden)]
            d_h = [sum(W2[j][k] * d_out[k] for k in range(N_ACTIONS))
                   for j in range(hidden)]
            d_z1 = [d_h[j] if z1[j] > 0 else 0.0 for j in range(hidden)]
            d_W1 = [[d_z1[j] * x[i] for j in range(hidden)] for i in range(4)]
            for i in range(4):
                for j in range(hidden):
                    W1[i][j] -= lr * d_W1[i][j]
            for j in range(hidden):
                b1[j] -= lr * d_z1[j]
            for j in range(hidden):
                for k in range(N_ACTIONS):
                    W2[j][k] -= lr * d_W2[j][k]
            for k in range(N_ACTIONS):
                b2[k] -= lr * d_out[k]
        if (ep + 1) % 60 == 0:
            print(f"    epoch {ep + 1} distill-loss={total / len(dataset):.5f}")
    return W1, b1, W2, b2


def cmd_distill_train():
    os.makedirs(EXPERTS_DIR, exist_ok=True)
    index = {}
    for N, G in SCENARIOS:
        # 软标签按 (i,p) 格去重再训练。不去重的全量版本曾让
        # 28 场景 × 数万条 × 80 epoch 的纯 Python SGD 跑了 40 多分钟。
        acc = defaultdict(list)
        for sd in (1, 2, 3):
            sm = Simulation(n_stations=N, offered_load=G, strategy="QTable",
                            seed=sd, n_frames_target=12000, warmup_frames=2000)
            for st in sm.stations:
                orig = st.pick_backoff_slots

                def hook(st=st, orig=orig):
                    i, p = st._state()
                    acc[(i, p)].append(list(st.Q[i][p]))
                    return orig()

                st.pick_backoff_slots = hook
            sm.run()

        data = []
        for (i, p), qlist in acc.items():
            qmean = [sum(q[k] for q in qlist) / len(qlist)
                     for k in range(N_ACTIONS)]
            # 特征必须和在线推理同一口径。这里把分桶索引还原成冲突率中点，
            # 窗口取该状态的贪心动作，拼出一致的 4 维输入。
            p_mid = (p + 0.5) / 8.0
            a_greedy = max(range(N_ACTIONS), key=lambda k: qmean[k])
            x = build_features(i, p_mid, 2 ** a_greedy)
            data.append((x, teacher_dist(qmean)))
        if not data:
            continue
        W1, b1, W2, b2 = train_distill(data, epochs=300, lr=0.08, hidden=8)
        fname = f"expert_N{N}_G{G:.1f}.json"
        with open(os.path.join(EXPERTS_DIR, fname), "w", encoding="utf-8") as f:
            json.dump({"W1": W1, "b1": b1, "W2": W2, "b2": b2}, f)
        index[f"{N},{G:.1f}"] = fname
        print(f"  expert N={N} G={G}: {len(data)} states -> {fname}")

    with open(os.path.join(EXPERTS_DIR, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    print("index saved")


def cmd_distill_eval():
    """按 (N,G) 挑最近邻专家头评估。"""
    with open(os.path.join(EXPERTS_DIR, "index.json"), encoding="utf-8") as f:
        index = json.load(f)
    keys = [tuple(map(float, k.split(","))) for k in index]

    def nearest(N, G):
        k = min(keys, key=lambda k: (k[0] - N) ** 2 + (k[1] - G) ** 2)
        return k[0], k[1], f"{k[0]:g},{k[1]:.1f}"

    print("[eval] 按最近邻专家头评估：")
    rows = []
    for N in EVAL_NS:
        for G in EVAL_GS:
            ek, ep, ekey = nearest(N, G)
            wpath = os.path.join(EXPERTS_DIR, index[ekey])
            utils = []
            for sd in (1, 2, 3, 4, 5):
                r = Simulation(n_stations=N, offered_load=G, strategy="MLP",
                               strategy_kwargs={"weights_path": wpath},
                               seed=sd, n_frames_target=25000).run()
                utils.append(r["utilization"])
            m = sum(utils) / len(utils)
            rows.append((N, G, ek, ep, m))
            print(f"  N={N:<3} G={G:<4} expert(N={ek:g},G={ep:g})  S={m:.4f}")
    with open(os.path.join(RESULTS, "expert_eval.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["N", "G", "expert_N", "expert_G", "utilization"])
        w.writerows(rows)


# ================= 路线三：早期单网络（失败版） =================

def cmd_legacy():
    """把上下文 (N,G) 也塞进特征，想让一个网络覆盖所有场景——没成。

    6 维输入撑不起 28 个场景的阶梯决策面：同一站内状态在不同负载下最优
    动作不同，标签自相矛盾，最后学成常数（S≈0.70）。留着做反面对比。
    特征：x = [i/6, p_bucket/7, N/50, G/2.5, last_a/10, p_raw]
    """
    print("[1/3] 采集：跑 QTable 收集 (状态+上下文, 贪心动作) ...")
    dataset = []
    for N in EVAL_NS:
        for G in (0.3, 0.7, 1.0, 1.2, 1.5, 2.0, 2.5):
            for sd in (1, 2, 3):
                sm = Simulation(n_stations=N, offered_load=G, strategy="QTable",
                                seed=sd, n_frames_target=12000, warmup_frames=2000)
                for st in sm.stations:
                    orig = st.pick_backoff_slots
                    last = {"a": 0}

                    def hook(st=st, orig=orig, last=last, N=N, G=G):
                        i, p = st._state()
                        q = st.Q[i][p]
                        a = max(range(N_ACTIONS), key=lambda k: q[k])
                        x = [i / 6.0, p / 7.0, N / 50.0, G / 2.5,
                             last["a"] / 10.0, st.recent_collision_rate()]
                        dataset.append((x, a))
                        last["a"] = a
                        return orig()

                    st.pick_backoff_slots = hook
                sm.run()

    uniq = {}
    for x, a in dataset:
        uniq[tuple(x)] = a
    data = [(list(k), v) for k, v in uniq.items()]
    print(f"  唯一特征向量 {len(data)} 条")
    print("  动作分布:", dict(sorted(Counter(a for _, a in data).items())))

    print("[2/3] 训练学生 MLP (4-16-11) ...")
    W1, b1, W2, b2 = train_mlp(data, epochs=200, lr=0.03, hidden=16)
    with open(WEIGHTS_LEGACY, "w", encoding="utf-8") as f:
        json.dump({"W1": W1, "b1": b1, "W2": W2, "b2": b2}, f)
    print(f"  权重已存 {WEIGHTS_LEGACY}")

    print("[3/3] 学生评估 ...")
    eval_mlp(WEIGHTS_LEGACY, "MLP-legacy")


TASKS = {"oracle": cmd_oracle,
          "distill": cmd_distill_train, "distill-eval": cmd_distill_eval,
          "legacy": cmd_legacy}

if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else "oracle"
    if want in TASKS:
        TASKS[want]()
    else:
        print("可用：", ", ".join(TASKS))

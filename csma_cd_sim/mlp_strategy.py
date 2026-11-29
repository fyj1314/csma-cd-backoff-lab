# -*- coding: utf-8 -*-
"""MLP 退避策略（方案 B）：离线训练的小神经网络在线查窗口档位。

和方案 A（QTable，在线学习）互补：MLP 提前离线练好，上线零学习期、
零探索成本。网络是 4-16-11 前馈：输入 4 维状态特征，隐层 16 个
ReLU 神经元，输出 11 个动作档位，全表约 500 参数，前向一次几十次
乘加，纯 Python 无框架。

特征（与 QTable 同口径，方便对比）：
  x = [min(collisions,6)/6, 滑动冲突率, 冲突率分桶/7, 当前窗口/64]

推理时按 softmax(q/T) 采样动作而不是取 argmax——保留随机化红利
（纯贪心实测比带探索低 1~2%，因为随机的小窗口选择能填补信道空窗），
T=0.3 已实测优于 T=0.5。
"""
import json
import math
import random

from strategies import BackoffStrategy, STRATEGIES

N_ACTIONS = 11


def build_features(collisions, p, window):
    """把 (冲突次数, 滑动冲突率, 当前窗口) 拼成网络输入的 4 维特征。

    训练和在线推理都走这一个函数——之前两边各写一份，顺序和取值范围
    都对不上（训练喂 [i, p, w/64, 0] 且 w 只到 8，推理喂
    [i, p, p档, w/64] 而 w 最大能到 1024），网络实际只学到前两维，
    后两维纯属噪声。窗口按 64 截断归一，因为 64 时隙以上再大也没意义。
    """
    return [
        min(collisions, 6) / 6.0,
        p,
        min(int(p * 8), 7) / 7.0,
        min(window, 64) / 64.0,
    ]


def mlp_forward(x, W1, b1, W2, b2):
    """4-16-11 前向，返回 11 个动作档位的输出值。"""
    h = [0.0] * len(b1)
    for j in range(len(b1)):
        s = b1[j]
        for i in range(len(x)):
            s += W1[i][j] * x[i]
        h[j] = max(s, 0.0)
    out = list(b2)
    for k in range(len(out)):
        for j in range(len(h)):
            out[k] += W2[j][k] * h[j]
    return out


def mlp_argmax(x, W1, b1, W2, b2):
    q = mlp_forward(x, W1, b1, W2, b2)
    return max(range(len(q)), key=lambda k: q[k])


class MLPBackoff(BackoffStrategy):
    name = "MLP"

    def __init__(self, weights_path=None, max_retries=16, seed=None):
        super().__init__(max_retries, max_backoff_exp=10, seed=seed)
        self.window = 1
        self.W1 = [[0.0] * 16 for _ in range(4)]
        self.b1 = [0.0] * 16
        self.W2 = [[0.0] * N_ACTIONS for _ in range(16)]
        self.b2 = [0.0] * N_ACTIONS
        if weights_path:
            self.load_weights(weights_path)

    def reset(self):
        super().reset()
        self.window = 1

    def _features(self):
        return build_features(self.collisions, self.recent_collision_rate(),
                              self.window)

    def pick_backoff_slots(self):
        q = mlp_forward(self._features(), self.W1, self.b1, self.W2, self.b2)
        # softmax(q/T) 采样（数值稳定：先减最大值）
        T = 0.3
        mx = max(q)
        exps = [math.exp((v - mx) / T) for v in q]
        tot = sum(exps)
        u = self.rng.random() * tot
        acc = 0.0
        a = N_ACTIONS - 1
        for k, e in enumerate(exps):
            acc += e
            if u <= acc:
                a = k
                break
        self.window = 2 ** a
        return self.rng.randrange(self.window)

    def on_collision(self):
        self.collisions += 1
        self.window = min(self.window * 2, 64)

    def on_success(self):
        self.collisions = 0

    def load_weights(self, path):
        with open(path, encoding="utf-8") as f:
            w = json.load(f)
        self.W1 = w["W1"]
        self.b1 = w["b1"]
        self.W2 = w["W2"]
        self.b2 = w["b2"]

    def save_weights(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"W1": self.W1, "b1": self.b1,
                       "W2": self.W2, "b2": self.b2}, f)


def train_mlp(dataset, epochs=60, lr=0.05, seed=0, hidden=16):
    """监督训练：dataset 是 [(x, label_a), ...]，MSE 拟合 one-hot 目标。

    纯 Python 手写反向传播，SGD 逐样本更新。
    """
    rng = random.Random(seed)
    W1 = [[rng.uniform(-0.5, 0.5) for _ in range(hidden)] for _ in range(4)]
    b1 = [0.0] * hidden
    W2 = [[rng.uniform(-0.5, 0.5) for _ in range(N_ACTIONS)] for _ in range(hidden)]
    b2 = [0.0] * N_ACTIONS

    for ep in range(epochs):
        rng.shuffle(dataset)
        total_loss = 0.0
        for x, label in dataset:
            # 前向
            z1 = [b1[j] + sum(W1[i][j] * x[i] for i in range(4))
                  for j in range(hidden)]
            h = [max(0.0, v) for v in z1]
            out = [b2[k] + sum(W2[j][k] * h[j] for j in range(hidden))
                   for k in range(N_ACTIONS)]
            # one-hot 目标与 MSE
            y = [1.0 if k == label else 0.0 for k in range(N_ACTIONS)]
            d_out = [2.0 * (out[k] - y[k]) for k in range(N_ACTIONS)]
            total_loss += sum((out[k] - y[k]) ** 2 for k in range(N_ACTIONS))
            # 反向
            d_W2 = [[d_out[k] * h[j] for k in range(N_ACTIONS)] for j in range(hidden)]
            d_h = [sum(W2[j][k] * d_out[k] for k in range(N_ACTIONS))
                   for j in range(hidden)]
            d_z1 = [d_h[j] if z1[j] > 0 else 0.0 for j in range(hidden)]
            d_W1 = [[d_z1[j] * x[i] for j in range(hidden)] for i in range(4)]
            # SGD 更新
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
        if (ep + 1) % 10 == 0:
            print(f"  epoch {ep + 1:3d}  loss={total_loss / len(dataset):.4f}")
    return W1, b1, W2, b2


STRATEGIES[MLPBackoff.name] = MLPBackoff

# -*- coding: utf-8 -*-
"""Q-learning 在线学习退避（方案 A）。

每站一张小 Q 表，状态是 (冲突次数档位, 滑动冲突率档位)，动作是
退避窗口指数 a（窗口 = 2^a，时隙在窗口里均匀抽）。
- 状态：i 分 7 档（0..6+），p 分 8 档，共 56 格
- 动作：a ∈ 0..10，11 个
- 奖励：成功 +1，冲突 -1；连续 4 次冲突对刚用的动作再罚 1.0，
  加速逃离坏动作（乐观初始化曾把大家锁死在没验证过的大窗口上，
  290 万次冲突全丢帧，改成零初始化 + 加罚才收敛）
- 探索：ε-greedy，ε 从 0.15 衰减到 0.05

整表 7×8×11 ≈ 616 个数，约 2.5KB/站，决策一次查表 + 一次采样，
O(1)。Q 表可以直接打印，每格就是"该状态下选该窗口的历史平均收益"。
"""
from strategies import BackoffStrategy, STRATEGIES

N_I_BUCKETS = 7
N_P_BUCKETS = 8
N_ACTIONS = 11


def i_bucket(i):
    return min(i, N_I_BUCKETS - 1)


def p_bucket(p):
    return min(int(p * N_P_BUCKETS), N_P_BUCKETS - 1)


class QLearningBackoff(BackoffStrategy):
    name = "QTable"

    def __init__(self, max_retries=16, alpha=0.2,
                 epsilon=0.15, epsilon_min=0.05, epsilon_decay=0.9995,
                 seed=None):
        super().__init__(max_retries, max_backoff_exp=10, seed=seed)
        self.alpha = alpha
        self.epsilon = epsilon
        self.eps_min = epsilon_min
        self.eps_decay = epsilon_decay
        self.Q = [[[0.0] * N_ACTIONS for _ in range(N_P_BUCKETS)]
                  for _ in range(N_I_BUCKETS)]
        self.last_state = None
        self.last_action = None
        self.consec_bad = 0  # 本帧连续冲突计数

    def reset(self):
        super().reset()
        self.last_state = None
        self.last_action = None

    def _state(self):
        return (i_bucket(self.collisions), p_bucket(self.recent_collision_rate()))

    def _update(self, reward):
        if self.last_state is None:
            return
        i, p = self.last_state
        a = self.last_action
        self.Q[i][p][a] += self.alpha * (reward - self.Q[i][p][a])

    def pick_backoff_slots(self):
        s = self._state()
        if self.rng.random() < self.epsilon:
            a = self.rng.randrange(N_ACTIONS)
        else:
            q = self.Q[s[0]][s[1]]
            a = max(range(N_ACTIONS), key=lambda k: q[k])
        self.last_state = s
        self.last_action = a
        return self.rng.randrange(2 ** a)

    def on_collision(self):
        self.collisions += 1
        self._update(-1.0)
        self.consec_bad += 1
        if self.consec_bad >= 4 and self.last_state is not None:
            i, p = self.last_state
            self.Q[i][p][self.last_action] -= 1.0
            self.consec_bad = 0

    def on_success(self):
        self._update(+1.0)
        self.collisions = 0
        self.consec_bad = 0
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)


STRATEGIES[QLearningBackoff.name] = QLearningBackoff

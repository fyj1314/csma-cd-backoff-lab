# -*- coding: utf-8 -*-
"""CSMA/CD 离散事件仿真（对照谢希仁《计算机网络》第8版 §3.3.2）。

时间以比特为单位，事件队列驱动。信道是共享总线：
- 站 A 在 t0 开始发送，信号在 t0 + tau 到达其他所有站；
- 其他站侦听时只看得见"已经传到自己"的信号（start + tau <= t），
  这就是冲突的根源——侦听安静不代表信道没人；
- 两站开始发送的时刻差小于 tau 时必然冲突，双方在较晚者的
  开始时刻 + tau 处检测到冲突，中止发送并按退避算法重传；
- 第 i 次冲突后退避 r ∈ {0..2^min(i,10)-1} 个时隙，16 次仍冲突则丢帧。
"""
import heapq
import random

from strategies import STRATEGIES
import qtable_strategy  # 副作用：把 QTable 注册进 STRATEGIES


class Simulation:
    def __init__(self, n_stations=10, offered_load=0.5,
                 frame_tx_bits=12000, prop_time_bits=256,
                 seed=42, strategy="BEB", strategy_kwargs=None,
                 n_frames_target=20000, warmup_frames=0):
        # offered_load 是归一化总负载 G = N 站合计到达率 × frame_tx，
        # G<1 未饱和、G>1 过饱和；折算成每站泊松到达率如下。
        self.N = n_stations
        self.G = offered_load
        self.load = offered_load / n_stations / frame_tx_bits
        self.frame_tx = frame_tx_bits
        self.tau = prop_time_bits
        self.slot = 2 * prop_time_bits
        self.n_frames_target = n_frames_target
        self.warmup_frames = warmup_frames
        self.rng = random.Random(seed)
        self.strategy_name = strategy
        kw = strategy_kwargs or {}
        # 每站一条独立随机流，种子从仿真种子派生，这样同一 seed 跑几遍
        # 结果完全一样；早期让所有站共用一个模块级 random，跑两遍对不上。
        self.stations = [STRATEGIES[strategy](seed=f"{seed}:{s}", **kw)
                         for s in range(n_stations)]

        self.has_frame = [False] * self.N          # 各站是否有帧待发
        self.tx_start = [None] * self.N            # 各站正在发的帧的起始时刻
        self.backoff_until = [-1] * self.N         # 退避截止时刻
        # 信道上的信号堆，元素 (结束到达时刻, 开始时刻, 站号)
        self.signals = []
        # 待触发的冲突组：{检测时刻: 涉及的站集合}
        self.pending_collisions = {}

        self.stats = dict(arrivals=0, success=0, dropped=0, collisions=0)

    def _prune(self, t):
        # 把已经传播完的信号从堆里清掉
        while self.signals and self.signals[0][0] <= t:
            heapq.heappop(self.signals)

    def _channel_busy(self, t, me):
        # 站 me 在 t 侦听：他站信号已传到我（start + tau <= t）才算听得见
        self._prune(t)
        for _, start, st in self.signals:
            if st != me and start + self.tau <= t:
                return True
        return False

    def _next_free(self, t):
        # 信道对所有人空闲的最早时刻（最后一个信号到达完毕）
        self._prune(t)
        return min((end for end, _, _ in self.signals), default=t)

    def _start_tx(self, t, s, push):
        # 站 s 在 t 开始发送。刚开口 tau 内发过话的站会和自己撞上
        # ——他们的信号此刻还没传到我，侦听时是听不见的。
        self._prune(t)
        peers = [st for (_, start, st) in self.signals
                 if st != s and start > t - self.tau]
        self.tx_start[s] = t
        heapq.heappush(self.signals, (t + self.frame_tx + self.tau, t, s))
        push(t + self.frame_tx, "TX_END", s)
        if peers:
            det = t + self.tau  # 最晚开口者的信号此时已传到所有方
            group = self.pending_collisions.setdefault(det, set())
            group.add(s)
            group.update(peers)
            push(det, "COLLISION", s)

    def run(self):
        events = []
        seq = 0

        def push(t, kind, station):
            nonlocal seq
            heapq.heappush(events, (max(0, int(t)), seq, kind, station))
            seq += 1

        for s in range(self.N):
            push(self.rng.expovariate(self.load) + 1, "ARRIVE", s)

        while events and (self.stats["success"] + self.stats["dropped"]) < self.n_frames_target:
            t, _, kind, s = heapq.heappop(events)

            if kind == "ARRIVE":
                self.stats["arrivals"] += 1
                self.has_frame[s] = True
                push(t + 1, "SENSE", s)
                # 泊松到达：下一帧间隔服从指数分布
                push(t + max(1, self.rng.expovariate(self.load)), "ARRIVE", s)

            elif kind == "SENSE":
                if not self.has_frame[s] or self.tx_start[s] is not None:
                    continue
                if t < self.backoff_until[s]:
                    push(self.backoff_until[s], "SENSE", s)
                    continue
                if self._channel_busy(t, s):
                    # 1-坚持：信道一空就发
                    push(self._next_free(t) + 1, "SENSE", s)
                    continue
                self._start_tx(t, s, push)

            elif kind == "TX_END":
                # 时间对不上说明这帧已因冲突被中止，不是真的发完
                if self.tx_start[s] != t - self.frame_tx:
                    continue
                self.tx_start[s] = None
                self.has_frame[s] = False
                st = self.stations[s]
                st.on_success()
                st.observe("success")
                if self.stats.get("warmup_success", 0) < self.warmup_frames:
                    # 学习期：只计数，记下学习期结束的时刻，不计入统计
                    self.stats["warmup_success"] = self.stats.get("warmup_success", 0) + 1
                    self.stats["warmup_end_time"] = t + self.frame_tx
                else:
                    self.stats["success"] += 1

            elif kind == "COLLISION":
                group = self.pending_collisions.pop(t, None)
                if not group:
                    continue
                self.stats["collisions"] += 1
                for o in group:
                    if self.tx_start[o] is None:
                        continue
                    # 撤掉这些站的信号（发送中止，信号不再传播）
                    self.signals = [sig for sig in self.signals if sig[2] != o]
                    heapq.heapify(self.signals)
                    self.tx_start[o] = None
                    st = self.stations[o]
                    st.on_collision()
                    st.observe("collision")
                    if st.exhausted():
                        # 撞满 16 次，丢帧
                        self.stats["dropped"] += 1
                        self.has_frame[o] = False
                        st.on_success()
                        st.observe("success")
                    else:
                        r = st.pick_backoff_slots()
                        self.backoff_until[o] = t + r * self.slot
                        push(t + r * self.slot + 1, "SENSE", o)

        end_time = t if events else 0
        succ = self.stats["success"]
        warm_succ = self.stats.get("warmup_success", 0)
        # 评估期从学习期结束时刻起算（学习期没跑完就全程计入）
        if warm_succ and warm_succ >= self.warmup_frames:
            eval_start = self.stats.get("warmup_end_time", 0)
        else:
            eval_start = 0
        eval_time = max(1, end_time - eval_start)
        return {
            "strategy": self.strategy_name,
            "N": self.N,
            "offered_load_G": self.G,
            "arrival_frames": self.stats["arrivals"],
            "success_frames": succ,
            "collisions": self.stats["collisions"],
            "dropped": self.stats["dropped"],
            "utilization": succ * self.frame_tx / eval_time,
            "throughput_frames_per_1e6bt": succ / eval_time * 1e6,
            "drop_rate": self.stats["dropped"] / max(1, self.stats["arrivals"]),
            "collision_per_success": self.stats["collisions"] / max(1, succ + warm_succ),
        }


if __name__ == "__main__":
    for strat in ("BEB", "AdaptiveV2"):
        for G in (0.3, 0.7, 1.2, 2.0):
            r = Simulation(n_stations=10, offered_load=G, strategy=strat, seed=1).run()
            print(f"{strat:11s} G={G:<4} S={r['utilization']:.4f} "
                  f"coll/frame={r['collision_per_success']:.3f} "
                  f"drop={r['drop_rate']:.4f}")

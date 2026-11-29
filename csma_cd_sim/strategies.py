# -*- coding: utf-8 -*-
"""退避策略模块。

BackoffStrategy 是每个站自己持有的策略对象，只看得到本站的冲突历史
（真实以太网站点也没有全局视野）。BEB 是教材里的标准算法；Adaptive
系列、QTable、MLP（在各自文件里）是本课题加的 AI 增强，
统一走同一个接口：冲突后调 pick_backoff_slots() 拿退避时隙数。

随机数按站分流：每站一个 random.Random 实例，由仿真种子派生。
早期版本图省事直接调模块级 random.randint，所有站共用一个随机流，
跑两遍结果都不一样，报告里的数对不上。
"""
import random


class BackoffStrategy:
    name = "base"

    def __init__(self, max_retries=16, max_backoff_exp=10, seed=None):
        self.max_retries = max_retries          # 撞满这么多次就丢帧（教材：16）
        self.max_backoff_exp = max_backoff_exp  # 指数上限（教材：k = min(i, 10)）
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.collisions = 0   # 当前这帧已经撞了几次
        self.history = []     # 最近几次传输的结果，用来估滑动冲突率

    def pick_backoff_slots(self):
        """冲突后选退避多少时隙，子类实现。"""
        raise NotImplementedError

    def on_collision(self):
        self.collisions += 1

    def on_success(self):
        self.collisions = 0

    def exhausted(self):
        return self.collisions >= self.max_retries

    def observe(self, outcome):
        # 记一笔 'collision' 或 'success'，只留最近 32 次
        self.history.append(outcome)
        if len(self.history) > 32:
            self.history.pop(0)

    def recent_collision_rate(self):
        if not self.history:
            return 0.0
        return self.history.count("collision") / len(self.history)


class BEB(BackoffStrategy):
    """教材标准的二进制指数退避：第 i 次冲突后 k=min(i,10)，r 在 [0, 2^k-1] 里均匀抽。"""

    name = "BEB"

    def pick_backoff_slots(self):
        k = min(self.collisions, self.max_backoff_exp)
        return self.rng.randrange(2 ** k)


class AdaptiveBackoff(BackoffStrategy):
    """自适应退避 v1：在 BEB 窗口上抬下界。

    想法是重载时大家总抽到小 r、退避完立刻再撞，不如按本站滑动冲突率 p
    把可选窗口整体往上挪：p 低就还是 {0..2^k-1}（约等于 BEB），
    p 高就挪到 [alpha*p*2^k, 2^k-1] 错峰。
    实测过渡区反而不如 BEB——整体往后推只是把空窗拉长了，留着做对比。
    """

    name = "Adaptive"

    def __init__(self, max_retries=16, max_backoff_exp=10, alpha_max=0.5, seed=None):
        super().__init__(max_retries, max_backoff_exp, seed)
        self.alpha_max = alpha_max

    def pick_backoff_slots(self):
        k = min(self.collisions, self.max_backoff_exp)
        window = 2 ** k
        p = self.recent_collision_rate()
        low = int(round(self.alpha_max * p * window))
        high = max(window - 1 - low, 0)
        return low + self.rng.randrange(high + 1)


class AdaptiveBackoffV2(BackoffStrategy):
    """自适应退避 v2：窗口倍增 + 成功后快速衰减、不清零。

    v1 抬下界等于把所有站整体推迟，反而拉长空窗，所以 v2 换个思路：
    每站自己维护一个窗口 w，只有两条规则——
      1) 撞了，w 翻倍，封顶 2^max_backoff_exp；
      2) 成功了，w 除以 success_decay，但不清零。留着竞争强度的记忆，
         重载下就不会"成功→窗口归 1→立刻再撞"地来回振荡；
         轻载时几次成功也足够把 w 衰减回 1，不吃信道。

    success_decay=8、max_backoff_exp=6（上限 64）是 experiments.py tune 网格搜的：
    BEB 那个 2^10 的上限太大，重载时站均窗口远超实际需要，纯粹空转。
    """

    name = "AdaptiveV2"

    def __init__(self, max_retries=16, max_backoff_exp=6, success_decay=8, seed=None):
        super().__init__(max_retries, max_backoff_exp, seed)
        self.success_decay = success_decay

    def reset(self):
        super().reset()
        self.window = 1

    def pick_backoff_slots(self):
        return self.rng.randrange(self.window)

    def on_collision(self):
        self.collisions += 1
        self.window = min(self.window * 2, 2 ** self.max_backoff_exp)

    def on_success(self):
        self.collisions = 0
        self.window = max(self.window // self.success_decay, 1)


STRATEGIES = {cls.name: cls for cls in (BEB, AdaptiveBackoff, AdaptiveBackoffV2)}

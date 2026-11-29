# CSMA/CD 退避算法的 AI 优化探索

> 《网络技术综合实习》选题 11 · 方向六（协议实现与仿真）· 2026-2027 第一学期
> 23 计算机 1 班 · 第 1 组

对着谢希仁《计算机网络》第 8 版 §3.3.2~3.3.3，把 CSMA/CD 的二进制指数退避（BEB）
做成可测量的离散事件仿真，再在同一把尺子下比较三种 AI／自适应策略和两个零学习基线。

**不用读代码就能看懂做了什么：**

| 文件 | 是什么 |
|---|---|
| [index.html](index.html) | 单页项目展示（双击即开，离线可用）。6 节：概览 → 病灶 → 方法 → 结果 → 结论 → 复现与交付物 |
| [网络技术综合实习报告-选题11-CSMA-CD退避算法AI优化.docx](网络技术综合实习报告-选题11-CSMA-CD退避算法AI优化.docx) | 正式报告，18 页，含官方封面与评分表 |

---

## 一句话结论

**没有全场冠军。**

- **AdaptiveV2** 在少站／中载最稳，N=10 G=1.2 时 0.838 vs BEB 0.805（+4.2%）
- **Q 表**在多站重载最强，而且是唯一「高利用率 + 低丢帧」的策略：N=50 时利用率 0.896、
  丢帧 7.8%，同样利用率的固定窗口基线要丢 26.4%
- **BEB** 仍然是鲁棒基线，任何场景都不至于崩
- AI 的价值不是「总是赢」，而是在特定工况把 BEB 的天花板抬一点——**并且必须用正确的
  方式度量，否则很容易量出假收益**

## 三个不那么好看的发现（都写进报告了）

1. **随机化消融**：把 Q 表换成「不查表、纯随机撒窗口」，多站场景几乎追平（差 0.002~0.035）。
   说明一部分「AI 收益」来自动作空间设计，不是学习本身。
2. **只用利用率评价会系统性高估**：固定窗口在多场景 S 最高，代价是 24%~51% 的丢帧。
   所以最终口径是双指标（S 与 D 同时看）。
3. **蒸馏学生超不过教师**：28 个专家头把教师的 Q 表拟合到 loss 0.0002，仿真仍全面更低。
   教师的短板就是天花板。

## 目录

```
.
├── index.html             ← 项目可视化（给测评看这个，双击即开）
├── 网络技术综合实习报告-选题11-CSMA-CD退避算法AI优化.docx  ← 正式报告
├── tools/
│   └── make_showcase.py   ← 生成 index.html（主表数字从 results/*.csv 现读）
└── csma_cd_sim/
    ├── sim.py             仿真核心：事件队列 + 信道 τ 模型 + 统计口径
    ├── strategies.py      策略基类 + BEB + Adaptive(V1/V2)
    ├── qtable_strategy.py 方案 A：Q-learning 在线退避
    ├── mlp_strategy.py    方案 B：4-16-11 MLP（手写反向传播）
    ├── experiments.py     主扫描 scan / qtable / compare / tune
    ├── ablations.py       对照实验 table3 / window / random / drop / fixed / greedy
    ├── train.py           MLP 训练 oracle / distill / distill-eval / legacy
    ├── plots.py           四张图 curves / collision / tradeoff / all
    ├── check.py           数字核对 numbers / report
    ├── make_report.py     生成报告 DOCX
    ├── README.md          模块级说明（建模细节、参数表、两个易踩的坑）
    └── results/           所有 CSV 与 PNG，页面和报告里数字的唯一来源
```

## 怎么跑

只依赖 Python 标准库（画图另需 matplotlib）。

```bash
cd csma_cd_sim

# 冒烟：三种策略在三个负载点的对比，约 3 秒
python -c "from sim import Simulation as S; \
print([round(S(n_stations=10, offered_load=g, strategy=t, seed=1).run()['utilization'],4) \
for g in (0.3,1.2,2.0) for t in ('BEB','AdaptiveV2','QTable')])"

python experiments.py scan       # 主扫描：3 策略 × 4 站点 × 25 负载 × 5 种子
python experiments.py compare    # 八策略同台对照 → results/compare7.csv
python ablations.py all          # 七组对照实验（含表3 的 S/D 同源数据），结果落 results/*.csv
python train.py oracle           # 训练解析版 MLP
python plots.py all              # 重出四张图
python check.py report           # 核对报告表 2/3/4/5/6 与 CSV，不符项必须为 0
```

重新生成展示页：

```bash
python tools/make_showcase.py    # 读 results/*.csv 与四张 PNG，输出 index.html
```

所有结果种子固定（`SEEDS = 1…5`），**每站一条独立随机流**（种子由 `f"{seed}:{站号}"`
派生），同一份代码跑两遍数字完全一致。

## 建模要点

时间以比特为单位，事件队列驱动。信道是共享总线，只有三条规则：

1. 站 A 在 t₀ 开口，信号要 t₀+τ 才传到别的站；
2. 别的站在 t 侦听，只听得见「已经传到自己」的信号（`start + τ ≤ t`）——
   **侦听安静不等于信道没人**；
3. 两站开口时刻差不到 τ 必然撞车，双方在较晚者的 `t+τ` 处检测到冲突，中止并退避。

这是整个仿真的建模灵魂，写在 `sim.py` 的 `_channel_busy()` 里。早期版本忽略 τ，
算出的利用率一度超过 1。

利用率口径：`S = 成功帧数 × 帧长 / 评估期时长`，评估期从学习期结束的那一帧传完的时刻
起算（不是按帧数硬扣，那样会算虚高）。

## 局限（主动交代）

1. Q 表状态里没有站点数信息，少站场景落后 BEB 7~14 个百分点，本轮未修；
2. MLP 的训练标签来自自建的反事实代价模型，不是真实最优，存在建模偏差；
3. 只做单冲突域、理想信道（无噪声误码），16 次丢帧阈值按教材取；
4. 未接真实硬件或 NS-3 交叉验证，结论限于本仿真器口径内。

---

23 计算机 1 班 第 1 组：方煜炯 202325310102（架构设计、原理复现）·
赖远杰 202325310104（数据生成、策略调优）· 黄浩然 202325310103（系统实现、对比测试）

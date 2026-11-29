# CSMA/CD 退避算法仿真与 AI 优化

《网络技术综合实习》选题 11。对着谢希仁《计算机网络》第 8 版 §3.3.2~3.3.3 做
CSMA/CD 的离散事件仿真，先复现教材的二进制指数退避（BEB），再在上面加几个
AI / 自适应策略做对比。

整个工程只有 10 个 py 文件：4 个是仿真与策略本体，4 个是"跑实验/画图/做对照/
训练模型"的入口，1 个自检，1 个生成报告。

## 怎么建模的

时间以比特为单位，用一个全局事件队列按时间顺序调度。信道是一条共享总线，
规则只有三条，但足够还原 CSMA/CD 的毛病：

1. 站 A 在 t0 开口，信号要 t0+τ 才传到别的站；
2. 别的站在 t 时刻侦听，只听得见"已经传到自己耳朵里"的信号（start+τ ≤ t），
   所以侦听安静不等于信道没人；
3. 两个站的开口时刻差不到 τ，必然撞车，双方在较晚那个时刻 +τ 检测到冲突，
   中止发送、退避重传。

帧发送时延 τ_f = 帧长/带宽，退避时隙 = 2τ（争用期），第 i 次冲突后
k = min(i,10)，在 {0..2^k−1} 里均匀抽一个数 r 退 r 个时隙，撞满 16 次丢帧。
这部分是验收要点①，跟教材一字不差。

## 主要参数

| 参数 | 含义 | 取值 |
|---|---|---|
| N | 站点数 | 5 / 10 / 20 / 50 |
| G | 归一化总负载（泊松到达） | 0.1 ~ 2.5，步长 0.1 |
| frame_tx | 帧发送时延 | 12000 bit |
| τ | 单程传播时延 | 256 bit（争用期 512 bit） |
| warmup | 学习期帧数，不计入统计 | QTable / MLP 用 5000 |

## 利用率怎么算（验收要点④）

S = 成功传完的帧数 × 帧长 / 评估期时长。

评估期从"学习期结束那一帧传完的时刻"开始算，到最后一次事件结束为止。
早期版本按"总帧数 × 1.3 帧长"去扣预热段，扣少了，QTable 的成绩虚高一截；
换成时间戳口径后 N=50/G=2.5 从 0.934 掉到 0.895，这个数才是真的。

只比 S 会被"拿丢帧换吞吐"的策略骗过去，所以同时统计**丢帧率 D**
（撞满 16 次被判失败的帧 / 全部帧）。固定窗口类基线在多站区 S 很高，
D 却到 30%~50%，实际不可部署——报告 3.6 节专门讲这件事。

## 目录

```
csma_cd_sim/
├── sim.py               离散事件仿真核心（信道、站点、事件循环、统计口径）
├── strategies.py        策略基类 + BEB + Adaptive(v1) + AdaptiveV2
├── qtable_strategy.py   方案 A：Q-learning 在线学习退避
├── mlp_strategy.py      方案 B：MLP 退避（含手写反向传播）
├── experiments.py       跑实验：scan（全网格）/ qtable（只重跑）/ compare（多策略）/ tune（调参）
├── ablations.py         对照实验：table3 / window / random / drop / fixed / greedy / qtable
├── train.py             训练：oracle（终稿）/ distill（专家头）/ legacy（失败版）
├── plots.py             画图：curves / collision / tradeoff
├── check.py             自检：numbers（导出权威数字）/ report（核对 DOCX）
├── make_report.py       生成 Word 报告
└── results/             CSV、图、模型权重
```

## 跑法

```bash
python experiments.py scan       # 全网格扫描 → results/sweep_results.csv，几分钟
python experiments.py compare    # 八策略对照 → results/compare7.csv
python experiments.py qtable     # 只重跑 QTable 组（改口径/参数时用）
python experiments.py tune       # v2 的 success_decay × 窗口上限网格搜索

python ablations.py all          # 七组对照实验，结果同时落 results/*.csv
python plots.py all              # 四张图
python train.py oracle           # 训练解析版 MLP → results/mlp_weights.json
python train.py distill          # 28 个专家头 → results/mlp_experts/
python train.py distill-eval     # 用专家头评估（只评不训）

python check.py numbers          # 报告要引用的数字，从 CSV 导出
python make_report.py            # 生成 DOCX
python check.py report           # 反向核对 DOCX 里的数字
```

画图要 matplotlib，仿真本体只用标准库。`train.py distill` 是纯 Python 手写
SGD，28 个场景 × 300 epoch 要跑十几分钟，别的都在一两分钟内。

## 两个容易踩的坑

**一、随机流不能全局共用。** 所有站原本共用一个模块级 `random`，结果跑两遍
数值都不一样——连冒烟测试都没法比对，因为数值取决于站间调用交错的顺序。
现在每个站一个 `random.Random`，种子从仿真种子派生（`f"{seed}:{站号}"`），
同一 seed 跑多少次都一样。

**二、策略注册靠 import 副作用。** `mlp_strategy` 模块被 import 时才把自己
注册进 `STRATEGIES`，所以任何用到 `strategy="MLP"` 的脚本都必须
`import mlp_strategy`，否则建站时 `KeyError: 'MLP'`。改写代码时随手删掉一个
"看起来没用"的 import，就能踩到这个坑。

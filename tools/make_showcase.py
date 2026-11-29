# -*- coding: utf-8 -*-
"""生成「项目展示页」——给分组测评（其他小组看 GitHub 仓库）用。

所有表格数字都从 csma_cd_sim/results/*.csv 现读，改实验后重跑生成器即可
同步，不会出现页面与数据对不上的情况。

图片直接 base64 内嵌，产出的 HTML 单文件、离线可看，可以直接丢进仓库
或开 GitHub Pages。
"""
import base64
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "csma_cd_sim", "results")
# GitHub Pages 只认 index.html，所以主产物叫 index.html；
# 项目展示.html 是一个几行的跳转页，方便本地按中文名双击打开。
OUT = os.path.join(ROOT, "index.html")
ALIAS = os.path.join(ROOT, "项目展示.html")


# ---------- 读素材 ----------
def img_data_uri(name):
    path = os.path.join(RES, name)
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def rows_of(name):
    with open(os.path.join(RES, name), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


compare7 = rows_of("compare7.csv")
s_vs_drop = rows_of("s_vs_drop.csv")
mlp_eval = rows_of("mlp_eval.csv")
expert_eval = rows_of("expert_eval.csv")
ab_random = rows_of("ab_random.csv")
ab_window = rows_of("ab_window.csv")
ab_sampling = rows_of("ab_sampling.csv")

# compare7 摊平成 {(strategy, N, G): S}
c7 = {}
for r in compare7:
    c7[(r["strategy"], int(r["N"]), float(r["G"]))] = float(r["utilization"])

SCEN = [(5, 1.2), (5, 2.0), (10, 1.2), (10, 2.5),
        (20, 2.0), (20, 2.5), (50, 2.0), (50, 2.5)]
C7_STRATS = ["BEB", "AdaptiveV2", "QTable", "MLP", "Fixed4", "Fixed8", "Fixed16"]
SHORT = {"BEB": "BEB", "AdaptiveV2": "V2", "QTable": "Q表", "MLP": "MLP",
         "Fixed4": "固4", "Fixed8": "固8", "Fixed16": "固16"}

# 丢帧率查表
drop = {}
for r in s_vs_drop:
    drop[(r["strategy"], int(r["N"]), float(r["G"]))] = float(r["drop_rate"])


# ---------- 小的渲染助手 ----------
def table_compare7():
    """七策略 8 场景，每行最高的那个加粗+上色，并标出是不是靠丢帧换的。"""
    head = "".join("<th>%s</th>" % SHORT[s] for s in C7_STRATS)
    body = []
    for N, G in SCEN:
        vals = [(c7[(s, N, G)], s) for s in C7_STRATS]
        best = max(vals)[0]
        tds = []
        for v, s in vals:
            cls = []
            if abs(v - best) < 1e-9:
                cls.append("best")
            if s.startswith("Fixed"):
                cls.append("bl")
            d = drop.get((s, N, G))
            tip = ""
            if d is not None and d >= 0.10:
                cls.append("costly")
                tip = ' title="丢帧率 %.1f%%，这个高分有一大截是靠丢帧换来的"' % (d * 100)
            tds.append('<td class="%s"%s>%.3f</td>' % (" ".join(cls), tip, v))
        body.append("<tr><th class='rh'>N=%d<br><span>G=%.1f</span></th>%s</tr>"
                    % (N, G, "".join(tds)))
    return ("<table class='tbl c7'><thead><tr><th class='rh'>场景</th>%s</tr></thead>"
            "<tbody>%s</tbody></table>" % (head, "".join(body)))


ab_rand = {(int(r["N"]), float(r["G"])): r for r in ab_random}
ab_win = {(r["strategy"], int(r["N"]), float(r["G"])): float(r["mean_window"])
          for r in ab_window}
ab_smp = {(int(r["N"]), float(r["G"])): r for r in ab_sampling}


def table_ablation():
    scen = [(20, 2.5), (50, 2.0), (50, 2.5), (5, 2.0), (10, 1.2)]
    body = []
    for N, G in scen:
        r = ab_rand[(N, G)]
        vals = [float(r[s]) for s in ("QTable", "PureRand", "Fixed16", "BEB")]
        name = "N=%d, G=%.1f" % (N, G)
        best = max(vals)
        cells = ["<td class='%s'>%.3f</td>" % ("best" if abs(v - best) < 1e-9 else "", v)
                 for v in vals]
        body.append("<tr><th class='rh'>%s</th>%s</tr>" % (name, "".join(cells)))
    return (
        "<table class='tbl'><thead><tr><th class='rh'>场景</th>"
        "<th>Q 表</th><th>纯随机</th><th>固定 16</th><th>BEB</th></tr></thead>"
        "<tbody>%s</tbody></table>" % "".join(body)
    )


def table_window():
    scen = [(5, 2.0), (20, 2.5), (50, 2.0)]
    body = []
    for N, G in scen:
        vals = [ab_win[(s, N, G)] for s in ("BEB", "AdaptiveV2", "QTable", "MLP")]
        hi = max(vals)

        def cell(v):
            return "<td class='%s'>%.1f</td>" % ("bad" if abs(v - hi) < 1e-9 else "", v)

        body.append("<tr><th class='rh'>N=%d, G=%.1f</th>%s%s%s%s</tr>"
                    % (N, G, cell(vals[0]), cell(vals[1]), cell(vals[2]), cell(vals[3])))
    return (
        "<table class='tbl'><thead><tr><th class='rh'>场景</th><th>BEB</th>"
        "<th>AdaptiveV2</th><th>Q 表</th><th>MLP</th></tr></thead>"
        "<tbody>%s</tbody></table>" % "".join(body)
    )


def table_sampling():
    scen = [(5, 1.2), (5, 2.0), (10, 1.2), (10, 2.5),
            (20, 2.0), (20, 2.5), (50, 2.0), (50, 2.5)]
    body = []
    for N, G in scen:
        r = ab_smp[(N, G)]
        smp, arg = float(r["sample_T03"]), float(r["argmax"])
        d = arg - smp
        cls = "good" if d > 0 else "bad"
        body.append("<tr><th class='rh'>N=%d, G=%.1f</th><td>%.4f</td><td>%.4f</td>"
                    "<td class='%s'>%+.2f pp</td></tr>"
                    % (N, G, smp, arg, cls, d * 100))
    return (
        "<table class='tbl'><thead><tr><th class='rh'>场景</th>"
        "<th>温度采样 T=0.3</th><th>纯 argmax</th><th>差值</th></tr></thead>"
        "<tbody>%s</tbody></table>" % "".join(body)
    )


def table_mlp_vs_distill():
    m = {(int(r["N"]), float(r["G"])): float(r["utilization"]) for r in mlp_eval}
    e = {(int(r["N"]), float(r["G"])): float(r["utilization"]) for r in expert_eval}
    body = []
    for N, G in [(5, 1.0), (5, 2.0), (10, 1.2), (20, 2.0), (50, 2.0), (50, 2.5)]:
        a, b = m[(N, G)], e[(N, G)]
        body.append("<tr><th class='rh'>N=%d, G=%.1f</th><td>%.3f</td><td>%.3f</td>"
                    "<td class='bad'>%+.1f%%</td></tr>"
                    % (N, G, a, b, (b - a) / a * 100))
    return (
        "<table class='tbl'><thead><tr><th class='rh'>场景</th>"
        "<th>解析版 MLP</th><th>专家蒸馏</th><th>蒸馏差</th></tr></thead>"
        "<tbody>%s</tbody></table>" % "".join(body)
    )


IMGS = {
    "curves": img_data_uri("s_g_curves.png"),
    "dual": img_data_uri("s_coll_vs_G_N20.png"),
    "trade": img_data_uri("s_vs_drop.png"),
    "scatter": img_data_uri("s_vs_collision.png"),
}

TOKENS = {
    "__T_C7__": table_compare7(),
    "__T_ABL__": table_ablation(),
    "__T_WIN__": table_window(),
    "__T_SMP__": table_sampling(),
    "__T_DIST__": table_mlp_vs_distill(),
    "__IMG_CURVES__": IMGS["curves"],
    "__IMG_DUAL__": IMGS["dual"],
    "__IMG_TRADE__": IMGS["trade"],
    "__IMG_SCATTER__": IMGS["scatter"],
}

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CSMA/CD 退避算法的 AI 优化探索 · 项目展示</title>
<style>
:root{
  --ink:#12161b; --ink2:#39424d; --mute:#6c7783; --line:#e3e0d8;
  --paper:#fbf9f4; --card:#ffffff; --accent:#2f6fed; --accent2:#e2572b;
  --good:#1f8a5c; --bad:#c0392b; --amber:#b8730d;
  --shadow:0 1px 2px rgba(18,22,27,.05),0 10px 30px -12px rgba(18,22,27,.14);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0;background:var(--paper);color:var(--ink);
  font:16px/1.75 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
  -webkit-font-smoothing:antialiased;
}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
code,kbd{font-family:ui-monospace,SFMono-Regular,Consolas,"Courier New",monospace;font-size:.9em}
code{background:#efede6;padding:.1em .38em;border-radius:4px;color:#3b4249}
.wrap{max-width:1080px;margin:0 auto;padding:0 28px}

/* ---------- 顶栏 ---------- */
header.top{
  position:sticky;top:0;z-index:50;background:rgba(251,249,244,.88);
  backdrop-filter:blur(12px);border-bottom:1px solid var(--line);
}
.top .wrap{display:flex;align-items:center;gap:22px;height:56px}
.brand{font-weight:700;font-size:14.5px;letter-spacing:.2px;white-space:nowrap}
.brand span{color:var(--accent)}
nav{display:flex;gap:2px;margin-left:auto;overflow-x:auto;scrollbar-width:none}
nav::-webkit-scrollbar{display:none}
nav a{
  font-size:13.5px;color:var(--ink2);padding:6px 11px;border-radius:7px;
  white-space:nowrap;text-decoration:none;transition:.15s;
}
nav a:hover{background:#efece4;color:var(--ink)}
nav a.on{background:var(--ink);color:#fff}

/* ---------- 首屏 ---------- */
.hero{
  background:
    radial-gradient(900px 420px at 82% -10%,rgba(47,111,237,.16),transparent 70%),
    radial-gradient(600px 300px at 8% 0%,rgba(226,87,43,.10),transparent 70%),
    #10151c;
  color:#eef2f7;padding:74px 0 66px;position:relative;overflow:hidden;
}
.hero:after{
  content:"";position:absolute;inset:0;pointer-events:none;
  background-image:linear-gradient(rgba(255,255,255,.045) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(255,255,255,.045) 1px,transparent 1px);
  background-size:44px 44px;
  mask-image:radial-gradient(700px 380px at 70% 10%,#000,transparent 85%);
}
.hero .wrap{position:relative;z-index:1}
.eyebrow{
  display:inline-flex;align-items:center;gap:8px;font-size:12.5px;letter-spacing:.16em;
  color:#9fb2cc;text-transform:uppercase;margin-bottom:20px;
}
.eyebrow i{width:26px;height:1px;background:#3d5b8a;display:inline-block}
h1{
  font-size:clamp(28px,4.3vw,46px);line-height:1.22;margin:0 0 18px;
  letter-spacing:-.6px;font-weight:750;
}
h1 em{font-style:normal;color:#7ea6f5}
.lede{font-size:17px;line-height:1.8;color:#b9c6d6;max-width:760px;margin:0 0 34px}
.lede b{color:#fff;font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:6px}
.kpi{
  background:rgba(255,255,255,.055);border:1px solid rgba(255,255,255,.10);
  border-radius:12px;padding:16px 17px;
}
.kpi .n{font-size:26px;font-weight:720;letter-spacing:-.5px;line-height:1.2}
.kpi .n small{font-size:14px;font-weight:600;color:#9fb2cc;margin-left:2px}
.kpi .l{font-size:12.5px;color:#93a3b8;margin-top:5px;line-height:1.5}
.kpi.a .n{color:#8fb4ff}
.kpi.b .n{color:#ffb493}

/* ---------- 版块 ---------- */
section{padding:64px 0;border-bottom:1px solid var(--line)}
section:nth-of-type(even){background:#fffdf9}
.sec-h{display:flex;align-items:baseline;gap:14px;margin-bottom:8px}
.sec-h .no{
  font-size:12px;font-weight:700;letter-spacing:.14em;color:var(--accent);
  border:1px solid rgba(47,111,237,.3);border-radius:5px;padding:2px 7px;
  background:rgba(47,111,237,.06);
}
h2{font-size:clamp(21px,2.4vw,27px);margin:0;letter-spacing:-.3px;font-weight:700}
.sub{color:var(--mute);font-size:15px;margin:14px 0 30px;max-width:820px;line-height:1.8}
h3{font-size:16.5px;margin:34px 0 12px;font-weight:700;letter-spacing:-.1px}
h3:first-of-type{margin-top:8px}
p{margin:12px 0}
.mut{color:var(--mute);font-size:14.5px}

/* ---------- 卡片 ---------- */
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
.card{
  background:var(--card);border:1px solid var(--line);border-radius:12px;
  padding:20px 22px;box-shadow:var(--shadow);
}
.card h4{margin:0 0 8px;font-size:15px;font-weight:700}
.card p{margin:6px 0;font-size:14.5px;color:var(--ink2);line-height:1.75}
.card .tag{
  display:inline-block;font-size:11.5px;font-weight:700;letter-spacing:.06em;
  padding:2px 8px;border-radius:20px;margin-bottom:10px;
}
.tag.r{background:#fdeceb;color:#c0392b}
.tag.o{background:#fdf1e3;color:#b8730d}
.tag.g{background:#e9f6ef;color:#1f8a5c}
.tag.b{background:#eaf0fd;color:#2f6fed}

/* ---------- 架构图 ---------- */
.arch{display:grid;gap:10px;margin:22px 0 8px}
.layer{
  display:grid;grid-template-columns:96px 1fr;gap:18px;align-items:center;
  background:#fff;border:1px solid var(--line);border-radius:10px;padding:15px 18px;
  box-shadow:var(--shadow);position:relative;
}
.layer .lb{font-size:11.5px;font-weight:700;letter-spacing:.1em;color:var(--mute);text-align:right}
.layer .t{font-weight:700;font-size:15px;margin-bottom:3px}
.layer .d{font-size:13.8px;color:var(--ink2);line-height:1.7}
.layer .d code{font-size:12.5px}
.layer.hl{border-color:rgba(47,111,237,.45);background:linear-gradient(90deg,rgba(47,111,237,.055),#fff 55%)}
.arrow{text-align:center;color:#c9c4b8;font-size:15px;line-height:.6;margin:-4px 0}

/* ---------- 图 ---------- */
figure{margin:22px 0 6px}
figure img{
  width:100%;height:auto;display:block;border:1px solid var(--line);
  border-radius:10px;background:#fff;cursor:zoom-in;
  box-shadow:0 1px 2px rgba(18,22,27,.04);
}
figcaption{font-size:13.2px;color:var(--mute);margin-top:9px;line-height:1.7}
figcaption b{color:var(--ink2)}

/* ---------- 表 ---------- */
.tblwrap{overflow-x:auto;margin:18px 0;border:1px solid var(--line);border-radius:10px;background:#fff}
.tbl{width:100%;border-collapse:collapse;font-size:13.6px;font-variant-numeric:tabular-nums}
.tbl th,.tbl td{padding:9px 12px;text-align:right;border-bottom:1px solid #efece5;white-space:nowrap}
.tbl thead th{
  background:#f6f3ec;font-size:12.5px;font-weight:700;color:var(--ink2);
  text-align:right;position:sticky;top:0;
}
.tbl thead th.rh,.tbl .rh{text-align:left}
.tbl tbody th{font-weight:600;color:var(--ink);text-align:left;background:#fcfaf6}
.tbl tbody th span{font-weight:400;color:var(--mute);font-size:12px}
.tbl tbody tr:last-child td,.tbl tbody tr:last-child th{border-bottom:0}
.tbl tbody tr:hover td{background:#fbf8f1}
.tbl .best{background:#e9f6ef;color:#14683f;font-weight:700}
.tbl .bl{color:var(--mute)}
.tbl .costly{box-shadow:inset 0 -2px 0 #f0b429}
.tbl .bad{color:var(--bad);font-weight:600}
.tbl .good{color:var(--good);font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:12.8px;color:var(--mute);margin:10px 0 0}
.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px;vertical-align:-1px}

/* ---------- 结论 ---------- */
.find{
  display:grid;grid-template-columns:34px 1fr;gap:14px;padding:16px 0;
  border-bottom:1px dashed #e6e2d8;
}
.find:last-child{border-bottom:0}
.find .k{
  font-weight:750;font-size:15px;color:var(--accent);font-variant-numeric:tabular-nums;
}
.find .h{font-weight:700;font-size:15px;margin-bottom:3px}
.find .b{font-size:14.5px;color:var(--ink2);line-height:1.75}
.find .b b{color:var(--ink)}

/* ---------- 复现 ---------- */
pre{
  background:#11161d;color:#d8e0ea;border-radius:10px;padding:16px 18px;
  overflow-x:auto;font-size:13px;line-height:1.75;margin:14px 0;
}
pre .c{color:#7f8d9e}
pre .p{color:#7ea6f5}
.tree{font-size:13.2px;line-height:1.95;color:var(--ink2);font-family:ui-monospace,Consolas,monospace;
  background:#fff;border:1px solid var(--line);border-radius:10px;padding:16px 20px;overflow-x:auto;
  white-space:pre;tab-size:2}
.tree b{color:var(--ink)}

/* ---------- 底部 ---------- */
footer{padding:44px 0 60px;color:var(--mute);font-size:13.2px;background:#fffdf9}
footer .row{display:flex;flex-wrap:wrap;gap:8px 26px;margin-top:10px}

/* ---------- 灯箱 ---------- */
#lb{
  position:fixed;inset:0;z-index:99;background:rgba(9,12,16,.93);
  display:none;align-items:center;justify-content:center;padding:30px;cursor:zoom-out;
}
#lb.on{display:flex}
#lb img{max-width:100%;max-height:100%;border-radius:6px;box-shadow:0 20px 60px rgba(0,0,0,.5)}
#lb .x{position:absolute;top:18px;right:24px;color:#fff;font-size:26px;opacity:.7}

/* 默认可见；只有 JS 确认支持 IntersectionObserver 时才由 body.js-anim 收起，避免无 JS 时整页空白 */
body.js-anim .reveal{opacity:0;transform:translateY(14px);transition:opacity .55s ease,transform .55s ease}
body.js-anim .reveal.in{opacity:1;transform:none}

@media (max-width:860px){
  .kpis{grid-template-columns:1fr 1fr}
  .grid2,.grid3{grid-template-columns:1fr}
  .layer{grid-template-columns:1fr}
  .layer .lb{text-align:left}
  nav{display:none}
}
@media (max-width:520px){
  .wrap{padding:0 16px}
  .kpis{grid-template-columns:1fr}
  .hero{padding:52px 0 46px}
  section{padding:44px 0}
  .card{padding:16px 17px}
  .tree{font-size:11.6px;padding:13px 14px}
}
@media print{
  header.top,#lb,.reveal{display:none!important}
  section{page-break-inside:avoid;padding:24px 0}
  .reveal{opacity:1;transform:none}
}
</style>
</head>
<body>

<header class="top"><div class="wrap">
  <div class="brand">CSMA/CD · <span>AI 退避优化</span></div>
  <nav id="nav">
    <a href="#s1">项目概览</a>
    <a href="#s2">问题</a>
    <a href="#s3">方法</a>
    <a href="#s4">结果</a>
    <a href="#s5">结论</a>
    <a href="#s6">复现与交付</a>
  </nav>
</div></header>

<div class="hero"><div class="wrap">
  <div class="eyebrow"><i></i>网络技术综合实习 · 选题 11 · 方向六</div>
  <h1>CSMA/CD 退避算法的<br><em>AI 优化探索</em></h1>
  <p class="lede">
    从 BEB 的三个真实病灶出发，搭一个<b>能测量信道利用率的离散事件仿真器</b>，
    再把三种 AI／自适应策略和两个<b>零学习的诚实基线</b>放进同一把尺子里量。
    结论不是「AI 更强」，而是<b>AI 在哪赢、在哪输、以及赢的那部分里有多少是真学到的</b>。
  </p>
  <div class="kpis">
    <div class="kpi a"><div class="n">8<small> 种</small></div><div class="l">同台对比的策略<br>BEB / V2 / Q 表 / MLP + 4 个基线</div></div>
    <div class="kpi"><div class="n">2400<small>+ 次</small></div><div class="l">独立仿真，5 种子配对平均<br>每个数字可追溯到 results/*.csv</div></div>
    <div class="kpi b"><div class="n">+4.2<small>%</small></div><div class="l">中载场景最高增益<br>N=10, G=1.2 对比 BEB</div></div>
    <div class="kpi"><div class="n">3.4<small>×</small></div><div class="l">同等利用率下丢帧更少<br>Q 表 vs 固定窗口基线</div></div>
  </div>
</div></div>

<section id="s1"><div class="wrap reveal">
  <div class="sec-h"><span class="no">01</span><h2>项目在做什么</h2></div>
  <p class="sub">
    教材里 CSMA/CD 的退避算法只有一段伪代码：冲突 i 次后，从
    <code>{0 … 2^min(i,10)−1}</code> 个时隙里随机取一个等待。这段规则很经典，
    但没人回答三个问题：它为什么在站点变多时变差？能不能用学习的方法改好？
    改好的那部分，到底算「学习」还是算「运气」？
  </p>

  <div class="grid3">
    <div class="card">
      <span class="tag b">原理复现</span>
      <h4>把教材规则跑起来</h4>
      <p>用离散事件仿真还原共享总线：信号以 τ 传播、侦听只能听见「已经传到自己」的信号、开始时刻差 &lt; τ 必冲突。BEB 的 <code>k=min(i,10)</code>、16 次丢帧全部按原文实现，并和教材的 S–G 曲线对上。</p>
    </div>
    <div class="card">
      <span class="tag g">AI 增强</span>
      <h4>三种策略，各修一个病灶</h4>
      <p>V2 修「成功即清零」的振荡；Q 表用在线强化学习直接学「该等几个时隙」；MLP 用离线反事实标注学一个决策函数。三者都在同一仿真器里跑，接口完全一致。</p>
    </div>
    <div class="card">
      <span class="tag r">AI 局限</span>
      <h4>用基线把水分挤掉</h4>
      <p>加了固定窗口、纯随机两个零学习基线，并引入<b>丢帧率</b>作为第二把尺子。结果发现一部分「AI 收益」其实来自动作空间的随机性，另一部分则被丢帧代价抵消。</p>
    </div>
  </div>

  <h3>一句话结论</h3>
  <div class="card" style="border-left:3px solid var(--accent)">
    <p style="margin:0">没有全场冠军。<b>AdaptiveV2 在少站／中载最稳</b>（最高 +4.2%）；<b>Q 表在多站重载最强，而且是唯一「高利用率 + 低丢帧」的策略</b>（N=50 时利用率 0.896、丢帧 7.8%，同样利用率的固定窗口要丢 26.4%）；<b>BEB 仍然是鲁棒基线</b>，任何场景都不至于崩。AI 的价值不是「总是赢」，而是在特定工况下把 BEB 的天花板往上抬一点——并且必须用正确的方式度量，否则很容易量出假收益。</p>
  </div>
</div></section>

<section id="s2"><div class="wrap reveal">
  <div class="sec-h"><span class="no">02</span><h2>BEB 到底病在哪</h2></div>
  <p class="sub">
    不是「BEB 不好」，而是它在三类工况下会露出结构性缺口。这三条是后面所有策略的设计依据，
    也是报告里「AI 服务原理、而不是替代原理」的落点。
  </p>

  <div class="grid3">
    <div class="card">
      <span class="tag r">病灶一</span>
      <h4>成功即清零 → 振荡</h4>
      <p>一帧发成功，<code>collisions</code> 归零，窗口立刻跌回 2 个时隙。下一帧又要从最小窗口重新爬坡，于是在「撞—退—发—清零—再撞」之间来回抖。负载越高，抖得越频繁。</p>
    </div>
    <div class="card">
      <span class="tag o">病灶二</span>
      <h4>2¹⁰ 上限 → 空转</h4>
      <p>窗口封顶 1023 个时隙，约等于 8 个帧时。站点一多，平均退避窗口被推到上百时隙：<b>实测 N=50 时 BEB 平均等 128.4 个时隙</b>，其中绝大多数是纯空等——信道闲着，但没人敢发。</p>
    </div>
    <div class="card">
      <span class="tag r">病灶三</span>
      <h4>无全局视野 → 学不会 N</h4>
      <p>BEB 只知道自己撞了几次，不知道「现在有几个站在抢」。所以最优窗口随 N 变化时，它只能靠反复冲突去试探。这也是后面 Q 表在少站场景吃瘪的同一个根：<b>特征里没有站点数</b>。</p>
    </div>
  </div>

  <figure>
    <img src="__IMG_CURVES__" alt="三种策略的 S-G 曲线（四种站点数）">
    <figcaption><b>图 1　信道利用率 S 随归一化负载 G 的变化</b>（4 个站点数面板，5 种子均值）。
    轻载段三策略都贴着 <code>S=G</code> 的理想线；分岔出现在 <code>G&gt;0.8</code> 的过渡区——V2 在中载抬得最高，
    Q 表在少站明显掉队，多站重载时反而反超。BEB 全程贴底但从不崩。</figcaption>
  </figure>
</div></section>

<section id="s3"><div class="wrap reveal">
  <div class="sec-h"><span class="no">03</span><h2>怎么搭的</h2></div>
  <p class="sub">
    四层结构，每层只做一件事。关键在于「信道层」——利用率算得对不对，全看这一层有没有把
    τ 传播延迟建模进去。早期版本忽略它，算出的利用率一度超过 1。
  </p>

  <div class="arch">
    <div class="layer">
      <div class="lb">L1 时间</div>
      <div><div class="t">事件驱动的虚拟时钟</div>
        <div class="d">不按固定步长推进，而是把「下一个会发生的事」放进堆里：<code>ARRIVE / SENSE / TX_END / COLLISION</code> 四类事件。时钟直接跳到下一个事件时刻，2400+ 次仿真才跑得动。</div></div>
    </div>
    <div class="arrow">▼</div>
    <div class="layer hl">
      <div class="lb">L2 信道</div>
      <div><div class="t">共享总线 + τ 传播 —— 全篇的建模灵魂</div>
        <div class="d">站 A 在 t₀ 开口，信号要 t₀+τ 才传到别人。所以侦听判据是 <code>start + τ ≤ t</code>：<b>别人已经开口、但信号还没传到我，我听起来是安静的</b>。两站开口时刻差 &lt; τ 就必然撞，在较晚者的 <code>t+τ</code> 处被双方同时检测到。<br>一句话：<code>_channel_busy()</code> 里那一行不等式，决定了整个仿真是真物理还是假物理。</div></div>
    </div>
    <div class="arrow">▼</div>
    <div class="layer">
      <div class="lb">L3 站点</div>
      <div><div class="t">1-坚持 CSMA/CD 状态机</div>
        <div class="d">泊松到达 → 有帧则侦听 → 信道忙就等它空（1-坚持）→ 发完等 TX_END。冲突时按策略退避，撞满 16 次丢帧。每站一条<b>独立随机流</b>，种子由仿真种子派生，保证同一 seed 跑几遍结果完全一致。</div></div>
    </div>
    <div class="arrow">▼</div>
    <div class="layer">
      <div class="lb">L4 策略</div>
      <div><div class="t">可插拔退避策略（三个钩子）</div>
        <div class="d"><code>on_collision()</code> / <code>on_success()</code> / <code>pick_backoff_slots()</code>。BEB、V2、Q 表、MLP、固定窗口、纯随机全部实现这一个接口，换策略就是换一个类——这也是「公平对比」的前提：除了退避决策，其它一切完全相同。</div></div>
    </div>
  </div>

  <h3>四个被试，两种思路</h3>
  <div class="grid2">
    <div class="card">
      <span class="tag b">自适应（手工规则）</span>
      <h4>AdaptiveV2</h4>
      <p>站内维护连续窗口 w：冲突时 <code>w = min(2w, 2⁶)</code>，成功时 <code>w = max(w//8, 1)</code>——<b>成功不清零，只衰减</b>。上限压到 64 而不是 1023。两个参数（衰减 8、上限 2⁶）由网格搜索定，是「人想出来的规则」，不是学习。</p>
    </div>
    <div class="card">
      <span class="tag g">强化学习（在线）</span>
      <h4>Q 表</h4>
      <p>状态 = (冲突次数分档 × 冲突率分档) 共 7×8 格，动作 = 11 档窗口（2⁰…2¹⁰）。奖励冲突 −1、成功 +1，连续 4 次冲突额外罚 1.0 帮助跳出坏动作。ε 从 0.15 衰减到 0.05，表只有 2.5 KB，在线边跑边学。</p>
    </div>
    <div class="card">
      <span class="tag g">监督学习（离线）</span>
      <h4>MLP（4-16-11，267 参数）</h4>
      <p>先用一个反事实代价模型给 1029 条状态打「最优窗口」标签（<code>cost = 47·风险 + 空等 − 探索收益</code>），再手写反向传播训练一个小网络。推理时按 softmax(T=0.3) 采样。没有第三方框架，纯标准库。</p>
    </div>
    <div class="card">
      <span class="tag r">零学习基线（诚实参照）</span>
      <h4>Fixed4 / 8 / 16 + 纯随机</h4>
      <p>固定窗口永远不会「学」，纯随机干脆不查表。加入它们是为了回答一个不客气的问题：<b>AI 的收益，是不是随便撒点随机就能拿到？</b> 第 4 节的数据给出了部分肯定的答案。</p>
    </div>
  </div>

  <figure>
    <img src="__IMG_DUAL__" alt="N=20 时利用率与冲突率随负载的变化">
    <figcaption><b>图 2　N=20 时利用率与冲突率随 G 的双轴曲线</b>。
    冲突率下降但利用率同步上升，说明收益来自「减少了空窗」而不是「把帧塞得更满」——
    这也是 V2 的机制解释：它把窗口压在一个刚好够用的水平。</figcaption>
  </figure>
</div></section>

<section id="s4"><div class="wrap reveal">
  <div class="sec-h"><span class="no">04</span><h2>量出来的结果</h2></div>
  <p class="sub">
    先看主表：8 个代表场景、7 种策略。然后看两张更要命的东西——丢帧率，
    以及「把学习关掉会怎样」。这两张解释了为什么不能只看利用率。
  </p>

  <h3>4.1　七策略横向对比（利用率 S）</h3>
  <div class="tblwrap">__T_C7__</div>
  <div class="legend">
    <span><i style="background:#e9f6ef;border:1px solid #b9dfc9"></i>该场景最高</span>
    <span><i style="background:#f0b429"></i>下边框橙色 = 丢帧率 ≥10%，高分有水分</span>
    <span><i style="background:#d8d3c6"></i>灰色 = 零学习基线（固4/固8/固16）</span>
  </div>
  <p class="mut" style="margin-top:14px">
    读法：少站（N=5/10）时固定小窗口反而最高，因为它们「赌」对了这个场景的最优窗口；
    到了多站重载（N=20/50），Q 表和 MLP 才真正抬头。<b>但表格里的最高分不等于最优策略</b>——下一页就翻车。
  </p>

  <h3>4.2　第二把尺子：丢帧率</h3>
  <figure>
    <img src="__IMG_TRADE__" alt="利用率 vs 丢帧率权衡（N=20 / N=50）">
    <figcaption><b>图 3　利用率–丢帧率权衡（7 策略 × 5 档负载，两列分别是 N=20 / N=50）</b>。
    右上角是「又高又干净」，右下角是「高但有代价」。固定窗口整条轨迹都在右侧高处——
    <b>它的高利用率是拿大量丢帧换来的</b>：N=50、G=2.0 时固定 16 与 Q 表利用率同为 0.896，
    但丢帧率一个 26.4%、一个 7.8%，差 3.4 倍。Q 表是唯一贴着左上走的策略。</figcaption>
  </figure>
  <p>
    这条结论是整份工作的转折点。如果只按利用率排名，固定窗口会赢；一旦把丢帧率放进来看，
    它的「优势」立刻变成代价：帧被丢了当然不占信道，利用率当然好看，但网络实际上没送出这些帧。
    <b>所以最终评价口径必须是双指标</b>：S 与 D 同时看，或者把 D 当作约束。
  </p>

  <h3>4.3　把学习关掉会怎样（随机化消融）</h3>
  <div class="tblwrap">__T_ABL__</div>
  <p class="mut" style="margin-top:12px">
    「纯随机」= ε 恒为 1，动作均匀抽 0…10，完全不查表。它在多站场景几乎追平 Q 表（差 0.002~0.035），
    说明 <b>Q 表的一部分收益来自「在 11 档窗口里随机撒」，而不是「表学得准」</b>。
    同时固定 16 这个零学习基线在少站把 Q 表甩开 0.06~0.07——因为它恰好赌中了小 N 的最优窗口。
    这是「AI 有效性」最需要诚实交代的一处。
  </p>

  <h3>4.4　退避窗口的实测量：机制层面的证据</h3>
  <div class="tblwrap">__T_WIN__</div>
  <div class="legend"><span><i style="background:#c0392b"></i>红色 = 该场景平均退避窗口最大（空转最严重）</span></div>
  <p class="mut" style="margin-top:12px">
    单位是时隙（1 时隙 = 2τ = 512 比特）。BEB 的窗口随 N 剧烈膨胀（20.6 → 87 → 128.4），
    这就是 2¹⁰ 上限病灶的量化证据；V2 和 MLP 稳定压在 24~29。
    <b>Q 表几乎不随场景变化（65~67）</b>——因为它的状态特征里没有站点数信息，
    少站时它按「多站」的保守策略在等，这是它在 N=5 落后的机制性根因，不是训练不够。
  </p>

  <h3>4.5　MLP 的采样 vs 贪心：随机性红利只在重载成立</h3>
  <div class="tblwrap">__T_SMP__</div>
  <p class="mut" style="margin-top:12px">
    正数（绿）表示 argmax 比温度采样更好。除 N=50 两个点外，<b>关掉采样一律更优</b>，
    少站时差距高达 4.6 个百分点。所以「温度采样带来探索红利」这句话只在多站高载成立，
    不能当成普遍结论写进报告。
  </p>

  <h3>4.6　蒸馏不能超过教师</h3>
  <div class="tblwrap">__T_DIST__</div>
  <p class="mut" style="margin-top:12px">
    试过让 28 个场景专家头（4-8-11）去蒸馏 Q 表的行为，学生把教师拟合到 loss 0.0002，
    但仿真评估全面低于教师的解析版 MLP：<b>学生不可能超过教师</b>，而教师 Q 表本身在少站就只有 0.78。
    这条负面结果保留在仓库里（<code>train.py distill</code>），作为「AI 局限」的直接证据。
  </p>

  <figure>
    <img src="__IMG_SCATTER__" alt="利用率与冲突率的关系（全部参数组合）">
    <figcaption><b>图 4　利用率与冲突率的关系（全部 N/G 组合，5 种子均值）</b>。
    冲突率越高利用率越低，但同一冲突率下不同策略的落点并不重合——
    说明「少撞几次」不等于「多送出几帧」，还得看空窗。</figcaption>
  </figure>
</div></section>

<section id="s5"><div class="wrap reveal">
  <div class="sec-h"><span class="no">05</span><h2>AI 在哪有效、在哪失效</h2></div>
  <p class="sub">六条，按「对我们的冲击程度」排序。前三条是收获，后三条是自我打脸——但打脸的部分恰恰是这份工作最有价值的地方。</p>

  <div class="find"><div class="k">01</div><div>
    <div class="h">自适应规则在中载区间稳定赢 BEB，且可解释</div>
    <div class="b">N=10、G=1.2 时 0.838 vs 0.805（<b>+4.2%</b>），N=5、G=2.0 时 +3.0%，N=10、G=1.5 时 +3.4%。机制清楚：成功不清零让窗口不抖，上限压到 64 避免了空转。这条是「手工规则也能赢」的证据，不依赖任何学习。</div>
  </div></div>

  <div class="find"><div class="k">02</div><div>
    <div class="h">Q 表在多站重载是真赢，且是唯一「高 S + 低 D」的策略</div>
    <div class="b">N=20、G=2.5 时 0.894 vs BEB 0.871（+2.6%）；N=50、G=2.0 时 0.896 vs 0.877（+2.1%）。关键在于丢帧率只有 7.8%，而同利用率的固定 16 要丢 26.4%。<b>这是 AI 真正站得住的地方：不是 S 更高，是同样的 S 更便宜。</b></div>
  </div></div>

  <div class="find"><div class="k">03</div><div>
    <div class="h">Q 表在少站全面落后，根因是特征缺站点数</div>
    <div class="b">N=5 时比 BEB 低 7~14 个百分点。窗口实测显示它在少站平均等 65 个时隙，而合理值约 20——它把「多站保守策略」套在了少站上。修法明确（把 N 或冲突率的高阶统计量加进状态），但本轮没做，留作改进项。</div>
  </div></div>

  <div class="find"><div class="k">04</div><div>
    <div class="h">随机化消融：一部分「AI 收益」不是学来的</div>
    <div class="b">纯随机（ε=1，完全不查表）在多站场景追平 Q 表（差 0.002~0.035）。说明动作空间本身（11 档几何分布的窗口）就带来了收益，学习只是在上面微调。<b>如果不做这个消融，很容易把「动作空间设计得好」误记成「算法学得好」。</b></div>
  </div></div>

  <div class="find"><div class="k">05</div><div>
    <div class="h">只用利用率评价会系统性高估</div>
    <div class="b">固定窗口在多个场景 S 最高，但代价是 24%~51% 的丢帧。这迫使我们把评价口径从「单指标排名」改成「双指标 + 约束」。<b>这是本项目方法论上最重要的一次修正。</b></div>
  </div></div>

  <div class="find"><div class="k">06</div><div>
    <div class="h">蒸馏学生超不过教师，教师的短板就是天花板</div>
    <div class="b">28 个专家头把教师拟合到 loss 0.0002，仿真仍全面低于教师的解析版 MLP。因为教师 Q 表在少站只有 0.78，学生再怎么学也上不去。<b>「用更多模型堆性能」在有硬上限的教师面前是无效的。</b></div>
  </div></div>

  <div class="card" style="margin-top:28px;border-left:3px solid var(--bad)">
    <h4 style="color:var(--bad);margin-bottom:10px">还没解决的四件事</h4>
    <p>① Q 表的状态里没有站点数，少站场景落后 BEB 7~14 个百分点，这一轮没修；<br>
       ② MLP 的训练标签来自我们自建的反事实代价模型，不是真实最优，存在建模偏差；<br>
       ③ 只做了单冲突域、理想信道（无噪声误码），16 次丢帧阈值按教材取；<br>
       ④ 未接入真实硬件或 NS-3 做交叉验证，结论限于本仿真器的口径内。</p>
  </div>
</div></section>

<section id="s6"><div class="wrap reveal">
  <div class="sec-h"><span class="no">06</span><h2>仓库、复现与交付物</h2></div>
  <p class="sub">只依赖 Python 标准库（绘图另需 matplotlib）。10 个模块，每个都能单独当命令跑。</p>

  <div class="tree"><b>csma_cd_sim/</b>
├── sim.py                仿真核心：事件队列 + 信道 τ 模型 + 统计口径
├── strategies.py         策略基类 + BEB + Adaptive(V1/V2)
├── qtable_strategy.py    方案 A：Q-learning 在线退避
├── mlp_strategy.py       方案 B：4-16-11 MLP（手写反传）
├── experiments.py        主扫描 scan / qtable / compare / tune
├── ablations.py          对照实验 fixed / drop / window / random / greedy
├── train.py              MLP 训练 oracle / distill / distill-eval
├── plots.py              四张图 curves / collision / tradeoff / all
├── check.py              数字核对 numbers / report（表 5 逐格对 CSV）
├── make_report.py        生成报告 DOCX（含封面与评分表）
└── results/              所有 CSV 与 PNG，页面数字的唯一来源</div>

  <h3>跑起来</h3>
  <pre><span class="c"># 1) 冒烟：一眼看三种策略的差距（约 3 秒）</span>
<span class="p">python</span> -c "from sim import Simulation as S; \
print([round(S(n_stations=10, offered_load=g, strategy=t, seed=1).run()['utilization'],4) \
for g in (0.3,1.2,2.0) for t in ('BEB','AdaptiveV2','QTable')])"

<span class="c"># 2) 主扫描：3 策略 × 4 站点数 × 25 档负载 × 5 种子</span>
<span class="p">python</span> experiments.py scan

<span class="c"># 3) 对照实验：固定窗口 / 丢帧权衡 / 窗口实测 / 随机化消融</span>
<span class="p">python</span> ablations.py all

<span class="c"># 4) 训练 MLP 并评估</span>
<span class="p">python</span> train.py oracle

<span class="c"># 5) 重出四张图 + 核对报告数字</span>
<span class="p">python</span> plots.py all
<span class="p">python</span> check.py report</pre>
  <p class="mut">
    所有结果的种子固定（<code>SEEDS = 1…5</code>），每站一条独立随机流，
    同一份代码跑两遍数字完全一致。<code>check.py report</code> 会把报告表 5 与
    <code>results/compare7.csv</code> 逐格比对，不符项必须为 0。
  </p>

  <h3>仓库里有什么</h3>
  <p class="mut">
    <code>index.html</code>（当前这一页）、<code>csma_cd_sim/</code>（10 个模块 + <code>results/</code> 里的全部 CSV 与图），
    以及正式报告 <a href="网络技术综合实习报告-选题11-CSMA-CD退避算法AI优化.docx">网络技术综合实习报告-选题11-CSMA-CD退避算法AI优化.docx</a>
    （18 页，含官方封面与评分表，完整推导与全部图表都在里面）。
    页面和报告里的每个数字都能在 <code>results/*.csv</code> 里查到。
  </p>
</div></section>

<footer><div class="wrap">
  <div><b>CSMA/CD 退避算法的 AI 优化探索</b> · 网络技术综合实习 选题 11 · 2026-2027 第一学期</div>
  <div class="row">
    <span>23 计算机 1 班 · 第 1 组</span>
    <span>方煜炯 202325310102（架构设计、原理复现）</span>
    <span>赖远杰 202325310104（数据生成、策略调优）</span>
    <span>黄浩然 202325310103（系统实现、对比测试）</span>
  </div>
  <div class="row" style="margin-top:14px">
    <span>七策略主表与蒸馏对比取自 <code>csma_cd_sim/results/*.csv</code>；三张对照表取自 <code>ablations.py</code> 的实测输出</span>
    <span>渲染自 <code>tools/make_showcase.py</code></span>
  </div>
</div></footer>

<div id="lb"><span class="x">✕</span><img alt=""></div>
<script>
// 灯箱
(function(){
  var lb=document.getElementById('lb'), im=lb.querySelector('img');
  document.querySelectorAll('figure img').forEach(function(g){
    g.addEventListener('click',function(){ im.src=g.src; im.alt=g.alt; lb.classList.add('on'); });
  });
  lb.addEventListener('click',function(){ lb.classList.remove('on'); });
  document.addEventListener('keydown',function(e){ if(e.key==='Escape') lb.classList.remove('on'); });
})();

// 目录高亮
(function(){
  var links=[].slice.call(document.querySelectorAll('nav a'));
  var secs=links.map(function(a){ return document.querySelector(a.getAttribute('href')); });
  function sync(){
    var y=window.scrollY+120, idx=0;
    secs.forEach(function(s,i){ if(s && s.offsetTop<=y) idx=i; });
    links.forEach(function(a,i){ a.classList.toggle('on', i===idx); });
  }
  window.addEventListener('scroll',sync,{passive:true}); sync();
})();

// 进场（先确认浏览器真的支持，再开启初始隐藏，避免无 JS / 不支持时页面全空）
(function(){
  if(!('IntersectionObserver' in window)) return;
  document.body.classList.add('js-anim');
  var io=new IntersectionObserver(function(es){
    es.forEach(function(e){ if(e.isIntersecting){ e.target.classList.add('in'); io.unobserve(e.target); } });
  },{threshold:.06,rootMargin:'0px 0px -40px 0px'});
  document.querySelectorAll('.reveal').forEach(function(el){ io.observe(el); });
  // 兜底：3 秒后仍未进场的直接显示（防止某些环境下回调不触发）
  setTimeout(function(){
    document.querySelectorAll('.reveal:not(.in)').forEach(function(el){
      var r=el.getBoundingClientRect();
      if(r.top < window.innerHeight*1.5) el.classList.add('in');
    });
  },3000);
})();
</script>
</body>
</html>
"""

for k, v in TOKENS.items():
    HTML = HTML.replace(k, v)

with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    f.write(HTML)

# 中文名跳转页：GitHub Pages 用 index.html，本地双击中文名也能进去
with open(ALIAS, "w", encoding="utf-8", newline="\n") as f:
    f.write(
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        "<title>项目展示</title>"
        '<meta http-equiv="refresh" content="0; url=index.html">'
        '<style>body{font:15px -apple-system,"Microsoft YaHei",sans-serif;'
        "display:flex;height:100vh;margin:0;align-items:center;"
        "justify-content:center;color:#39424d}a{color:#2f6fed}</style>"
        "</head><body><p>正在打开项目展示…如未跳转请点 "
        '<a href="index.html">这里</a>。</p></body></html>'
    )

print("written:", OUT)
print("alias  :", ALIAS)
print("size: %.1f KB" % (os.path.getsize(OUT) / 1024.0))

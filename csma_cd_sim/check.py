# -*- coding: utf-8 -*-
"""报告自检：结构对不对、表格数字跟 CSV 对不对得上。

    python check.py numbers   # 从 CSV 导出报告要引用的关键数字（写报告时照着抄）
    python check.py report    # 打开 DOCX 逐项核对结构、图表题、表5 数字

报告里每一个数字都必须能追溯到 results/ 下的 CSV。手抄数字最容易出错，
所以这两步是配套的：先 numbers 导出一份"权威数字"，再 report 反向核对
生成出来的 DOCX 有没有抄错。
"""
import csv
import io
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "results")
DOC = os.path.abspath(os.path.join(
    HERE, "..", "网络技术综合实习报告-选题11-CSMA-CD退避算法AI优化.docx"))

PICKS = [(5, 1.2), (5, 2.0), (10, 1.2), (10, 2.5),
         (20, 2.0), (20, 2.5), (50, 2.0), (50, 2.5)]


def load(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------- numbers：导出权威数字 ----------------

def cmd_numbers():
    rows = load("sweep_results.csv")

    def get(st, N, G):
        r = next(x for x in rows
                 if x["strategy"] == st and int(x["N"]) == N
                 and abs(float(x["G"]) - G) < 1e-6)
        return (float(r["utilization"]), float(r["coll_per_frame"]),
                float(r["drop_rate"]))

    print("== 三策略关键点（S / 冲突率 / 丢帧率）==")
    print("%-4s %-5s %22s %22s %22s %8s" %
          ("N", "G", "BEB", "AdaptiveV2", "QTable", "最优"))
    for N, G in PICKS:
        cells = []
        vals = {}
        for st in ("BEB", "AdaptiveV2", "QTable"):
            s, c, d = get(st, N, G)
            vals[st] = s
            cells.append("%6.3f/%4.2f/%5.3f" % (s, c, d))
        best = max(vals, key=vals.get)
        print("%-4d %-5.1f %22s %22s %22s %8s" %
              (N, G, cells[0], cells[1], cells[2], best))

    # V2 相对 BEB 的增益
    print("\n== AdaptiveV2 相对 BEB ==")
    gains = []
    for N in (5, 10, 20, 50):
        for G in (0.3, 0.5, 0.7, 1.0, 1.2, 1.5, 2.0, 2.5):
            b = get("BEB", N, G)[0]
            v = get("AdaptiveV2", N, G)[0]
            gains.append((v - b, N, G))
    gains.sort(reverse=True)
    for d, N, G in gains[:5]:
        print("  N=%-3d G=%-4.1f  %+.4f (%+.1f%%)" % (N, G, d, 100 * d / get("BEB", N, G)[0]))

    # QTable 相对 BEB
    print("\n== QTable 相对 BEB ==")
    for N in (5, 10, 20, 50):
        ds = []
        for G in (1.0, 1.5, 2.0, 2.5):
            b = get("BEB", N, G)[0]
            q = get("QTable", N, G)[0]
            ds.append("%+.4f" % (q - b))
        print("  N=%-3d  G=1.0/1.5/2.0/2.5 :" % N, " ".join(ds))

    # 三张对照 CSV
    cmp7 = load("compare7.csv")
    out = {}
    for r in cmp7:
        out[(r["strategy"], int(r["N"]), float(r["G"]))] = float(r["utilization"])
    print("\n== 七策略（compare7.csv）==")
    print("%-14s %10s %10s %10s %10s %10s %10s %10s" %
          ("场景", "BEB", "V2", "QTable", "MLP", "Fix4", "Fix8", "Fix16"))
    for N, G in PICKS:
        vals = [out.get((s, N, G), float("nan")) for s in
                ("BEB", "AdaptiveV2", "QTable", "MLP", "Fixed4", "Fixed8", "Fixed16")]
        print("N=%-3d G=%-4.1f " % (N, G) +
              " ".join("%10.4f" % v for v in vals))

    print("\n== MLP / 蒸馏 对比（mlp_eval.csv vs expert_eval.csv）==")
    mlp = {(int(r["N"]), float(r["G"])): float(r["utilization"])
           for r in load("mlp_eval.csv")}
    exp = {(int(r["N"]), float(r["G"])): float(r["utilization"])
           for r in load("expert_eval.csv")}
    print("%-14s %10s %10s" % ("场景", "解析MLP", "蒸馏专家"))
    for N in (5, 10, 20, 50):
        for G in (1.0, 2.0, 2.5):
            if (N, G) in mlp and (N, G) in exp:
                print("N=%-3d G=%-4.1f %10.4f %10.4f" % (N, G, mlp[(N, G)], exp[(N, G)]))


# ---------------- report：核对 DOCX ----------------

def cmd_report():
    from docx import Document

    d = Document(DOC)
    paras = d.paragraphs
    print("段落数:", len(paras), "| 表格数:", len(d.tables),
          "| 图片数:", len(d.inline_shapes))

    print("\n图表题:")
    for p in paras:
        t = p.text.strip()
        if len(t) < 60 and t.startswith(("图1", "图2", "图3", "图4",
                                         "表1", "表2", "表3", "表4", "表5", "表6")):
            print("   ", t)

    txts = "\n".join(p.text for p in paras)
    need = ["摘要", "关键字", "1  引言", "2  总体设计", "3  详细设计",
            "3.3  AI 增强策略一", "3.4  AI 增强策略二", "3.5  AI 增强策略三",
            "3.6  诚实基线", "3.7  退避窗口的实测量", "4  总结",
            "4.2  AI 在哪里有效", "4.3  改进的方法", "参 考 文 献"]
    print("\n小节检查:")
    for k in need:
        print("   %-24s %s" % (k, "OK" if k in txts else "缺失"))

    for i, t in enumerate(d.tables):
        tag = "封面评分表" if i == 0 else "正文表%d" % i
        print("\n[%s] %d行 x %d列" % (tag, len(t.rows), len(t.columns)))
        print("   表头:", [c.text for c in t.rows[0].cells])
        print("   首行:", [c.text for c in t.rows[1].cells])

    # 表5 与 compare7.csv 逐格比对（d.tables[0] 是封面评分表，正文表格从 1 起）
    print("\n表5 与 compare7.csv 对照:")
    ref = {(r["strategy"], int(r["N"]), float(r["G"])): float(r["utilization"])
           for r in load("compare7.csv")}
    t5 = d.tables[5]
    cols = ["BEB", "AdaptiveV2", "QTable", "MLP",
            "Fixed4", "Fixed8", "Fixed16"]
    bad = 0
    for r in t5.rows[1:]:
        cells = [c.text for c in r.cells]
        scen = cells[0].replace("N=", "").replace("G=", "").replace(" ", "").split(",")
        N, G = int(scen[0]), float(scen[1])
        for j, s in enumerate(cols, 1):
            want = ref.get((s, N, G))
            got = float(cells[j])
            if want is not None and abs(want - got) > 0.0006:
                print("   差异 %s N=%d G=%.1f: 报告 %.4f vs CSV %.4f"
                      % (s, N, G, got, want))
                bad += 1
    print("   表5 与 CSV 不符项:", bad)

    # 表3（S/D 双列）与 table3.csv 逐格比对，S 和 D 都查
    print("\n表3 与 table3.csv 对照:")
    ref3 = {}
    for r in load("table3.csv"):
        ref3[(r["strategy"], int(r["N"]), float(r["G"]))] = (
            float(r["utilization"]), float(r["drop_rate"]))
    t3 = d.tables[3]
    cols3 = ["BEB", "AdaptiveV2", "QTable", "MLP", "Fixed4", "Fixed16"]
    bad3 = 0
    for r in t3.rows[1:]:
        cells = [c.text for c in r.cells]
        scen = cells[0].replace("N=", "").replace("G=", "").replace(" ", "").split(",")
        N, G = int(scen[0]), float(scen[1])
        for j, s in enumerate(cols3, 1):
            cell = cells[j]
            if "/" not in cell:
                continue
            sv, dv = [x.strip() for x in cell.split("/")]
            if sv in ("—", "-") or dv in ("—", "-"):
                continue
            want = ref3.get((s, N, G))
            if want is None:
                continue
            if abs(float(sv) - want[0]) > 0.0006:
                print("   S 差异 %s N=%d G=%.1f: 报告 %s vs CSV %.4f"
                      % (s, N, G, sv, want[0]))
                bad3 += 1
            if abs(float(dv.rstrip("%")) / 100.0 - want[1]) > 0.0006:
                print("   D 差异 %s N=%d G=%.1f: 报告 %s vs CSV %.2f%%"
                      % (s, N, G, dv, want[1] * 100))
                bad3 += 1
    print("   表3 与 CSV 不符项:", bad3)

    # 表2（随机化消融）与 ab_random.csv 比对
    print("\n表2 与 ab_random.csv 对照:")
    ref2 = {(int(r["N"]), float(r["G"])): r for r in load("ab_random.csv")}
    t2 = d.tables[2]
    cols2 = ["QTable", "PureRand", "Fixed16", "BEB"]
    bad2 = 0
    for r in t2.rows[1:]:
        cells = [c.text for c in r.cells]
        scen = cells[0].replace("N=", "").replace("G=", "").replace(" ", "").split(",")
        N, G = int(scen[0]), float(scen[1])
        want = ref2.get((N, G))
        if not want:
            continue
        for j, s in enumerate(cols2, 1):
            if abs(float(cells[j]) - float(want[s])) > 0.0006:
                print("   差异 %s N=%d G=%.1f: 报告 %s vs CSV %s"
                      % (s, N, G, cells[j], want[s]))
                bad2 += 1
    print("   表2 与 CSV 不符项:", bad2)

    # 表4（窗口实测）与 ab_window.csv 比对
    print("\n表4 与 ab_window.csv 对照:")
    ref4 = {(r["strategy"], int(r["N"]), float(r["G"])): float(r["mean_window"])
            for r in load("ab_window.csv")}
    t4 = d.tables[4]
    bad4 = 0
    for r in t4.rows[1:]:
        cells = [c.text for c in r.cells]
        scen = cells[0].replace("N=", "").replace("G=", "").replace(" ", "").split(",")
        N, G = int(scen[0]), float(scen[1])
        for j, s in enumerate(["BEB", "AdaptiveV2", "QTable", "MLP"], 1):
            want = ref4.get((s, N, G))
            if want is not None and abs(float(cells[j]) - want) > 0.06:
                print("   差异 %s N=%d G=%.1f: 报告 %s vs CSV %.2f"
                      % (s, N, G, cells[j], want))
                bad4 += 1
    print("   表4 与 CSV 不符项:", bad4)

    # 表6（采样对比）与 ab_sampling.csv 比对
    print("\n表6 与 ab_sampling.csv 对照:")
    ref6 = {(int(r["N"]), float(r["G"])): r for r in load("ab_sampling.csv")}
    t6 = d.tables[6]
    bad6 = 0
    for r in t6.rows[1:]:
        cells = [c.text for c in r.cells]
        scen = cells[0].replace("N=", "").replace("G=", "").replace(" ", "").split(",")
        N, G = int(scen[0]), float(scen[1])
        want = ref6.get((N, G))
        if not want:
            continue
        for j, k in ((1, "sample_T03"), (2, "argmax")):
            if abs(float(cells[j]) - float(want[k])) > 0.0006:
                print("   差异 %s N=%d G=%.1f: 报告 %s vs CSV %s"
                      % (k, N, G, cells[j], want[k]))
                bad6 += 1
    print("   表6 与 CSV 不符项:", bad6)

    print("\n摘要关键数字:")
    for k in ["0.896", "7.8%", "8.9%", "96%~99.5%", "4-16-11", "267"]:
        print("   %-10s %s" % (k, "OK" if k in txts else "缺失"))


TASKS = {"numbers": cmd_numbers, "report": cmd_report}

if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else "numbers"
    if want in TASKS:
        TASKS[want]()
    else:
        print("可用：", ", ".join(TASKS))

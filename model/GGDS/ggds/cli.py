"""命令行入口：
  python -m ggds profile   --input data.xls --config configs/fund.yaml
  python -m ggds synth     --input data.xls --config configs/fund.yaml --n 10000 --out out/synthetic.xlsx
  python -m ggds sample    --model out/model.pkl --n 5000 --out out/more.xlsx
  python -m ggds benchmark --input data.xls --config configs/fund.yaml --n 5000 --report out/report.html
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np

from .baselines import GaussianCopulaSampler, IndependentSampler
from .config import load_config
from .evaluate import Evaluator, render_report
from .io import read_table, write_table
from .synthesizer import GraphGuidedSynthesizer


def _cfg(args):
    over = {"seed": args.seed} if getattr(args, "seed", None) is not None else None
    return load_config(args.config, over)


def cmd_profile(args):
    cfg = _cfg(args)
    df = read_table(args.input)
    m = GraphGuidedSynthesizer(cfg).fit(df)
    st = m.graph.stats(m.real, cfg["evaluation"].get("homophily_cols", []))
    print(json.dumps(st, ensure_ascii=False, indent=2))
    print("真实数据约束检查:", json.dumps(m.constraints.check(m.real), ensure_ascii=False))


def cmd_synth(args):
    cfg = _cfg(args)
    df = read_table(args.input)
    print(f"读取 {args.input}: {df.shape}")
    m = GraphGuidedSynthesizer(cfg).fit(df)
    syn, prov = m.sample(args.n, return_provenance=True)
    write_table(syn, args.out)
    base = os.path.splitext(args.out)[0]
    prov.to_csv(base + "_provenance.csv", index=False, encoding="utf-8-sig")
    print(f"合成数据 → {args.out}\n溯源信息 → {base}_provenance.csv")
    chk = m.constraints.check(syn)
    print("约束检查:", json.dumps({k: round(v, 4) for k, v in chk.items()}, ensure_ascii=False))
    if args.graph_out:
        el = m.graph.edge_list(m.real[m.schema.cols("id")[0]].to_numpy() if m.schema.cols("id") else np.arange(len(m.real)))
        el.to_csv(args.graph_out, index=False, encoding="utf-8-sig")
        print(f"图边表 → {args.graph_out}（{len(el)} 条边）")
    if args.model_out:
        m.save(args.model_out)
        print(f"模型 → {args.model_out}")


def cmd_sample(args):
    m = GraphGuidedSynthesizer.load(args.model)
    if args.seed is not None:
        m.rng = np.random.default_rng(args.seed)
    syn, prov = m.sample(args.n, return_provenance=True)
    write_table(syn, args.out)
    prov.to_csv(os.path.splitext(args.out)[0] + "_provenance.csv", index=False, encoding="utf-8-sig")
    print(f"合成数据 → {args.out}")


def cmd_benchmark(args):
    cfg = _cfg(args)
    df = read_table(args.input).reset_index(drop=True)
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(df))
    k = int(len(df) * (1 - cfg["evaluation"]["holdout"]))
    train, test = df.iloc[perm[:k]].reset_index(drop=True), df.iloc[perm[k:]].reset_index(drop=True)
    print(f"训练集 {len(train)}，留出集 {len(test)}，每种方法合成 {args.n} 条")

    main = GraphGuidedSynthesizer(cfg, verbose=True).fit(train)
    knn_cfg = copy.deepcopy(cfg)
    knn_cfg["graph"]["relations"] = [{"type": "knn", "k": 15, "metric": "cosine", "weight": 1.0}]
    knn_cfg["synth"]["privacy_guard"] = {"enabled": False}
    noguard_cfg = copy.deepcopy(cfg)
    noguard_cfg["synth"]["privacy_guard"] = {"enabled": False}
    variants = [
        ("独立边缘采样", lambda: IndependentSampler(cfg).fit(train)),
        ("高斯Copula(无图)", lambda: GaussianCopulaSampler(cfg).fit(train)),
        ("随机配对插值·全局(无图)", lambda: GraphGuidedSynthesizer(cfg, "random_global", verbose=False).fit(train)),
        ("随机配对插值·同类(无图)", lambda: GraphGuidedSynthesizer(cfg, "random_same", verbose=False).fit(train)),
        ("GGDS·单一KNN图", lambda: GraphGuidedSynthesizer(knn_cfg, verbose=False).fit(train)),
        ("GGDS·多关系融合图(无隐私守卫)", lambda: GraphGuidedSynthesizer(noguard_cfg, verbose=False).fit(train, graph=main.graph)),
        ("GGDS·多关系融合图+隐私守卫", lambda: main),
    ]
    ev = Evaluator(cfg, main.schema, train, test, encoder=main.encoder, train_graph=main.graph)
    results = []
    for name, make in variants:
        t = time.time()
        model = make()
        syn = model.sample(args.n)
        r = ev.evaluate(syn, name)
        r["time_s"] = round(time.time() - t, 1)
        results.append(r)
        f = r["fidelity"]
        print(f"  {name:26s} KS={f['数值边缘KS均值']:.3f} AUC={f['判别器AUC']:.3f} "
              f"违反={r['constraints']['任一约束违反']:.2%} 一致性={np.mean(list(r['consistency'].values())):.3f} "
              f"TSTR/TRTR={np.mean(list(r['utility']['TSTR/TRTR'].values())):.3f} "
              f"Coverage={r['diversity']['Coverage']:.3f} DCR比={r['privacy']['DCR比值']:.2f} ({r['time_s']}s)")
    gstats = main.graph.stats(train, cfg["evaluation"].get("homophily_cols", []))
    meta = {"数据": os.path.basename(args.input), "训练/留出": f"{len(train)}/{len(test)}",
            "每法合成条数": args.n, "随机种子": cfg["seed"]}
    render_report(results, gstats, main.schema.summary(), args.report, "GGDS·多关系融合图+隐私守卫", meta)
    js = os.path.splitext(args.report)[0] + ".json"
    with open(js, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "graph": gstats, "results": results}, f, ensure_ascii=False, indent=1, default=float)
    print(f"评估报告 → {args.report}\n指标明细 → {js}")


def _w(s) -> int:
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(s))


def _pad(s, w: int, right: bool = True) -> str:
    """按终端显示宽度补齐（中文按 2 列计）。"""
    s = str(s)
    fill = " " * max(w - _w(s), 0)
    return fill + s if right else s + fill


def _split(cfg, df):
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(df))
    k = int(len(df) * (1 - cfg["evaluation"]["holdout"]))
    return df.iloc[perm[:k]].reset_index(drop=True), df.iloc[perm[k:]].reset_index(drop=True)


def _ms(vals):
    v = np.asarray(vals, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def cmd_graph_stats(args):
    from .baselines import GaussianCopulaSampler, IndependentSampler
    from .graph_metrics import compare_graphs, structure_stats
    cfg = _cfg(args)
    df = read_table(args.input)
    print(f"[图关键统计特征] 输入 {os.path.basename(args.input)}：{len(df)} 个节点（基金），建图规则 {len(cfg['graph']['relations'])} 类关系")
    m = GraphGuidedSynthesizer(cfg, verbose=False).fit(df)
    st_r = structure_stats(m.graph.W)
    print(f"  真实图：节点 {st_r['nodes']}，边 {st_r['edges']}，平均度 {st_r['avg_degree']:.2f}，最大度 {st_r['max_degree']}，"
          f"平均聚类系数 {st_r['avg_clustering']:.4f}")
    n = args.n or len(df)
    keys = ["JSD", "S_degree", "TVD", "max_degree_dev", "clustering_diff", "core_cv_dev", "S_struct", "S_div"]
    rows, first = [], None
    widths = [4, 8, 8, 7, 12, 10, 14, 9, 13, 9, 7]
    heads = ["种子", "JSD", "S=1-JSD", "TVD", "最大度(合成)", "最大度偏差", "聚类系数(合成)", "聚类差异", "稳固性CV差值",
             "S_struct", "S_div"]
    print("  " + " ".join(_pad(h, w) for h, w in zip(heads, widths)))
    for s in range(args.seeds):
        m.rng = np.random.default_rng(100 + s)
        syn = m.sample(n)
        r = compare_graphs(cfg, m.encoder, m.real, syn, real_graph=m.graph, real_stats=st_r)
        rows.append({k: r[k] for k in keys} | {"syn_max_degree": r["syn"]["max_degree"],
                                                "syn_avg_clustering": r["syn"]["avg_clustering"],
                                                "syn_edges": r["syn"]["edges"], "syn_avg_degree": r["syn"]["avg_degree"],
                                                "homophily_syn": r["homophily_syn"], "modularity_syn": r["modularity_syn"]})
        cells = [s, f"{r['JSD']:.4f}", f"{r['S_degree']:.2%}", f"{r['TVD']:.4f}", r['syn']['max_degree'],
                 f"{r['max_degree_dev']:.4f}", f"{r['syn']['avg_clustering']:.4f}", f"{r['clustering_diff']:.4f}",
                 f"{r['core_cv_dev']:.4f}", f"{r['S_struct']:.4f}", f"{r['S_div']:.4f}"]
        print("  " + " ".join(_pad(c, w) for c, w in zip(cells, widths)))
        if first is None:
            first = r
            if args.out_dir:
                os.makedirs(args.out_dir, exist_ok=True)
                write_table(syn, os.path.join(args.out_dir, "synthetic_graph_nodes.xlsx"))
                el = r["_graph_syn"].edge_list(syn["id"].to_numpy())
                el.to_csv(os.path.join(args.out_dir, "synthetic_graph_edges.csv"), index=False, encoding="utf-8-sig")
                np.savez(os.path.join(args.out_dir, "graph_arrays.npz"), deg_real=r["_deg_real"], deg_syn=r["_deg_syn"],
                         core_real=r["_core_real"], core_syn=r["_core_syn"])
    summ = {k: _ms([row[k] for row in rows]) for k in rows[0]}
    print("  ------------------------------------------------------------------------------------------------")
    print(f"  {args.seeds} 个种子均值±标准差：JSD={summ['JSD'][0]:.4f}±{summ['JSD'][1]:.4f}（S={summ['S_degree'][0]:.2%}），"
          f"TVD={summ['TVD'][0]:.4f}，最大度偏差={summ['max_degree_dev'][0]:.4f}，聚类差异={summ['clustering_diff'][0]:.4f}")
    verdict = "通过" if max(row["JSD"] for row in rows) < 0.1 else "不通过"
    print(f"  判定：节点度分布 JSD 最大值 {max(row['JSD'] for row in rows):.4f} < 0.1 → {verdict}")
    out = {"n_real": len(df), "n_syn": n, "seeds": args.seeds, "real": st_r | {"degree": None, "core": None},
           "per_seed": rows, "summary": summ, "verdict": verdict,
           "seed0": {k: v for k, v in first.items() if not k.startswith("_")}}
    if args.baselines:
        print("  对照（同规模、同建图规则，种子0）：")
        base = {}
        avail = {"independent": ("独立边缘采样", lambda: IndependentSampler(cfg).fit(df)),
                 "copula": ("高斯Copula(无图)", lambda: GaussianCopulaSampler(cfg).fit(df)),
                 "random_same": ("随机配对插值·同类(无图)", lambda: GraphGuidedSynthesizer(cfg, "random_same", verbose=False).fit(df)),
                 "random_global": ("全局随机插值(无图)", lambda: GraphGuidedSynthesizer(cfg, "random_global", verbose=False).fit(df))}
        sel = [b.strip() for b in args.baselines.split(",")] if isinstance(args.baselines, str) else list(avail)
        for name, mk in [avail[b] for b in sel]:
            sb = mk().sample(n)
            rb = compare_graphs(cfg, m.encoder, m.real, sb, real_graph=m.graph, real_stats=st_r)
            base[name] = {k: rb[k] for k in keys} | {"syn_max_degree": rb["syn"]["max_degree"],
                                                     "syn_avg_clustering": rb["syn"]["avg_clustering"],
                                                     "homophily_syn": rb["homophily_syn"]}
            print(f"    {_pad(name, 26, False)} JSD={rb['JSD']:.4f} TVD={rb['TVD']:.4f} 最大度={rb['syn']['max_degree']} "
                  f"聚类系数={rb['syn']['avg_clustering']:.4f} 同配率={rb['homophily_syn']:.4f} S_div={rb['S_div']:.4f}")
        print(f"    {_pad('GGDS(本方法,种子0)', 26, False)} JSD={first['JSD']:.4f} TVD={first['TVD']:.4f} 最大度={first['syn']['max_degree']} "
              f"聚类系数={first['syn']['avg_clustering']:.4f} 同配率={first['homophily_syn']:.4f} S_div={first['S_div']:.4f}"
              f"  | 真实图 聚类系数={st_r['avg_clustering']:.4f} 同配率={first['homophily_real']:.4f}")
        out["baselines"] = base
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
        print(f"  结果 → {args.json}")


def cmd_downstream(args):
    from .downstream import run_downstream
    cfg = _cfg(args)
    df = read_table(args.input)
    train, test = _split(cfg, df)
    print(f"[下游检测] 任务：基金类型识别（{args.label}，{test[args.label].nunique()} 类）；XGBoost；"
          f"训练 {len(train)} / 真实测试 {len(test)}；每类真实 {args.k} 条；合成 {args.n_syn} 条；{args.seeds} 个种子")
    r = run_downstream(cfg, train, test, label=args.label, k_per_class=args.k, n_syn=args.n_syn, n_seeds=args.seeds)
    print("  ------------------------------------------------------------------------------------------")
    print(f"  {_pad('训练数据配置', 26, False)} {'Accuracy':>14} {'Macro-F1':>14} {'Weighted-F1':>14}")
    for g, v in r["summary"].items():
        f = lambda k: f"{v[k]['mean']:.3f}" + (f"±{v[k]['std']:.3f}" if v[k]['std'] > 0 else "      ")
        print(f"  {_pad(g, 26, False)} {f('Accuracy'):>14} {f('Macro-F1'):>14} {f('Weighted-F1'):>14}")
    for g, t in r["paired_vs_few"].items():
        mf = t["Macro-F1"]
        print(f"  {g} 相对③：Macro-F1 提升 {mf['mean_gain']:+.3f}，{mf['wins']}/{args.seeds} 个种子提升，Wilcoxon p={mf['p']:.4f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=1, default=float)
        print(f"  结果 → {args.json}")


def cmd_risk(args):
    from .risk import privacy_metrics, score_graph_risk
    cfg = _cfg(args)
    df = read_table(args.input)
    train, test = _split(cfg, df)
    gs_all = json.load(open(args.graph_json, encoding="utf-8"))
    gs = {k: v[0] for k, v in gs_all["summary"].items()}
    ds = json.load(open(args.downstream_json, encoding="utf-8")) if args.downstream_json else None
    print(f"[风险指标] 图结构数据：基金关系图；隐私度量在 训练 {len(train)} / 留出 {len(test)} 划分上进行")
    m = GraphGuidedSynthesizer(cfg, verbose=False).fit(train)
    syn = m.sample(args.n)
    pv = privacy_metrics(m.encoder, train, test, syn, seed=cfg["seed"])
    rs = score_graph_risk(gs, pv, ds)
    print("  原始观测：")
    for k, v in rs["raw_outputs"].items():
        print(f"    {_pad(k, 24, False)} {v:.4f}")
    print(f"    DCR中位数 合成→训练 {pv['DCR中位数(合成→训练)']:.4f} / 留出→训练 {pv['DCR中位数(留出→训练)']:.4f}"
          f"（比值 {pv['DCR比值']:.3f}）")
    print(f"    MIA AUC 最近距离攻击 {pv['MIA_AUC_最近距离']:.4f}，5近邻攻击 {pv['MIA_AUC_5近邻']:.4f}，"
          f"95%CI [{pv['MIA_AUC_95%CI'][0]:.3f}, {pv['MIA_AUC_95%CI'][1]:.3f}]")
    print("  二级维度风险分：")
    for k, v in rs["secondary"].items():
        tag = "（新增）" if k in ("距离隐私", "攻击抵抗") else ""
        print(f"    {_pad(k + tag, 24, False)} {v:.4f}")
    print("  一级维度风险分：")
    for k, v in rs["primary"].items():
        print(f"    {_pad(k, 30, False)} {v:.4f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"privacy": pv, "score": rs}, f, ensure_ascii=False, indent=1, default=float)
        print(f"  结果 → {args.json}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="ggds", description="图引导数据合成（Graph-Guided Data Synthesis）")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("profile", help="推断数据模式并构建图，打印统计")
    a.add_argument("--input", required=True); a.add_argument("--config"); a.add_argument("--seed", type=int)
    a.set_defaults(func=cmd_profile)
    a = sub.add_parser("synth", help="拟合并合成")
    a.add_argument("--input", required=True); a.add_argument("--config"); a.add_argument("--n", type=int, default=5000)
    a.add_argument("--out", required=True); a.add_argument("--graph-out"); a.add_argument("--model-out")
    a.add_argument("--seed", type=int)
    a.set_defaults(func=cmd_synth)
    a = sub.add_parser("sample", help="用已保存模型继续合成")
    a.add_argument("--model", required=True); a.add_argument("--n", type=int, default=5000)
    a.add_argument("--out", required=True); a.add_argument("--seed", type=int)
    a.set_defaults(func=cmd_sample)
    a = sub.add_parser("benchmark", help="基线与消融对比评估，输出 HTML 报告")
    a.add_argument("--input", required=True); a.add_argument("--config"); a.add_argument("--n", type=int, default=5000)
    a.add_argument("--report", default="out/report.html"); a.add_argument("--seed", type=int)
    a.set_defaults(func=cmd_benchmark)
    a = sub.add_parser("graph-stats", help="图关键统计特征：节点度分布JSD/TVD、最大度、聚类系数等（多种子）")
    a.add_argument("--input", required=True); a.add_argument("--config"); a.add_argument("--n", type=int)
    a.add_argument("--seeds", type=int, default=10); a.add_argument("--json"); a.add_argument("--out-dir")
    a.add_argument("--baselines", nargs="?", const="independent,copula,random_same,random_global",
                   help="对照方法，逗号分隔：independent,copula,random_same,random_global")
    a.add_argument("--seed", type=int)
    a.set_defaults(func=cmd_graph_stats)
    a = sub.add_parser("downstream", help="下游检测效果（全量真实/纯合成/少量真实/混合）")
    a.add_argument("--input", required=True); a.add_argument("--config"); a.add_argument("--label", default="cib_lv1_nm")
    a.add_argument("--k", type=int, default=10); a.add_argument("--n-syn", type=int, default=5000)
    a.add_argument("--seeds", type=int, default=10); a.add_argument("--json"); a.add_argument("--seed", type=int)
    a.set_defaults(func=cmd_downstream)
    a = sub.add_parser("risk", help="图结构数据风险指标核算（含距离隐私、攻击抵抗）")
    a.add_argument("--input", required=True); a.add_argument("--config"); a.add_argument("--graph-json", required=True)
    a.add_argument("--downstream-json"); a.add_argument("--n", type=int, default=5000); a.add_argument("--json")
    a.add_argument("--seed", type=int)
    a.set_defaults(func=cmd_risk)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

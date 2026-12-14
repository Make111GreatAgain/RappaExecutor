"""合成数据评估：六个维度
  1 保真度   数值边缘 KS、类别边缘 TVD、缺失率误差、Spearman 相关矩阵误差、类别-数值关联(η²)误差、
             判别器 AUC（C2ST，越接近 0.5 越好）
  2 一致性   约束违反率；标签-特征一致性（真实数据训练的分类器在合成数据上能否认出其标签）
  3 效用     TSTR：合成数据训练 → 真实测试集 macro-F1，对比 TRTR
  4 隐私     DCR：合成样本到训练集最近距离 vs 留出集到训练集最近距离；精确复制率
  5 多样性   Density / Coverage（Naeem et al., 2020）
  6 图结构   合成数据 KNN 图同配率 vs 真实；社区分布 TVD
"""
from __future__ import annotations

import html
import json
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, pairwise_distances, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from .constraints import ConstraintEngine
from .encoder import MixedEncoder, date_to_num
from .graph import GraphBuilder, edge_homophily
from .schema import Schema


def _hgb(it: int = 200) -> HistGradientBoostingClassifier:
    # L2 正则可避免稀有类别导致的多分类梯度提升数值发散
    return HistGradientBoostingClassifier(max_iter=it, random_state=0, l2_regularization=1.0)


def _num_features(df: pd.DataFrame, schema: Schema) -> np.ndarray:
    cols = schema.cols("date") + schema.cols("numeric")
    X = np.empty((len(df), len(cols)))
    for j, c in enumerate(cols):
        X[:, j] = date_to_num(df[c]) if schema.roles[c] == "date" else pd.to_numeric(df[c], errors="coerce")
    return np.where(np.isfinite(X), X, np.nan)


def _cat_codes(df: pd.DataFrame, cols: List[str], ref: pd.DataFrame) -> np.ndarray:
    out = np.empty((len(df), len(cols)))
    for j, c in enumerate(cols):
        cats = {v: i for i, v in enumerate(ref[c].astype(str).value_counts().index)}
        out[:, j] = df[c].astype(str).map(cats).fillna(-1).to_numpy()
    return out


class Evaluator:
    def __init__(self, cfg: Dict, schema: Schema, train: pd.DataFrame, test: pd.DataFrame,
                 encoder: MixedEncoder = None, train_graph=None):
        self.cfg, self.schema = cfg, schema
        self.train, self.test = train.reset_index(drop=True), test.reset_index(drop=True)
        self.ecfg = cfg["evaluation"]
        self.enc = encoder or MixedEncoder(schema, cfg).fit(self.train)
        self.ce = ConstraintEngine(cfg, schema, self.train)
        self.E_tr = self.enc.embed(self.train)
        self.E_te = self.enc.embed(self.test)
        self.nn_tr = NearestNeighbors(n_neighbors=1).fit(self.E_tr)
        self.dcr_holdout = self.nn_tr.kneighbors(self.E_te)[0].ravel()
        self.labels = [c for c in self.ecfg["label_cols"] if c in train.columns]
        self.Xtr, self.Xte = _num_features(self.train, schema), _num_features(self.test, schema)
        self.trtr, self.real_models = {}, {}
        for lab in self.labels:
            clf = _hgb()
            clf.fit(self.Xtr, self.train[lab].astype(str))
            self.real_models[lab] = clf
            pr = clf.predict(self.Xte)
            self.trtr[lab] = f1_score(self.test[lab].astype(str), pr, average="weighted")
            self.trtr_macro = getattr(self, "trtr_macro", {})
            self.trtr_macro[lab] = f1_score(self.test[lab].astype(str), pr, average="macro")
        self.train_graph = train_graph
        if train_graph is not None:
            self.nn_tr_comm = train_graph.communities
        self.knn_rel = [{"type": "knn", "k": 10, "metric": "cosine", "weight": 1.0}]
        self.real_knn_h = self._knn_homophily(self.test, self.E_te)

    # ------------------------------------------------------------------
    def _knn_homophily(self, df, E):
        g = GraphBuilder(self.cfg).build(df, E, relations=self.knn_rel, verbose=False, community=False)
        return {c: edge_homophily(g.W, df[c].astype(str).to_numpy())["edge_homophily"]
                for c in self.ecfg.get("homophily_cols", []) if c in df.columns}

    def evaluate(self, syn: pd.DataFrame, name: str = "synthetic") -> Dict:
        rng = np.random.default_rng(0)
        m = min(len(syn), self.ecfg.get("max_eval_rows", 6000))
        syn = syn.iloc[rng.permutation(len(syn))[:m]].reset_index(drop=True)
        s, tr = self.schema, self.train
        res: Dict = {"name": name, "n": int(len(syn))}
        num = s.cols("numeric")
        cats = s.cols("categorical")

        # ---------- 1. 保真度 ----------
        ks = {}
        for c in num:
            a, b = tr[c].dropna().to_numpy(), pd.to_numeric(syn[c], errors="coerce").dropna().to_numpy()
            ks[c] = float(stats.ks_2samp(a, b).statistic) if len(a) and len(b) else 1.0
        tvd = {}
        for c in cats:
            p = tr[c].astype(str).value_counts(normalize=True)
            q = syn[c].astype(str).value_counts(normalize=True)
            tvd[c] = float(0.5 * p.subtract(q, fill_value=0).abs().sum())
        miss = float(np.mean([abs(tr[c].isna().mean() - syn[c].isna().mean()) for c in tr.columns]))
        rs = tr[num].corr(method="spearman").to_numpy()
        ss = syn[num].apply(pd.to_numeric, errors="coerce").corr(method="spearman").to_numpy()
        corr_err = float(np.nanmean(np.abs(rs - ss)))
        eta_err = []
        for lab in self.labels:
            for c in num:
                eta_err.append(abs(_eta2(tr[lab], tr[c]) - _eta2(syn[lab], pd.to_numeric(syn[c], errors="coerce"))))
        res["fidelity"] = {
            "数值边缘KS均值": float(np.mean(list(ks.values()))),
            "类别边缘TVD均值": float(np.mean(list(tvd.values()))),
            "缺失率误差": miss,
            "Spearman相关误差": corr_err,
            "类别-数值关联误差": float(np.mean(eta_err)) if eta_err else float("nan"),
            "判别器AUC": self._c2st(syn),
        }
        res["per_column_ks"] = ks
        res["per_column_tvd"] = tvd

        # ---------- 2. 一致性 ----------
        res["constraints"] = self.ce.check(syn)
        Xs = _num_features(syn, s)
        res["consistency"] = {lab: float((self.real_models[lab].predict(Xs) == syn[lab].astype(str)).mean())
                              for lab in self.labels}
        # ---------- 3. 效用 ----------
        tstr, tstr_m = {}, {}
        for lab in self.labels:
            y = syn[lab].astype(str)
            if y.nunique() < 2:
                tstr[lab] = tstr_m[lab] = 0.0
                continue
            clf = _hgb().fit(Xs, y)
            pr = clf.predict(self.Xte)
            tstr[lab] = float(f1_score(self.test[lab].astype(str), pr, average="weighted"))
            tstr_m[lab] = float(f1_score(self.test[lab].astype(str), pr, average="macro"))
        res["utility"] = {"TSTR": tstr, "TRTR": {k: float(v) for k, v in self.trtr.items()},
                          "TSTR/TRTR": {k: tstr[k] / self.trtr[k] for k in tstr},
                          "TSTR_macroF1": tstr_m, "TRTR_macroF1": {k: float(v) for k, v in self.trtr_macro.items()}}
        # ---------- 4. 隐私 ----------
        Es = self.enc.embed(syn)
        dcr = self.nn_tr.kneighbors(Es)[0].ravel()
        Xr = _num_features(tr, s)
        key = lambda X: set(map(tuple, np.round(np.nan_to_num(X, nan=-999), 6)))
        exact = len(key(Xs) & key(Xr)) / len(syn)
        res["privacy"] = {
            "DCR中位数(合成→训练)": float(np.median(dcr)),
            "DCR中位数(留出→训练)": float(np.median(self.dcr_holdout)),
            "DCR比值": float(np.median(dcr) / max(np.median(self.dcr_holdout), 1e-12)),
            "DCR<留出5%分位占比": float((dcr < np.quantile(self.dcr_holdout, 0.05)).mean()),
            "数值精确复制率": float(exact),
        }
        # ---------- 5. 多样性 ----------
        res["diversity"] = _density_coverage(self.E_te, Es[: len(self.E_te)], k=5)
        # ---------- 6. 图结构 ----------
        gs = {"KNN同配率(合成)": self._knn_homophily(syn, Es), "KNN同配率(真实留出)": self.real_knn_h}
        if self.train_graph is not None:
            idx = self.nn_tr.kneighbors(Es)[1].ravel()
            cs = self.nn_tr_comm[idx]
            K = int(self.nn_tr_comm.max()) + 1
            p = np.bincount(self.nn_tr_comm, minlength=K) / len(self.nn_tr_comm)
            q = np.bincount(cs, minlength=K) / len(cs)
            gs["社区分布TVD"] = float(0.5 * np.abs(p - q).sum())
        res["graph"] = gs
        return res

    def _c2st(self, syn: pd.DataFrame) -> float:
        rng = np.random.default_rng(1)
        m = min(len(syn), len(self.train))
        r = self.train.iloc[rng.permutation(len(self.train))[:m]]
        cats = [b[0] for b in self.schema.blocks]
        f = lambda d: np.hstack([_num_features(d, self.schema), _cat_codes(d, cats, self.train)])
        X = np.vstack([f(r), f(syn.iloc[:m])])
        y = np.r_[np.zeros(m), np.ones(m)]
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
        clf = _hgb(150).fit(Xa, ya)
        return float(roc_auc_score(yb, clf.predict_proba(Xb)[:, 1]))


def _eta2(cat: pd.Series, x: pd.Series) -> float:
    d = pd.DataFrame({"c": cat.astype(str).to_numpy(), "x": pd.to_numeric(x, errors="coerce").to_numpy()}).dropna()
    d = d[np.isfinite(d.x)]
    if len(d) < 10:
        return 0.0
    d["x"] = d.x.rank()  # 秩化，抗极端值
    gm = d.groupby("c").x.agg(["mean", "count"])
    sb = (gm["count"] * (gm["mean"] - d.x.mean()) ** 2).sum()
    st = ((d.x - d.x.mean()) ** 2).sum()
    return float(sb / st) if st > 0 else 0.0


def _density_coverage(real: np.ndarray, fake: np.ndarray, k: int = 5) -> Dict[str, float]:
    nn = NearestNeighbors(n_neighbors=k + 1).fit(real)
    radii = nn.kneighbors(real)[0][:, -1]
    nf = NearestNeighbors(n_neighbors=1).fit(fake)
    cov = (nf.kneighbors(real)[0].ravel() < radii).mean()
    # density：每个合成样本落在多少个真实样本的 k 近邻球内
    cnt = 0
    for s in range(0, len(fake), 1000):
        D = pairwise_distances(fake[s:s + 1000], real)
        cnt += int((D < radii[None, :]).sum())
    return {"Density": float(cnt / (k * len(fake))), "Coverage": float(cov)}


# ======================================================================
#  HTML 报告
# ======================================================================
_CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666;
--grid:#e4e4e0;--series-1:#257de0;--series-2:#f47230;--good:#008a17;--bad:#ec4647;
font-family:-apple-system,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;color:var(--text-primary);
background:var(--surface-1);max-width:1180px;margin:0 auto;padding:28px 24px 60px;line-height:1.55}
@media (prefers-color-scheme:dark){.viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#333;--series-1:#338ced;--series-2:#e76624;--good:#0aac23;--bad:#eb6263}}
body{margin:0;background:var(--surface-1)}
h1{font-size:24px;margin:0 0 6px}h2{font-size:18px;margin:34px 0 10px;padding-top:8px;border-top:1px solid var(--grid)}
h3{font-size:15px;margin:18px 0 6px}.sub{color:var(--text-secondary);font-size:13px}
table{border-collapse:collapse;font-size:13px;margin:8px 0;width:100%}
th,td{border-bottom:1px solid var(--grid);padding:6px 8px;text-align:right;white-space:nowrap}
th{white-space:normal;vertical-align:bottom;min-width:64px}.scroll{overflow-x:auto}
th:first-child,td:first-child{text-align:left}th{color:var(--text-secondary);font-weight:600;background:var(--surface-2)}
td.best{font-weight:700}.note{font-size:12px;color:var(--text-secondary)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(400px,1fr));gap:18px}
.card{background:var(--surface-2);border-radius:8px;padding:12px 14px}
.card h4{margin:0 0 2px;font-size:13px}.card .hint{font-size:11px;color:var(--text-secondary);margin-bottom:6px}
svg text{fill:var(--text-primary);font-size:11px}svg .muted{fill:var(--text-secondary)}
pre{background:var(--surface-2);padding:10px;border-radius:6px;font-size:12px;overflow:auto}
"""

# (指标路径, 显示名, 越小越好?, 格式)
SUMMARY_METRICS = [
    (("fidelity", "数值边缘KS均值"), "数值边缘 KS ↓", True, "{:.3f}"),
    (("fidelity", "类别边缘TVD均值"), "类别边缘 TVD ↓", True, "{:.3f}"),
    (("fidelity", "Spearman相关误差"), "相关矩阵误差 ↓", True, "{:.3f}"),
    (("fidelity", "类别-数值关联误差"), "类别-数值关联误差 ↓", True, "{:.3f}"),
    (("fidelity", "判别器AUC"), "判别器 AUC（→0.5）↓", True, "{:.3f}"),
    (("constraints", "任一约束违反"), "约束违反行占比 ↓", True, "{:.2%}"),
    (("consistency", "__mean__"), "标签-特征一致性 ↑", False, "{:.3f}"),
    (("utility", "TSTR/TRTR", "__mean__"), "TSTR/TRTR ↑", False, "{:.3f}"),
    (("diversity", "Coverage"), "覆盖度 Coverage ↑", False, "{:.3f}"),
    (("privacy", "DCR比值"), "DCR 比值（≥1 更安全）", None, "{:.3f}"),
    (("graph", "社区分布TVD"), "社区分布 TVD ↓", True, "{:.3f}"),
]


def _get(r, path):
    cur = r
    for p in path:
        if p == "__mean__":
            vals = [v for v in cur.values() if isinstance(v, (int, float))]
            return float(np.mean(vals)) if vals else float("nan")
        if not isinstance(cur, dict) or p not in cur:
            return float("nan")
        cur = cur[p]
    return float(cur) if isinstance(cur, (int, float)) else float("nan")


def _bar_panel(title, hint, labels, values, fmt, highlight=None, width=420):
    """单系列水平条形图（内联 SVG，悬停显示数值）。"""
    rowh, left, right = 26, 200, 56
    h = rowh * len(labels) + 10
    finite = [v for v in values if np.isfinite(v)]
    vmax = max(finite) if finite else 1
    vmax = vmax if vmax > 0 else 1
    plot_w = width - left - right
    parts = [f'<svg viewBox="0 0 {width} {h}" width="100%" role="img" aria-label="{html.escape(title)}">']
    parts.append(f'<line x1="{left}" y1="2" x2="{left}" y2="{h - 6}" stroke="var(--grid)"/>')
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = 6 + i * rowh
        w = 0 if not np.isfinite(v) else max(2, v / vmax * plot_w)
        col = "var(--series-2)" if highlight is not None and lab == highlight else "var(--series-1)"
        txt = fmt.format(v) if np.isfinite(v) else "—"
        parts.append(f'<text x="{left - 8}" y="{y + 13}" text-anchor="end">{html.escape(lab)}</text>')
        parts.append(f'<g><title>{html.escape(lab)}: {txt}</title>'
                     f'<rect x="{left}" y="{y + 2}" width="{w:.1f}" height="{rowh - 10}" rx="4" fill="{col}"/>'
                     f'<rect x="{left}" y="{y}" width="{plot_w + right}" height="{rowh}" fill="transparent"/></g>')
        parts.append(f'<text x="{left + w + 6:.1f}" y="{y + 13}" class="muted">{txt}</text>')
    parts.append("</svg>")
    return f'<div class="card"><h4>{html.escape(title)}</h4><div class="hint">{html.escape(hint)}</div>{"".join(parts)}</div>'


def render_report(results: List[Dict], graph_stats: Dict, schema_summary: str, path: str,
                  main_name: str = None, meta: Dict = None):
    main_name = main_name or results[-1]["name"]
    names = [r["name"] for r in results]
    H = [f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" '
         f'content="width=device-width,initial-scale=1"><title>图引导数据合成评估报告</title><style>{_CSS}</style>'
         f'</head><body><div class="viz-root">']
    H.append("<h1>图引导数据合成（GGDS）评估报告</h1>")
    if meta:
        H.append('<div class="sub">' + " · ".join(f"{html.escape(str(k))}：{html.escape(str(v))}"
                                                  for k, v in meta.items()) + "</div>")

    # 总表
    H.append("<h2>1. 方法对比总表</h2>")
    H.append('<p class="note">所有方法在同一训练集（80%）上拟合，在同一留出集（20%）上评估。'
             '↓ 越小越好，↑ 越大越好；每列最优值加粗。</p>')
    H.append('<div class="scroll"><table><tr><th>方法</th>' + "".join(f"<th>{html.escape(m[1])}</th>" for m in SUMMARY_METRICS) + "</tr>")
    vals = {m[1]: [_get(r, m[0]) for r in results] for m in SUMMARY_METRICS}
    best = {}
    for path_, label, lower, _ in SUMMARY_METRICS:
        v = np.array(vals[label])
        if lower is None or not np.isfinite(v).any():
            continue
        best[label] = np.nanargmin(v) if lower else np.nanargmax(v)
    for i, r in enumerate(results):
        row = f"<tr><td>{html.escape(r['name'])}</td>"
        for path_, label, lower, fmt in SUMMARY_METRICS:
            v = vals[label][i]
            cls = ' class="best"' if best.get(label) == i else ""
            row += f"<td{cls}>{fmt.format(v) if np.isfinite(v) else '—'}</td>"
        H.append(row + "</tr>")
    H.append("</table></div>")
    H.append('<p class="note">注：“独立边缘采样”逐列重抽真实值，单列边缘分布天然最接近，但完全破坏列间依赖（约束违反 100%、判别器 AUC≈1），'
             '因此边缘 KS 需与相关误差、判别器 AUC、一致性等联合解读。</p>')

    H.append('<div class="grid">')
    for path_, label, lower, fmt in SUMMARY_METRICS:
        hint = "越小越好" if lower else ("越大越好" if lower is False else "≥1 表示合成样本不比真实留出样本更贴近训练集")
        H.append(_bar_panel(label, hint, names, vals[label], fmt, highlight=main_name))
    H.append("</div>")

    # 主方法细节
    main = next(r for r in results if r["name"] == main_name)
    H.append(f"<h2>2. 主方法细节：{html.escape(main_name)}</h2>")
    H.append("<h3>约束违反率</h3><table><tr><th>规则</th><th>合成数据违反率</th></tr>")
    for k, v in main["constraints"].items():
        H.append(f"<tr><td>{html.escape(k)}</td><td>{v:.2%}</td></tr>")
    H.append("</table>")
    H.append("<h3>效用（TSTR）与标签一致性</h3><table><tr><th>标签</th><th>TRTR 加权F1</th><th>TSTR 加权F1</th>"
             "<th>TSTR/TRTR</th><th>标签-特征一致性</th></tr>")
    for lab in main["utility"]["TSTR"]:
        u = main["utility"]
        H.append(f"<tr><td>{html.escape(lab)}</td><td>{u['TRTR'][lab]:.3f}</td><td>{u['TSTR'][lab]:.3f}</td>"
                 f"<td>{u['TSTR/TRTR'][lab]:.3f}</td><td>{main['consistency'][lab]:.3f}</td></tr>")
    H.append("</table>")
    H.append("<h3>隐私与多样性</h3><table><tr><th>指标</th><th>值</th></tr>")
    for k, v in {**main["privacy"], **main["diversity"]}.items():
        H.append(f"<tr><td>{html.escape(k)}</td><td>{v:.4f}</td></tr>")
    H.append("</table>")
    H.append("<h3>图结构保持（KNN 图同配率）</h3><table><tr><th>属性</th><th>真实留出</th><th>合成</th></tr>")
    for c, v in main["graph"]["KNN同配率(真实留出)"].items():
        H.append(f"<tr><td>{html.escape(c)}</td><td>{v:.3f}</td><td>{main['graph']['KNN同配率(合成)'].get(c, float('nan')):.3f}</td></tr>")
    H.append("</table>")
    ks = sorted(main["per_column_ks"].items(), key=lambda x: -x[1])
    tv = sorted(main["per_column_tvd"].items(), key=lambda x: -x[1])
    H.append('<div class="grid">')
    H.append(_bar_panel("逐列 KS 统计量（数值列）", "越小表示该列分布越接近真实", [k for k, _ in ks], [v for _, v in ks], "{:.3f}"))
    H.append(_bar_panel("逐列 TVD（类别列）", "越小表示该列分布越接近真实", [k for k, _ in tv], [v for _, v in tv], "{:.3f}"))
    H.append("</div>")

    H.append("<h2>3. 图构建统计（训练集）</h2>")
    H.append(f"<pre>{html.escape(json.dumps(graph_stats, ensure_ascii=False, indent=2))}</pre>")
    H.append("<h2>4. 自动推断的数据模式</h2>")
    H.append(f"<pre>{html.escape(schema_summary)}</pre>")
    H.append("<h2>5. 指标说明</h2><ul class='note'>"
             "<li>KS / TVD：逐列边缘分布距离；相关矩阵误差：Spearman 相关系数矩阵的平均绝对差。</li>"
             "<li>类别-数值关联误差：标签列对每个数值列的相关比 η²（秩化）在真实与合成间的平均绝对差，衡量“类型—指标”联合结构。</li>"
             "<li>判别器 AUC（C2ST）：梯度提升分类器区分真实/合成的能力，0.5 表示无法区分。</li>"
             "<li>标签-特征一致性：用真实数据训练“由数值指标识别基金类别”的模型，在合成数据上识别其自身标签的准确率。</li>"
             "<li>TSTR/TRTR：合成数据训练、真实测试的加权 F1 与真实数据训练的比值（macro-F1 见 JSON 明细）。</li>"
             "<li>DCR：到训练集最近记录的嵌入距离；比值 ≥1 说明合成样本不比真实未见样本更“贴近”训练记录，即无明显记忆复制。</li>"
             "<li>Density / Coverage：Naeem et al. (2020)，Coverage 为被合成样本覆盖到的真实样本邻域比例。</li>"
             "<li>社区分布 TVD：合成样本按最近训练记录归属到图社区后，与真实社区规模分布的差异。</li></ul>")
    H.append("</div></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(H))

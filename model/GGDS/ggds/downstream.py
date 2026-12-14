"""下游效用实验（对照 PaySim 追加实验的分组设计）

任务：基金类型识别（cib_lv1_nm，10 类）——依据节点（基金）的收益、回撤、波动、夏普等 34 项指标识别其类型，
对应基金分类核查 / 风格一致性监测场景。下游模型 XGBoost，所有组在同一真实留出测试集上评估。

分组：
  ① 全量真实          全部真实训练节点
  ② 纯合成            预训练 GGDS（在全量真实训练集上拟合）生成 n_syn 条
  ③ 少量真实          每类 k 条真实节点（平衡抽样，共 10k 条）
  ④a 少量真实+预训练合成 ③ + ②
  ④b 少量真实+小样本合成 ③ + 仅用 ③ 拟合的 GGDS 生成 n_syn 条
  参照：真实同规模     从真实训练集自然比例抽 n_syn 条
②—④b 及参照组使用 n_seeds 个随机种子，报告均值±标准差；配对比较用 Wilcoxon 符号秩检验。
"""
from __future__ import annotations

import copy
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

from .evaluate import _num_features
from .synthesizer import GraphGuidedSynthesizer

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


def _clf(seed: int):
    if XGBClassifier is None:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=300, random_state=seed, l2_regularization=1.0)
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9,
                         tree_method="hist", random_state=seed, n_jobs=2, eval_metric="mlogloss")


def _fit_eval(train: pd.DataFrame, test_X: np.ndarray, test_y: np.ndarray, schema, le: LabelEncoder,
              label: str, seed: int) -> Dict[str, float]:
    X = _num_features(train, schema)
    y = le.transform(train[label].astype(str))
    # XGBoost 要求标签连续编码：仅用训练中出现的类别，预测时映射回全集
    present = np.unique(y)
    remap = {c: i for i, c in enumerate(present)}
    clf = _clf(seed).fit(X, np.array([remap[v] for v in y]))
    pred = present[clf.predict(test_X).astype(int)]
    return {"Accuracy": accuracy_score(test_y, pred),
            "Macro-F1": f1_score(test_y, pred, average="macro"),
            "Weighted-F1": f1_score(test_y, pred, average="weighted")}


def run_downstream(cfg: Dict, train: pd.DataFrame, test: pd.DataFrame, label: str = "cib_lv1_nm",
                   k_per_class: int = 10, n_syn: int = 5000, n_seeds: int = 10, log=print) -> Dict:
    t0 = time.time()
    pre = GraphGuidedSynthesizer(cfg, verbose=False).fit(train)
    schema = pre.schema
    le = LabelEncoder().fit(pd.concat([train[label], test[label]]).astype(str))
    tX, ty = _num_features(test, schema), le.transform(test[label].astype(str))
    res: Dict[str, List[Dict]] = {g: [] for g in ["①全量真实", "②纯合成", "③少量真实", "④a少量真实+预训练合成",
                                                   "④b少量真实+小样本合成", "参照:真实同规模"]}
    res["①全量真实"].append(_fit_eval(train, tX, ty, schema, le, label, 0))
    log(f"  ①全量真实 n={len(train)}  Acc={res['①全量真实'][0]['Accuracy']:.3f}  "
        f"Macro-F1={res['①全量真实'][0]['Macro-F1']:.3f}")
    small_cfg = copy.deepcopy(cfg)
    for s in range(n_seeds):
        rng = np.random.default_rng(1000 + s)
        few = pd.concat([g.sample(min(k_per_class, len(g)), random_state=int(rng.integers(1e9)))
                         for _, g in train.groupby(label)])
        pre.rng = np.random.default_rng(2000 + s)
        syn = pre.sample(n_syn)
        small_cfg["seed"] = 3000 + s
        small = GraphGuidedSynthesizer(small_cfg, verbose=False).fit(few.reset_index(drop=True))
        syn_b = small.sample(n_syn)
        ref = train.sample(n_syn, random_state=4000 + s)
        res["②纯合成"].append(_fit_eval(syn, tX, ty, schema, le, label, s))
        res["③少量真实"].append(_fit_eval(few, tX, ty, schema, le, label, s))
        res["④a少量真实+预训练合成"].append(_fit_eval(pd.concat([few, syn]), tX, ty, schema, le, label, s))
        res["④b少量真实+小样本合成"].append(_fit_eval(pd.concat([few, syn_b]), tX, ty, schema, le, label, s))
        res["参照:真实同规模"].append(_fit_eval(ref, tX, ty, schema, le, label, s))
        log(f"  种子{s:2d}  ③={res['③少量真实'][-1]['Macro-F1']:.3f}  ②={res['②纯合成'][-1]['Macro-F1']:.3f}  "
            f"④a={res['④a少量真实+预训练合成'][-1]['Macro-F1']:.3f}  ④b={res['④b少量真实+小样本合成'][-1]['Macro-F1']:.3f}")
    summary = {}
    for g, rows in res.items():
        df = pd.DataFrame(rows)
        summary[g] = {m: {"mean": float(df[m].mean()), "std": float(df[m].std(ddof=1)) if len(df) > 1 else 0.0}
                      for m in df.columns}
    tests = {}
    base = pd.DataFrame(res["③少量真实"])
    for g in ["④a少量真实+预训练合成", "④b少量真实+小样本合成", "②纯合成"]:
        cur = pd.DataFrame(res[g])
        tests[g] = {}
        for m in ["Macro-F1", "Accuracy"]:
            diff = cur[m] - base[m]
            p = float(stats.wilcoxon(cur[m], base[m]).pvalue) if (diff != 0).any() else 1.0
            tests[g][m] = {"mean_gain": float(diff.mean()), "wins": int((diff > 0).sum()), "p": p}
    return {"label": label, "k_per_class": k_per_class, "n_syn": n_syn, "n_seeds": n_seeds,
            "n_train": len(train), "n_test": len(test), "n_classes": int(test[label].nunique()),
            "summary": summary, "paired_vs_few": tests, "raw": res, "time_s": round(time.time() - t0, 1)}

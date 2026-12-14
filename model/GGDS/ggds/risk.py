"""图结构数据风险指标核算（按课题“度量值—二级维度—一级维度”口径）

统一方向与尺度：偏差指标 z = clip((x−L)/(U−L), 0, 1)，能力/得分指标取补数；二级、一级均等权。
本数据集在已有图数据二级维度（记录与结构一致性、尾部损失、数据安全、数据共享）之外，新增两项：
  隐私保护风险 / 距离隐私：DCR（同尺度留出参照）与 DCRate（风险指标体系 3.3.1、3.3.2）
  隐私保护风险 / 攻击抵抗：MIA 攻击 AUC（风险指标体系 3.3.7，规范参考 0.45≤AUC≤0.55）
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors


def clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


def privacy_metrics(encoder, train: pd.DataFrame, test: pd.DataFrame, syn: pd.DataFrame, seed: int = 0) -> Dict:
    """train：生成器训练集；test：独立留出集（非成员）；syn：由 train 拟合的生成器输出。"""
    rng = np.random.default_rng(seed)
    E_tr, E_te, E_s = encoder.embed(train), encoder.embed(test), encoder.embed(syn)
    # DCR：合成→训练最近距离；同尺度参照：留出→训练最近距离
    nn_tr = NearestNeighbors(n_neighbors=1).fit(E_tr)
    dcr_syn = nn_tr.kneighbors(E_s)[0].ravel()
    dcr_ref = nn_tr.kneighbors(E_te)[0].ravel()
    # DCRate：等规模训练参考集与留出参考集
    m = len(test)
    tr_ref = E_tr[rng.choice(len(E_tr), m, replace=False)]
    d_train = NearestNeighbors(n_neighbors=1).fit(tr_ref).kneighbors(E_s)[0].ravel()
    d_test = NearestNeighbors(n_neighbors=1).fit(E_te).kneighbors(E_s)[0].ravel()
    dcrate = float(((d_train < d_test) + 0.5 * (d_train == d_test)).mean())
    # MIA：攻击者仅持有合成数据；成员=训练记录（等规模抽样），非成员=留出记录
    nn_s1 = NearestNeighbors(n_neighbors=1).fit(E_s)
    nn_s5 = NearestNeighbors(n_neighbors=5).fit(E_s)
    members = E_tr[rng.choice(len(E_tr), m, replace=False)]
    X = np.vstack([members, E_te])
    y = np.r_[np.ones(m), np.zeros(m)]
    auc1 = roc_auc_score(y, -nn_s1.kneighbors(X)[0].ravel())               # 最近合成记录距离攻击
    auc5 = roc_auc_score(y, -nn_s5.kneighbors(X)[0].mean(axis=1))          # 5 近邻平均距离攻击
    worst = max([auc1, auc5], key=lambda a: abs(a - 0.5))
    # 重复抽样置信区间
    boots = []
    for b in range(200):
        idx = rng.integers(0, 2 * m, 2 * m)
        if len(np.unique(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], -nn_s1.kneighbors(X[idx])[0].ravel()))
    return {
        "DCR中位数(合成→训练)": float(np.median(dcr_syn)), "DCR中位数(留出→训练)": float(np.median(dcr_ref)),
        "DCR比值": float(np.median(dcr_syn) / np.median(dcr_ref)),
        "DCR低于留出5%分位占比": float((dcr_syn < np.quantile(dcr_ref, 0.05)).mean()),
        "DCRate": dcrate,
        "MIA_AUC_最近距离": float(auc1), "MIA_AUC_5近邻": float(auc5), "MIA_AUC_最不利": float(worst),
        "MIA_AUC_95%CI": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "n_syn": int(len(syn)), "n_member": int(m), "n_nonmember": int(m),
    }


def score_graph_risk(gs: Dict, priv: Dict, ds: Dict = None) -> Dict:
    """gs：图关键统计特征（均值）；priv：隐私度量；ds：下游实验汇总。返回二级、一级风险分。"""
    S = {}
    # 数据一致性 / 记录与结构一致性：度分布 JSD 与 TVD（均为单位区间）等权
    S["记录与结构一致性"] = (gs["JSD"] + gs["TVD"]) / 2
    # 极端事件 / 尾部损失：最大节点度偏差率
    S["尾部损失"] = clip01(gs["max_degree_dev"])
    # 隐私保护 / 距离隐私（新增）：DCR 相对同尺度参照的不足部分 + DCRate 偏离 0.5 的程度
    z_dcr = clip01(1 - priv["DCR比值"])
    z_dcrate = clip01(abs(priv["DCRate"] - 0.5) / 0.5)
    S["距离隐私"] = (z_dcr + z_dcrate) / 2
    # 隐私保护 / 攻击抵抗（新增）：MIA AUC 偏离随机猜测 0.5 的程度（取最不利攻击）
    z_mia = clip01(abs(priv["MIA_AUC_最不利"] - 0.5) / 0.5)
    S["攻击抵抗"] = z_mia
    # 数据共享可用性 / 数据共享：下游 Accuracy 与 Macro-F1 补数等权；数据访问按功能核查
    if ds:
        sm = ds["summary"]
        g2, g4 = sm["②纯合成"], sm["④a少量真实+预训练合成"]
        S["数据共享(纯合成)"] = ((1 - g2["Accuracy"]["mean"]) + (1 - g2["Macro-F1"]["mean"])) / 2
        S["数据共享(混合)"] = ((1 - g4["Accuracy"]["mean"]) + (1 - g4["Macro-F1"]["mean"])) / 2
    S["数据访问"] = 0.0
    R = {
        "数据一致性风险": S["记录与结构一致性"],
        "极端事件风险": S["尾部损失"],
        "隐私保护风险": (S["距离隐私"] + S["攻击抵抗"]) / 2,
    }
    if ds:
        R["数据共享可用性风险(纯合成)"] = (S["数据访问"] + S["数据共享(纯合成)"]) / 2
        R["数据共享可用性风险(混合)"] = (S["数据访问"] + S["数据共享(混合)"]) / 2
    z = {"z_DCR": z_dcr, "z_DCRate": z_dcrate, "z_MIA": z_mia}
    raw = {"一致性JS": gs["JSD"], "度分布TVD": gs["TVD"], "最大度偏差": gs["max_degree_dev"],
           "稳固性分布变异系数差值": gs["core_cv_dev"], "聚类结构差异": gs["clustering_diff"],
           "DCRate": priv["DCRate"], "MIA_AUC": priv["MIA_AUC_最不利"]}
    return {"secondary": S, "primary": R, "z": z, "raw_outputs": raw}

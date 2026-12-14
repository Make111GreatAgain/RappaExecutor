"""图结构关键统计特征（与课题风险指标体系口径一致）

对真实节点集与合成节点集，用同一套建图规则（configs 中 graph.relations）分别构建关系图，然后比较：
  节点度分布 JSD（以 2 为底，取度取值并集）与 TVD           —— 关键统计特征，判定阈值 JSD < 0.1
  最大节点度偏差率 |Δmax| / max_real                        —— 极端事件（尾部）
  平均聚类系数及其绝对差                                    —— 共享可用（结构）
  k-core 稳固性分布变异系数差值 |CV_s − CV_r|               —— 数据安全（拓扑稳固性）
      （真实图核数集中、CV≈0.03，相对偏差分母过小、随种子剧烈波动，故取绝对差值）
  局部结构相似性 S_struct（开三元组 / 三角形频率向量余弦）    —— 风险指标体系 3.5.12
  样本多样性 S_div（节点-邻域表示的平均两两归一化余弦距离）   —— 风险指标体系 3.5.13
  边同配率（按基金类别）与社区模块度
"""
from __future__ import annotations

from typing import Dict

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from .graph import GraphBuilder, edge_homophily


def degree_hist(W: sparse.csr_matrix) -> np.ndarray:
    return np.diff(W.indptr)


def jsd_tvd(d_real: np.ndarray, d_syn: np.ndarray):
    vals = np.union1d(np.unique(d_real), np.unique(d_syn))
    p = np.array([(d_real == v).sum() for v in vals], float); p /= p.sum()
    q = np.array([(d_syn == v).sum() for v in vals], float); q /= q.sum()
    m = (p + q) / 2

    def kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / b[mask])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m), 0.5 * float(np.abs(p - q).sum()), vals, p, q


def _nx(W) -> nx.Graph:
    G = nx.from_scipy_sparse_array((W > 0).astype(np.int8))
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def structure_stats(W: sparse.csr_matrix) -> Dict:
    G = _nx(W)
    deg = np.array([d for _, d in G.degree()])
    tri = np.array(list(nx.triangles(G).values()))
    n_tri = tri.sum() / 3
    wedges = (deg * (deg - 1) / 2).sum()
    open_triads = wedges - 3 * n_tri
    core = np.array(list(nx.core_number(G).values()), float)
    return {
        "nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "degree": deg,
        "avg_degree": float(deg.mean()), "max_degree": int(deg.max()),
        "avg_clustering": float(nx.average_clustering(G)),
        "transitivity": float(3 * n_tri / wedges) if wedges else 0.0,
        "triangles": float(n_tri), "open_triads": float(open_triads),
        "core": core, "core_cv": float(core.std() / core.mean()),
        "density": float(nx.density(G)),
    }


def _node_repr(W: sparse.csr_matrix, E: np.ndarray) -> np.ndarray:
    """φ(G_i)：节点自身嵌入与一阶邻域平均嵌入拼接（以节点为中心的自我中心图表示）。"""
    A = (W > 0).astype(float)
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1
    nb = sparse.diags(1 / deg) @ A @ E
    return np.hstack([E, nb])


def diversity(Z: np.ndarray, n_max: int = 3000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    if len(Z) > n_max:
        Z = Z[rng.choice(len(Z), n_max, replace=False)]
    Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    S = Zn @ Zn.T
    iu = np.triu_indices(len(Z), 1)
    return float((0.5 * (1 - S[iu])).mean())


def compare_graphs(cfg: Dict, encoder, real: pd.DataFrame, syn: pd.DataFrame, label_col: str = "cib_lv1_nm",
                   real_graph=None, real_stats: Dict = None, verbose: bool = False) -> Dict:
    gb = GraphBuilder(cfg)
    E_r = encoder.embed(real)
    E_s = encoder.embed(syn)
    g_r = real_graph or gb.build(real, E_r, encoder, verbose=verbose)
    g_s = gb.build(syn, E_s, encoder, verbose=verbose)
    st_r = real_stats or structure_stats(g_r.W)
    st_s = structure_stats(g_s.W)
    jsd, tvd, vals, p, q = jsd_tvd(st_r["degree"], st_s["degree"])
    pr = np.array([st_r["open_triads"], st_r["triangles"]]); pr = pr / pr.sum()
    ps = np.array([st_s["open_triads"], st_s["triangles"]]); ps = ps / ps.sum()
    s_struct = float(pr @ ps / (np.linalg.norm(pr) * np.linalg.norm(ps)))
    d_r = diversity(_node_repr(g_r.W, E_r))
    d_s = diversity(_node_repr(g_s.W, E_s))
    s_div = 1 - abs(d_s - d_r) / (d_s + d_r + 1e-12)
    h_r = edge_homophily(g_r.W, real[label_col].astype(str).to_numpy())["edge_homophily"]
    h_s = edge_homophily(g_s.W, syn[label_col].astype(str).to_numpy())["edge_homophily"]
    return {
        "real": {k: v for k, v in st_r.items() if k not in ("degree", "core")},
        "syn": {k: v for k, v in st_s.items() if k not in ("degree", "core")},
        "JSD": jsd, "S_degree": 1 - jsd, "TVD": tvd,
        "max_degree_dev": abs(st_s["max_degree"] - st_r["max_degree"]) / st_r["max_degree"],
        "clustering_diff": abs(st_s["avg_clustering"] - st_r["avg_clustering"]),
        "core_cv_dev": abs(st_s["core_cv"] - st_r["core_cv"]),
        "S_struct": s_struct, "D_real": d_r, "D_syn": d_s, "S_div": s_div,
        "homophily_real": h_r, "homophily_syn": h_s,
        "modularity_real": g_r.modularity, "modularity_syn": g_s.modularity,
        "communities_real": int(len(np.unique(g_r.communities))), "communities_syn": int(len(np.unique(g_s.communities))),
        "_deg_vals": vals, "_p": p, "_q": q, "_deg_real": st_r["degree"], "_deg_syn": st_s["degree"],
        "_core_real": st_r["core"], "_core_syn": st_s["core"], "_graph_syn": g_s, "_graph_real": g_r,
    }

"""多关系图构建：
  knn        —— 嵌入空间 K 近邻（可选 within 约束：仅同属性分组内找近邻），自适应高斯核权重
  attribute  —— 同属性边（同分类 / 同经理 / 同指数 …），大组内连到最相似的 k 个，按 IDF 加权
  multilabel —— 多标签集合 Jaccard 近邻（如重仓行业重叠）
  epsilon    —— 相似度阈值图
各关系分别构建为对称加权邻接矩阵 W_r，再按权重融合 W = Σ α_r W_r，并做 top-k 稀疏化。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


@dataclass
class Graph:
    W: sparse.csr_matrix                      # 融合后的对称加权邻接矩阵
    relations: Dict[str, sparse.csr_matrix]   # 各关系的邻接矩阵（融合前、未加权）
    communities: np.ndarray = None
    modularity: float = float("nan")
    info: Dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.W.shape[0]

    def neighbors(self, i: int):
        s, e = self.W.indptr[i], self.W.indptr[i + 1]
        return self.W.indices[s:e], self.W.data[s:e]

    def degree(self) -> np.ndarray:
        return np.diff(self.W.indptr)

    def stats(self, df: Optional[pd.DataFrame] = None, label_cols: List[str] = ()) -> Dict:
        deg = self.degree()
        ncomp, lab = sparse.csgraph.connected_components(self.W, directed=False)
        sizes = np.bincount(lab)
        out = {
            "节点数": int(self.n),
            "边数": int(self.W.nnz // 2),
            "平均度": float(deg.mean()),
            "孤立节点": int((deg == 0).sum()),
            "连通分量数": int(ncomp),
            "最大连通分量占比": float(sizes.max() / self.n),
            "社区数": int(len(np.unique(self.communities))) if self.communities is not None else None,
            "模块度": float(self.modularity),
            "各关系边数": {k: int(v.nnz // 2) for k, v in self.relations.items()},
        }
        if df is not None:
            out["同配率"] = {c: edge_homophily(self.W, df[c].astype(str).to_numpy()) for c in label_cols
                          if c in df.columns}
        return out

    def edge_list(self, ids: np.ndarray) -> pd.DataFrame:
        U = sparse.triu(self.W, k=1).tocoo()
        rel_names = []
        for name, R in self.relations.items():
            hit = np.asarray(R[U.row, U.col]).ravel() > 0
            rel_names.append(np.where(hit, name, ""))
        rel = ["|".join(x for x in parts if x) for parts in zip(*rel_names)] if rel_names else [""] * U.nnz
        return pd.DataFrame({"src": ids[U.row], "dst": ids[U.col], "weight": U.data, "relations": rel})


def edge_homophily(W: sparse.spmatrix, labels: np.ndarray) -> Dict[str, float]:
    C = W.tocoo()
    same = labels[C.row] == labels[C.col]
    h = float((C.data * same).sum() / max(C.data.sum(), 1e-12))
    _, cnt = np.unique(labels, return_counts=True)
    p = cnt / cnt.sum()
    return {"edge_homophily": h, "random_baseline": float((p ** 2).sum())}


# ---------------------------------------------------------------------------
def _sym_max(rows, cols, vals, n) -> sparse.csr_matrix:
    A = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    A.sum_duplicates()
    A = A.maximum(A.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def _knn_edges(E: np.ndarray, idx: np.ndarray, k: int, metric: str):
    """在子集 idx 内做 kNN，返回 (rows, cols, dists, sigma_local)。"""
    m = len(idx)
    if m < 2:
        return [np.array([], int)] * 2 + [np.array([])] * 2
    kk = min(k + 1, m)
    nn = NearestNeighbors(n_neighbors=kk, metric=metric, algorithm="brute").fit(E[idx])
    d, nb = nn.kneighbors(E[idx])
    d, nb = d[:, 1:], nb[:, 1:]
    rows = np.repeat(idx, kk - 1)
    cols = idx[nb.ravel()]
    sig = d[:, min(len(d[0]) - 1, max(0, (kk - 1) // 2))]  # 自适应带宽：到第 k/2 近邻的距离
    return rows, cols, d.ravel(), sig


class GraphBuilder:
    def __init__(self, cfg: Dict, schema=None):
        self.gcfg = cfg["graph"]
        self.seed = cfg["seed"]
        self.schema = schema

    def build(self, df: pd.DataFrame, E: np.ndarray, encoder=None, verbose: bool = True,
              relations: Optional[List[Dict]] = None, community: bool = True) -> Graph:
        n = len(df)
        rels = relations if relations is not None else self.gcfg["relations"]
        mats: Dict[str, sparse.csr_matrix] = {}
        W = sparse.csr_matrix((n, n))
        for r in rels:
            t = r["type"]
            name = r.get("name") or (t if t in ("knn", "epsilon") else f"{t}:{r['column']}")
            if t == "knn":
                A = self._knn(df, E, r)
            elif t == "attribute":
                A = self._attribute(df, E, r)
            elif t == "multilabel":
                A = self._multilabel(df, E, r, encoder)
            elif t == "epsilon":
                A = self._epsilon(E, r)
            else:
                raise ValueError(f"未知的图关系类型: {t}")
            mats[name] = A
            W = W + A * float(r.get("weight", 1.0))
            if verbose:
                print(f"  [图] 关系 {name:28s} 边数={A.nnz // 2:8d}")
        W = self._prune(W.tocsr(), self.gcfg["max_degree"])
        g = Graph(W=W, relations=mats)
        if community:
            self._communities(g)
        return g

    # ---------------- 关系 ----------------
    def _knn(self, df, E, r):
        n = len(df)
        k, metric = int(r.get("k", 10)), r.get("metric", "cosine")
        within = r.get("within") or []
        if within:  # 受约束 KNN：仅在同属性分组内找近邻（GroupBy.indices 为位置下标）
            groups = [np.asarray(v) for v in df.groupby(within, dropna=False, sort=False).indices.values()]
        else:
            groups = [np.arange(n)]
        R, C, D, S = [], [], [], np.zeros(n)
        for idx in groups:
            rows, cols, d, sig = _knn_edges(E, np.asarray(idx), k, metric)
            if len(rows):
                R.append(rows); C.append(cols); D.append(d)
                S[np.asarray(idx)] = sig
        if not R:
            return sparse.csr_matrix((n, n))
        rows, cols, d = np.concatenate(R), np.concatenate(C), np.concatenate(D)
        S = np.maximum(S, 1e-6)
        w = np.exp(-(d ** 2) / (S[rows] * S[cols]))
        return _sym_max(rows, cols, np.maximum(w, 1e-6), n)

    def _groups(self, df, col, sep):
        s = df[col]
        if sep:
            ex = s.astype("string").str.split(sep).explode().str.strip()
            ex = ex[ex.notna() & (ex != "")]
            pos = pd.Series(np.arange(len(df)), index=df.index).loc[ex.index].to_numpy()
            return pd.Series(pos).groupby(ex.to_numpy()).apply(lambda x: x.to_numpy())
        pos = pd.Series(np.arange(len(df)))
        val = s.reset_index(drop=True)
        mask = val.notna().to_numpy()
        return pos[mask].groupby(val[mask].astype(str).to_numpy()).apply(lambda x: x.to_numpy())

    def _attribute(self, df, E, r):
        n = len(df)
        k = int(r.get("k", 5))
        groups = self._groups(df, r["column"], r.get("sep"))
        R, C, V = [], [], []
        for _, idx in groups.items():
            m = len(idx)
            if m < 2:
                continue
            idf = np.log1p(n / m) / np.log1p(n)
            if m <= k + 1:
                ii, jj = np.meshgrid(idx, idx, indexing="ij")
                msk = ii != jj
                ii, jj = ii[msk], jj[msk]
            else:
                ii, jj, _, _ = _knn_edges(E, idx, k, "cosine")
            sim = np.einsum("ij,ij->i", E[ii], E[jj])
            R.append(ii); C.append(jj); V.append(idf * np.clip(sim, 0.05, 1.0))
        if not R:
            return sparse.csr_matrix((n, n))
        return _sym_max(np.concatenate(R), np.concatenate(C), np.concatenate(V), n)

    def _multilabel(self, df, E, r, encoder):
        n = len(df)
        col, k, jmin = r["column"], int(r.get("k", 5)), float(r.get("min_jaccard", 0.3))
        A = encoder.multihot(df[col], col, normalize=False).astype(np.float32)
        sz = np.asarray(A.sum(axis=1)).ravel()
        nz = np.where(sz > 0)[0]
        A = A[nz]
        sz = sz[nz]
        AT = A.T.tocsc()
        R, C, V = [], [], []
        for s in range(0, len(nz), 1500):
            blk = A[s:s + 1500]
            inter = (blk @ AT).toarray()
            jac = inter / (sz[s:s + 1500, None] + sz[None, :] - inter)
            # 用嵌入相似度打破并列
            jac = jac + 1e-3 * (E[nz[s:s + 1500]] @ E[nz].T)
            np.fill_diagonal(jac[:, s:s + 1500], -1)
            top = np.argpartition(-jac, kth=min(k, jac.shape[1] - 1), axis=1)[:, :k]
            vals = np.take_along_axis(jac, top, axis=1)
            keep = vals >= jmin
            rr = np.repeat(np.arange(s, s + blk.shape[0]), k).reshape(-1, k)
            R.append(nz[rr[keep]]); C.append(nz[top[keep]]); V.append(np.minimum(vals[keep], 1.0))
        if not R:
            return sparse.csr_matrix((n, n))
        return _sym_max(np.concatenate(R), np.concatenate(C), np.concatenate(V), n)

    def _epsilon(self, E, r):
        n = len(E)
        thr = float(r.get("threshold", 0.95))
        R, C, V = [], [], []
        for s in range(0, n, 2000):
            S = E[s:s + 2000] @ E.T
            ii, jj = np.where(S >= thr)
            keep = (ii + s) != jj
            R.append(ii[keep] + s); C.append(jj[keep]); V.append(S[ii[keep], jj[keep]])
        return _sym_max(np.concatenate(R), np.concatenate(C), np.concatenate(V), n)

    # ---------------- 融合后处理 ----------------
    @staticmethod
    def _prune(W: sparse.csr_matrix, max_deg: int) -> sparse.csr_matrix:
        W = W.tocsr()
        W.sum_duplicates()
        rows, cols, vals = [], [], []
        for i in range(W.shape[0]):
            s, e = W.indptr[i], W.indptr[i + 1]
            if e - s > max_deg:
                sel = np.argpartition(-W.data[s:e], max_deg)[:max_deg] + s
            else:
                sel = np.arange(s, e)
            rows.append(np.full(len(sel), i)); cols.append(W.indices[sel]); vals.append(W.data[sel])
        return _sym_max(np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), W.shape[0])

    def _communities(self, g: Graph):
        method = self.gcfg.get("community", {}).get("method", "louvain")
        if method == "louvain":
            G = nx.from_scipy_sparse_array(g.W)
            comms = nx.community.louvain_communities(
                G, weight="weight", resolution=self.gcfg["community"].get("resolution", 1.0), seed=self.seed)
            lab = np.empty(g.n, dtype=int)
            for ci, cset in enumerate(sorted(comms, key=len, reverse=True)):
                lab[list(cset)] = ci
            g.communities = lab
            g.modularity = nx.community.modularity(G, comms, weight="weight")
        else:  # 连通分量
            _, g.communities = sparse.csgraph.connected_components(g.W, directed=False)

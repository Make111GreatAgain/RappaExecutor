"""混合类型编码：
- 数值/日期列 → 分位数正态化潜空间 Z（保留 NaN，用于插值合成）
- 全部字段 → 低维嵌入 E（用于建图、评估中的距离计算）
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import QuantileTransformer

from .schema import Schema

Z_CLIP = 5.0


def date_to_num(s: pd.Series) -> np.ndarray:
    d = pd.to_datetime(s.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    return ((d - pd.Timestamp("1970-01-01")).dt.days).to_numpy(dtype=float)


def num_to_date(x: np.ndarray) -> np.ndarray:
    d = pd.Timestamp("1970-01-01") + pd.to_timedelta(np.round(x), unit="D")
    return d.strftime("%Y%m%d").astype(int).to_numpy()


class MixedEncoder:
    def __init__(self, schema: Schema, cfg: Dict):
        self.schema = schema
        self.gcfg = cfg["graph"]
        self.seed = cfg["seed"]
        self.num_cols: List[str] = schema.cols("date") + schema.cols("numeric")
        # 每个函数依赖块只取代表列，避免层级重复计权
        self.cat_cols: List[str] = [b[0] for b in schema.blocks]
        self.ml_cols: List[str] = schema.cols("multilabel")

    # ---------- 数值潜空间 ----------
    def numeric_matrix(self, df: pd.DataFrame) -> np.ndarray:
        X = np.empty((len(df), len(self.num_cols)))
        for j, c in enumerate(self.num_cols):
            X[:, j] = date_to_num(df[c]) if self.schema.roles[c] == "date" else df[c].to_numpy(dtype=float)
        return X

    def fit(self, df: pd.DataFrame) -> "MixedEncoder":
        X = self.numeric_matrix(df)
        self.qt = QuantileTransformer(n_quantiles=min(1000, len(df)), output_distribution="normal",
                                      subsample=10**6, random_state=self.seed)
        self.qt.fit(X)
        self.miss_cols = [j for j in range(X.shape[1]) if np.isnan(X[:, j]).mean() > 0.005]
        self.cat_vocab = {}
        for c in self.cat_cols:
            vc = df[c].astype(str).value_counts()
            self.cat_vocab[c] = {v: i for i, v in enumerate(vc.index[:64])}
        self.ml_vocab = {}
        for c in self.ml_cols:
            sep = self.schema.multilabel_sep[c]
            toks = df[c].dropna().astype(str).str.split(sep).explode().str.strip()
            vc = toks[toks != ""].value_counts()
            self.ml_vocab[c] = {v: i for i, v in enumerate(vc.index[:64])}
        F = self._features(df)
        k = min(self.gcfg["embed_dim"], F.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(F)
        return self

    def to_latent(self, df: pd.DataFrame) -> np.ndarray:
        Z = self.qt.transform(self.numeric_matrix(df))
        return np.clip(Z, -Z_CLIP, Z_CLIP)

    def from_latent(self, Z: np.ndarray) -> np.ndarray:
        return self.qt.inverse_transform(np.clip(Z, -Z_CLIP, Z_CLIP))

    # ---------- 嵌入 ----------
    def _features(self, df: pd.DataFrame) -> sparse.csr_matrix:
        n = len(df)
        Z = self.to_latent(df)
        M = np.isnan(Z)
        Zf = np.where(M, 0.0, Z)
        p = max(len(self.num_cols), 1)
        blocks = [sparse.csr_matrix(Zf * (self.gcfg["numeric_weight"] / np.sqrt(p)))]
        if self.miss_cols:
            blocks.append(sparse.csr_matrix(M[:, self.miss_cols] * (0.5 / np.sqrt(len(self.miss_cols)))))
        wc = self.gcfg["categorical_weight"] / np.sqrt(max(len(self.cat_cols), 1))
        for c in self.cat_cols:
            voc = self.cat_vocab[c]
            idx = df[c].astype(str).map(voc).fillna(len(voc)).to_numpy(dtype=int)
            blocks.append(sparse.csr_matrix((np.full(n, wc), (np.arange(n), idx)), shape=(n, len(voc) + 1)))
        wm = self.gcfg["multilabel_weight"] / np.sqrt(max(len(self.ml_cols), 1))
        for c in self.ml_cols:
            blocks.append(self.multihot(df[c], c) * wm)
        return sparse.hstack(blocks).tocsr()

    def multihot(self, s: pd.Series, c: str, normalize: bool = True) -> sparse.csr_matrix:
        voc = self.ml_vocab[c]
        sep = self.schema.multilabel_sep[c]
        rows, cols = [], []
        for i, v in enumerate(s.to_numpy()):
            if isinstance(v, str):
                for t in v.split(sep):
                    t = t.strip()
                    if t in voc:
                        rows.append(i)
                        cols.append(voc[t])
        A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(s), len(voc)))
        A.data[:] = 1.0
        if normalize:
            norm = np.sqrt(np.asarray(A.sum(axis=1)).ravel())
            norm[norm == 0] = 1
            A = sparse.diags(1 / norm) @ A
        return A.tocsr()

    def embed(self, df: pd.DataFrame) -> np.ndarray:
        E = self.svd.transform(self._features(df))
        nrm = np.linalg.norm(E, axis=1, keepdims=True)
        nrm[nrm == 0] = 1
        return E / nrm

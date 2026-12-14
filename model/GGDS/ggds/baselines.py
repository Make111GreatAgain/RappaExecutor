"""对比基线（用于结题对比实验）：
  IndependentSampler —— 各列独立按边缘分布采样（不建模任何依赖，不做约束修复）
  GaussianCopulaSampler —— 全局高斯 Copula 生成数值（不建图），类别/缺失模式随机捐赠，做约束修复
图消融（无图随机配对插值）直接使用 GraphGuidedSynthesizer(context_mode="random_same"/"random_global")。
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .constraints import ConstraintEngine
from .encoder import MixedEncoder, num_to_date
from .schema import infer_schema


class IndependentSampler:
    def __init__(self, cfg: Dict):
        self.cfg = cfg

    def fit(self, df: pd.DataFrame):
        self.real = df.reset_index(drop=True)
        self.schema = infer_schema(self.real, self.cfg)
        self.rng = np.random.default_rng(self.cfg["seed"] + 1)
        return self

    def sample(self, n: int) -> pd.DataFrame:
        out = {}
        for c in self.real.columns:
            out[c] = self.real[c].to_numpy()[self.rng.integers(0, len(self.real), n)]
        syn = pd.DataFrame(out)
        for c in self.schema.cols("id"):
            syn[c] = np.arange(n) + int(self.real[c].max()) + 1
        return syn


class GaussianCopulaSampler:
    def __init__(self, cfg: Dict):
        self.cfg = cfg

    def fit(self, df: pd.DataFrame):
        self.real = df.reset_index(drop=True)
        self.schema = infer_schema(self.real, self.cfg)
        self.enc = MixedEncoder(self.schema, self.cfg).fit(self.real)
        Z = self.enc.to_latent(self.real)
        self.mask = np.isnan(Z)
        Zf = np.where(self.mask, 0.0, Z)
        self.mu = Zf.mean(axis=0)
        self.cov = np.cov(Zf, rowvar=False) + 1e-6 * np.eye(Z.shape[1])
        self.ce = ConstraintEngine(self.cfg, self.schema, self.real)
        self.rng = np.random.default_rng(self.cfg["seed"] + 2)
        return self

    def sample(self, n: int) -> pd.DataFrame:
        donors = self.rng.integers(0, len(self.real), n)
        Zs = self.rng.multivariate_normal(self.mu, self.cov, n)
        Zs[self.mask[donors]] = np.nan
        X = self.enc.from_latent(Zs)
        syn = self.real.iloc[donors].reset_index(drop=True).copy()
        for j, c in enumerate(self.enc.num_cols):
            syn[c] = num_to_date(X[:, j]) if self.schema.roles[c] == "date" else X[:, j]
        for c in self.schema.cols("id"):
            syn[c] = np.arange(n) + int(self.real[c].max()) + 1
        return self.ce.repair(syn)

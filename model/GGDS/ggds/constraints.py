"""约束引擎：对合成数据做修复（repair），并对任意数据做约束校验（check）。

支持的规则（均在配置 constraints 节中声明，列名支持通配符）：
  date_diff                 由日期列推导年限列
  availability (自动学习)   条件列 < 阈值 ⇒ 该列缺失
  nonpositive / nonnegative 符号约束
  upper_bound_if_negative   若 b<0 则 a<=b（回撤至少等于区间亏损）
  monotone_chains           多列单调链（更长窗口回撤更深）
  formulas / conditional_formulas  派生列公式
  clip_to_range             数值落在真实数据取值范围内
  函数依赖一致性            层级块组合必须在真实数据中出现过
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .config import expand
from .schema import Schema


class ConstraintEngine:
    def __init__(self, cfg: Dict, schema: Schema, real: pd.DataFrame):
        self.c = cfg["constraints"]
        self.schema = schema
        cols = list(real.columns)
        self.nonpos = expand(self.c.get("nonpositive", []), cols)
        self.nonneg = expand(self.c.get("nonnegative", []), cols)
        self.chains = [ch for ch in self.c.get("monotone_chains", [])]
        self.bounds = [tuple(x) for x in self.c.get("upper_bound_if_negative", [])]
        self.formulas = dict(self.c.get("formulas", {}))
        self.cond_formulas = list(self.c.get("conditional_formulas", []))
        derived = set(self.formulas) | {f["target"] for f in self.cond_formulas}
        dd = self.c.get("date_diff")
        if dd:
            derived.add(dd["target"])
        self.derived = derived
        num = schema.cols("numeric")
        self.ranges = {c: (float(real[c].min()), float(real[c].max())) for c in num if c not in derived}
        # 函数依赖块：真实出现过的组合
        self.block_combos = []
        for b in schema.blocks:
            if len(b) > 1:
                self.block_combos.append((b, set(map(tuple, real[b].astype(str).to_numpy()))))
        # 派生比值越界修正：{目标列: 分母列}，目标越出真实范围时截断并反解分母，保持公式严格成立
        self.range_fix = dict(self.c.get("formula_range_fix") or {})
        self.target_ranges = {t: (float(real[t].quantile(0.0)), float(real[t].quantile(1.0)))
                              for t in self.range_fix if t in real.columns}
        self.real_keys = {c: set(real[c].dropna().tolist()) for c in schema.cols("key") + schema.cols("text")}

    # ------------------------------------------------------------------
    def _age(self, df: pd.DataFrame) -> pd.Series:
        dd = self.c["date_diff"]
        d = pd.to_datetime(df[dd["date_col"]].astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
        ref = pd.to_datetime(str(dd["ref"]), format="%Y%m%d")
        return ((ref - d).dt.days / 365).round(dd.get("round", 2))

    def _formula_values(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        out = {}
        with np.errstate(all="ignore"):
            for t, expr in self.formulas.items():
                out[t] = df.eval(expr)
            for f in self.cond_formulas:
                a = df.eval(f["expr"])
                b = df.eval(f["else"]) if f.get("else") else pd.Series(np.nan, index=df.index)
                out[f["target"]] = a.where(df.eval(f["when"]), b)
        return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in out.items()}

    def repair(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if self.c.get("date_diff"):
            df[self.c["date_diff"]["target"]] = self._age(df)
        cond = self.schema.availability_condition
        for col, thr in self.schema.availability.items():
            df.loc[df[cond] < thr - 1e-9, col] = np.nan
        if self.c.get("clip_to_range", True):
            for col, (lo, hi) in self.ranges.items():
                df[col] = df[col].clip(lo, hi)
        for col in self.nonpos:
            df[col] = df[col].clip(upper=0)
        for col in self.nonneg:
            df[col] = df[col].clip(lower=0)
        for a, b in self.bounds:
            m = (df[b] < 0) & df[a].notna()
            df.loc[m, a] = np.minimum(df.loc[m, a], df.loc[m, b])
        for ch in self.chains:
            cols = ch["cols"]
            X = df[cols].to_numpy(dtype=float)
            run = np.full(len(df), np.nan)
            for j in range(X.shape[1]):
                if ch.get("direction", "nonincreasing") == "nonincreasing":
                    run = np.fmin(run, X[:, j])
                else:
                    run = np.fmax(run, X[:, j])
                X[:, j] = np.where(np.isnan(X[:, j]), np.nan, run)
            df[cols] = X
        for t, v in self._formula_values(df).items():
            df[t] = v
        if self.range_fix:
            for t, den in self.range_fix.items():
                lo, hi = self.target_ranges[t]
                v = df[t]
                clipped = v.clip(lo, hi)
                m = v.notna() & (v != clipped) & (clipped != 0)
                if m.any():
                    df.loc[m, den] = df.loc[m, den] * (v[m] / clipped[m])
            for t, v in self._formula_values(df).items():
                df[t] = v
        for col, nd in (self.c.get("round") or {}).items():
            df[col] = df[col].round(nd)
        return df

    # ------------------------------------------------------------------
    def check(self, df: pd.DataFrame, tol: float = 1e-6) -> Dict[str, float]:
        """返回各规则的违反率（违反行数 / 适用行数），及任一违反的行占比。"""
        n = len(df)
        bad_any = np.zeros(n, bool)
        res: Dict[str, float] = {}

        def rec(name, bad, applicable=None):
            nonlocal bad_any
            bad = np.asarray(bad, bool)
            app = np.ones(n, bool) if applicable is None else np.asarray(applicable, bool)
            res[name] = float(bad[app].mean()) if app.any() else 0.0
            bad_any |= bad & app

        if self.c.get("date_diff"):
            t = self.c["date_diff"]["target"]
            rec("年限=日期推导", (self._age(df) - df[t]).abs().to_numpy() > 0.011)
        cond = self.schema.availability_condition
        if self.schema.availability:
            b = np.zeros(n, bool)
            for col, thr in self.schema.availability.items():
                b |= ((df[cond] < thr - 1e-9) & df[col].notna()).to_numpy()
            rec("窗口可得性", b)
        if self.nonpos or self.nonneg:
            b = np.zeros(n, bool)
            for col in self.nonpos:
                b |= (df[col] > tol).to_numpy()
            for col in self.nonneg:
                b |= (df[col] < -tol).to_numpy()
            rec("符号约束", b)
        if self.bounds:
            b = np.zeros(n, bool)
            for a, bb in self.bounds:
                b |= ((df[bb] < 0) & (df[a] > df[bb] + tol)).to_numpy()
            rec("回撤≥区间亏损", b)
        for i, ch in enumerate(self.chains):
            X = df[ch["cols"]].to_numpy(dtype=float)
            b = np.zeros(n, bool)
            for j in range(1, X.shape[1]):
                prev = np.fmin.accumulate(np.where(np.isnan(X[:, :j]), np.inf, X[:, :j]), axis=1)[:, -1]
                cur = X[:, j]
                b |= ~np.isnan(cur) & np.isfinite(prev) & (cur > prev + tol)
            rec(f"单调链{i + 1}", b)
        if self.formulas or self.cond_formulas:
            b = np.zeros(n, bool)
            for t, v in self._formula_values(df).items():
                a = df[t].to_numpy(dtype=float)
                e = v.to_numpy(dtype=float)
                both = ~np.isnan(a) & ~np.isnan(e)
                b |= both & (np.abs(a - e) > 0.01 * np.abs(e) + 0.01)
            rec("派生公式", b)
        if self.block_combos:
            b = np.zeros(n, bool)
            for cols, combos in self.block_combos:
                tup = map(tuple, df[cols].astype(str).to_numpy())
                b |= np.fromiter((t not in combos for t in tup), bool, count=n)
            rec("层级/函数依赖一致", b)
        res["任一约束违反"] = float(bad_any.mean())
        return res

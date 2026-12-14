"""图引导数据合成器（Graph-Guided Data Synthesizer, GGDS）

拟合阶段
  1. 模式推断：字段角色、函数依赖层级块、共缺失继承组、可得性规则
  2. 混合编码：数值→分位数正态潜空间 Z；全字段→低维嵌入 E
  3. 多关系建图：KNN / 同属性 / 多标签重叠 → 融合加权图 W，Louvain 社区划分

采样阶段（对每条新记录）
  a. 种子选择：按社区分层（保持簇结构比例并最大化覆盖），或均匀 / 按度 / 按逆度
  b. 图上下文：从种子出发做带重启随机游走，访问频次构成局部上下文分布
  c. 伙伴选择：在上下文中（同层级根类别约束下）按访问频次抽取插值伙伴
  d. 数值生成：潜空间插值 z = z_s + λ(z_p − z_s) + η(z_a − z_b)，
     其中差分噪声取自上下文两点之差，自适应局部流形；缺失模式随种子
  e. 类别生成：层级根块整体继承自种子；其余继承组整体复制自“捐赠者”（种子或上下文邻居）
  f. 多标签：以捐赠者标签集为骨架，按比例替换为上下文标签分布中的标签
  g. 文本/编码：名称片段重组、经理池采样、新主键与不冲突编码
  h. 约束修复：日期→年限、窗口可得性、符号、回撤单调链、派生公式、取值范围
  并为每条合成记录输出溯源信息（种子、伙伴、λ、社区、上下文规模）。
"""
from __future__ import annotations

import pickle
import time
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import load_config
from .constraints import ConstraintEngine
from .encoder import MixedEncoder, num_to_date
from .graph import Graph, GraphBuilder
from .schema import Schema, infer_schema
from .textgen import NameGenerator, PersonGenerator


class GraphGuidedSynthesizer:
    def __init__(self, cfg: Optional[Dict] = None, context_mode: str = "graph", verbose: bool = True):
        """context_mode: graph（图引导，默认） | random_same（无图，同类随机，消融） |
        random_global（无图无约束，全局随机，消融）"""
        self.cfg = cfg or load_config()
        self.context_mode = context_mode
        self.verbose = verbose

    def log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    # ==================================================================
    def fit(self, df: pd.DataFrame, graph: Optional[Graph] = None) -> "GraphGuidedSynthesizer":
        t0 = time.time()
        self.real = df.reset_index(drop=True).copy()
        self.schema: Schema = infer_schema(self.real, self.cfg)
        self.log("[1/4] 模式推断完成\n" + self.schema.summary())
        self.encoder = MixedEncoder(self.schema, self.cfg).fit(self.real)
        self.Z = self.encoder.to_latent(self.real)
        self.E = self.encoder.embed(self.real)
        self.log(f"[2/4] 混合编码完成：潜空间维度 {self.Z.shape[1]}，嵌入维度 {self.E.shape[1]}")
        if self.context_mode == "graph":
            self.graph = graph or GraphBuilder(self.cfg, self.schema).build(self.real, self.E, self.encoder,
                                                                            verbose=self.verbose)
            st = self.graph.stats()
            self.log(f"[3/4] 图构建完成：边 {st['边数']}，平均度 {st['平均度']:.1f}，"
                     f"社区 {st['社区数']}，模块度 {st['模块度']:.3f}")
        else:
            self.graph = None
            self.log("[3/4] 消融模式：不建图（context_mode=%s）" % self.context_mode)
        self.constraints = ConstraintEngine(self.cfg, self.schema, self.real)
        self._prepare()
        self.log(f"[4/4] 拟合完成，用时 {time.time() - t0:.1f}s")
        return self

    def _prepare(self):
        sc, s = self.cfg["synth"], self.schema
        self.rng = np.random.default_rng(self.cfg["seed"])
        n = len(self.real)
        same = [c for c in (sc.get("partner_same") or []) if c in self.real.columns]
        if self.context_mode == "random_global":
            same = []
        self.same_cols = same
        if same:
            key = self.real[same].astype(str).agg("|".join, axis=1).to_numpy()
        else:
            key = np.zeros(n, dtype=object).astype(str)
        self.same_key = key
        self.same_groups = {k: np.asarray(v) for k, v in pd.Series(np.arange(n)).groupby(key).groups.items()}
        # 文本、人名生成器
        company = next((c for c in s.cols("categorical") if c in ("mgr_nm",)), None)
        if company is None:  # 退化：取与文本列关联最强的类别列
            company = s.root_col
        self.company_col = company
        texts = s.cols("text")
        self.namegen = None
        if texts:
            short = min(texts, key=lambda c: self.real[c].astype(str).str.len().mean())
            full = max(texts, key=lambda c: self.real[c].astype(str).str.len().mean()) if len(texts) > 1 else None
            self.namegen = NameGenerator(short, full, company, sc.get("name_marker", ""), self.rng).fit(
                self.real, groups=self.real[s.root_col].astype(str).to_numpy() if s.root_col else None)
            self.text_short, self.text_full = short, full
        gkey = self.real[s.root_col].astype(str).to_numpy() if s.root_col else None
        self.persongens = {c: PersonGenerator(c, company, sep, sc.get("person_mode", "pool"), self.rng).fit(self.real, gkey)
                           for c, sep in s.person_sep.items()}
        self.ml_tokens = {c: [v.split(s.multilabel_sep[c]) if isinstance(v, str) else None
                              for v in self.real[c].to_numpy()] for c in s.cols("multilabel")}
        # 可得性规则的列索引
        num_cols = self.encoder.num_cols
        self.av_idx = {num_cols.index(c): t for c, t in s.availability.items() if c in num_cols}

    # ==================================================================
    def _choose_seeds(self, n: int) -> np.ndarray:
        N = len(self.real)
        strat = self.cfg["synth"]["seed_strategy"]
        rng = self.rng
        if self.graph is None or strat == "uniform":
            return rng.integers(0, N, n)
        if strat in ("degree", "inverse_degree"):
            deg = self.graph.degree().astype(float) + 1
            p = deg if strat == "degree" else 1 / deg
            return rng.choice(N, n, p=p / p.sum())
        # community：按社区规模比例分配名额（最大余数法），社区内无放回循环抽取
        lab = self.graph.communities
        cids, sizes = np.unique(lab, return_counts=True)
        quota = sizes / sizes.sum() * n
        cnt = np.floor(quota).astype(int)
        rem = n - cnt.sum()
        cnt[np.argsort(-(quota - cnt))[:rem]] += 1
        out = []
        for c, k in zip(cids, cnt):
            members = np.where(lab == c)[0]
            reps = int(np.ceil(k / len(members)))
            perm = np.concatenate([rng.permutation(members) for _ in range(max(reps, 1))])[:k]
            out.append(perm)
        seeds = np.concatenate(out)
        return rng.permutation(seeds)

    def _context(self, s: int):
        """返回 (上下文节点数组, 权重)。图模式下为随机游走访问频次。"""
        rng = self.rng
        sc = self.cfg["synth"]
        grp = self.same_groups[self.same_key[s]]
        if self.graph is None:
            pool = grp if self.context_mode == "random_same" else np.arange(len(self.real))
            ctx = rng.choice(pool, size=min(12, len(pool)), replace=False)
            return ctx, np.ones(len(ctx))
        W = self.graph.W
        visits: Dict[int, float] = {}
        for _ in range(sc["num_walks"]):
            cur = s
            for _ in range(sc["walk_length"]):
                a, b = W.indptr[cur], W.indptr[cur + 1]
                if b == a:
                    break
                w = W.data[a:b]
                cur = int(W.indices[a + rng.choice(b - a, p=w / w.sum())])
                visits[cur] = visits.get(cur, 0) + 1
                if rng.random() < sc["restart_prob"]:
                    cur = s
        visits.pop(s, None)
        if not visits:
            return np.array([s]), np.ones(1)
        ctx = np.fromiter(visits.keys(), int)
        w = np.fromiter(visits.values(), float)
        if self.same_cols:
            m = self.same_key[ctx] == self.same_key[s]
            if m.any():
                ctx, w = ctx[m], w[m]
            else:  # 上下文中无同类：退回到图邻居中的同类，再退回同类随机
                nb, nw = self.graph.neighbors(s)
                m2 = self.same_key[nb] == self.same_key[s]
                if m2.any():
                    ctx, w = nb[m2], nw[m2]
                elif len(grp) > 1:
                    ctx = rng.choice(grp[grp != s], size=min(5, len(grp) - 1), replace=False)
                    w = np.ones(len(ctx))
                else:
                    ctx, w = np.array([s]), np.ones(1)
        return ctx, w

    # ==================================================================
    def sample(self, n: int, return_provenance: bool = False):
        """生成 n 条记录。若启用隐私守卫，过于贴近任一真实记录的样本会被拒绝并重新生成。"""
        guard = self.cfg["synth"].get("privacy_guard") or {}
        if not guard.get("enabled"):
            res = self._sample(n, return_provenance)
            self._commit_ids(res[0] if return_provenance else res)
            return res
        t0 = time.time()
        if not hasattr(self, "_nn_real"):
            from sklearn.neighbors import NearestNeighbors
            self._nn_real = NearestNeighbors(n_neighbors=2).fit(self.E)
            # 每条真实记录到其它真实记录的最近距离（局部密度尺度）
            self._r_local = np.maximum(self._nn_real.kneighbors(self.E)[0][:, 1], 1e-9)
        alpha = float(guard.get("alpha", 0.5))
        verbose, self.verbose = self.verbose, False
        keep_s, keep_p, total, rounds = [], [], 0, 0
        need = n
        while need > 0 and rounds < guard.get("max_rounds", 8):
            m = int(need * 1.3) + 10
            syn, prov = self._sample(m, True)
            d, j = self._nn_real.kneighbors(self.encoder.embed(syn), n_neighbors=1)
            # 局部自适应判据：到最近真实记录的距离 ≥ α × 该真实记录自身的最近邻距离
            ok = np.where(d.ravel() >= alpha * self._r_local[j.ravel()])[0][:need]
            keep_s.append(syn.iloc[ok]); keep_p.append(prov.iloc[ok])
            need -= len(ok); total += m; rounds += 1
        self.verbose = verbose
        syn = pd.concat(keep_s, ignore_index=True)
        prov = pd.concat(keep_p, ignore_index=True)
        if need > 0:
            self.log(f"[隐私守卫] 达到最大轮数，仅得到 {len(syn)}/{n} 条；可降低 privacy_guard.alpha")
        idc = self.schema.cols("id")
        if idc:  # 重新连续编号
            new = np.arange(len(syn)) + self._next_id(idc[0])
            prov["synthetic_" + idc[0]] = new
            syn[idc[0]] = new
        self._commit_ids(syn)
        self.guard_stats = {"alpha": alpha, "accept_rate": len(syn) / max(total, 1)}
        self.log(f"[采样] 生成 {len(syn)} 条（隐私守卫 α={alpha}，接受率 "
                 f"{self.guard_stats['accept_rate']:.1%}），用时 {time.time() - t0:.1f}s")
        return (syn, prov) if return_provenance else syn

    def _sample(self, n: int, return_provenance: bool = False):
        t0 = time.time()
        rng, sc, s = self.rng, self.cfg["synth"], self.schema
        seeds = self._choose_seeds(n)
        partners = np.empty(n, int)
        noise_a = np.empty(n, int)
        noise_b = np.empty(n, int)
        ctx_size = np.empty(n, int)
        group_donor = {gi: np.empty(n, int) for gi in range(len(s.donor_groups))}
        ml_ctx = []
        for i, sd in enumerate(seeds):
            ctx, w = self._context(int(sd))
            p = w / w.sum()
            ctx_size[i] = len(ctx)
            partners[i] = ctx[rng.choice(len(ctx), p=p)]
            pool = np.concatenate([ctx, [sd]])
            noise_a[i], noise_b[i] = rng.choice(pool, 2)
            for gi in group_donor:
                group_donor[gi][i] = sd if rng.random() >= sc["donor_mix"] else ctx[rng.choice(len(ctx), p=p)]
            ml_ctx.append(ctx)

        # ---------- 数值：潜空间插值 + 差分噪声 ----------
        a_, b_ = sc["lambda_beta"]
        lam = rng.beta(a_, b_, n) * sc["lambda_max"]
        Zs, Zp = self.Z[seeds], self.Z[partners]
        Zp_f = np.where(np.isnan(Zp), Zs, Zp)
        Zn = self.Z[noise_a] - self.Z[noise_b]
        Zn = np.where(np.isnan(Zn), 0.0, Zn)
        eta = rng.normal(0, sc["noise_scale"], (n, 1))
        Znew = Zs + lam[:, None] * (Zp_f - Zs) + eta * Zn      # 缺失模式随种子（Zs 为 NaN 处保持 NaN）
        X = self.encoder.from_latent(Znew)
        num_cols = self.encoder.num_cols
        out = {c: X[:, j] for j, c in enumerate(num_cols)}

        # 可得性条件列（存续年限）：限制在种子缺失模式所允许的区间内，保证指标可得性自洽
        self._clip_condition(out, seeds)
        # 条件列变长后种子缺失、但规则要求可得的列：用伙伴/上下文填补
        self._fill_required(out, seeds, partners, ml_ctx)

        # ---------- 类别：根块继承种子，其余组复制自捐赠者 ----------
        R = self.real
        for c in s.root_block:
            out[c] = R[c].to_numpy()[seeds]
        for gi, cols in enumerate(s.donor_groups):
            d = group_donor[gi]
            for c in cols:
                out[c] = R[c].to_numpy()[d]
        covered = set(s.root_block) | {c for g in s.donor_groups for c in g}
        for c in s.cols("categorical"):
            if c not in covered:
                out[c] = R[c].to_numpy()[seeds]
        for c in s.cols("datetime") + s.cols("constant"):
            out[c] = R[c].to_numpy()[seeds]

        # ---------- 多标签：骨架 + 上下文标签替换 ----------
        for c in s.cols("multilabel"):
            sep = s.multilabel_sep[c]
            gi = next(g for g, cols in enumerate(s.donor_groups) if c in cols)
            donors = group_donor[gi]
            toks = self.ml_tokens[c]
            vals = []
            for i in range(n):
                base = toks[donors[i]]
                if base is None:
                    vals.append(np.nan)
                    continue
                base = list(base)
                cand = [t for j in ml_ctx[i] if toks[j] is not None for t in toks[j]]
                if cand:
                    for k in range(len(base)):
                        if rng.random() < sc["multilabel_mix"]:
                            t = cand[rng.integers(len(cand))]
                            if t not in base:
                                base[k] = t
                vals.append(sep.join(base))
            out[c] = np.array(vals, dtype=object)

        # ---------- 人名 / 文本 / 主键 ----------
        company = out.get(self.company_col)
        for c, gen in self.persongens.items():
            ks = [len(v.split(gen.sep)) if isinstance(v, str) else 0 for v in R[c].to_numpy()[seeds]]
            grp = out[s.root_col].astype(str) if s.root_col else [None] * n
            out[c] = np.array([gen.generate(company[i], ks[i], grp[i]) for i in range(n)], dtype=object)
        if self.namegen is not None:
            names = [self.namegen.generate(int(seeds[i]), int(partners[i]), company[i]) for i in range(n)]
            out[self.text_short] = np.array([x[0] for x in names], dtype=object)
            if self.text_full:
                out[self.text_full] = np.array([x[1] for x in names], dtype=object)
        for c in s.cols("text"):
            if c not in out:
                out[c] = R[c].to_numpy()[seeds]
        for c in s.cols("id"):
            out[c] = np.arange(n) + self._next_id(c)
        for c in s.cols("key"):
            out[c] = self._new_keys(R[c], n, c)

        syn = pd.DataFrame({c: out[c] for c in R.columns})
        # 日期列还原为 yyyymmdd
        for c in s.cols("date"):
            syn[c] = num_to_date(syn[c].to_numpy(dtype=float))
        syn = self.constraints.repair(syn)
        syn = self._cast(syn)
        self.log(f"[采样] 生成 {n} 条，用时 {time.time() - t0:.1f}s")
        if not return_provenance:
            return syn
        prov = pd.DataFrame({
            "synthetic_" + (s.cols("id")[0] if s.cols("id") else "row"): syn[s.cols("id")[0]] if s.cols("id") else np.arange(n),
            "seed_row": seeds, "partner_row": partners,
            "seed_id": R[s.cols("id")[0]].to_numpy()[seeds] if s.cols("id") else seeds,
            "partner_id": R[s.cols("id")[0]].to_numpy()[partners] if s.cols("id") else partners,
            "lambda": lam.round(4), "eta": eta.ravel().round(4),
            "community": self.graph.communities[seeds] if self.graph is not None else -1,
            "context_size": ctx_size,
        })
        return syn, prov

    # ------------------------------------------------------------------
    def _clip_condition(self, out, seeds):
        s = self.schema
        cond = s.availability_condition
        if not s.availability or cond is None:
            return
        rules = s.availability
        seed_obs = self.real[list(rules)].notna().to_numpy()[seeds]
        thr = np.array([rules[c] for c in rules])
        lo = np.where(seed_obs, thr[None, :], -np.inf).max(axis=1)
        hi = np.where(~seed_obs, thr[None, :], np.inf).min(axis=1) - 0.011
        ok = lo <= hi
        dd = self.cfg["constraints"].get("date_diff")
        if dd and dd["target"] == cond and dd["date_col"] in out:
            ref = (pd.Timestamp(str(dd["ref"])) - pd.Timestamp("1970-01-01")).days
            age = (ref - out[dd["date_col"]]) / 365
            new = np.where(ok, np.clip(age, np.maximum(lo, 0.0), hi), age)
            out[dd["date_col"]] = ref - new * 365
            out[cond] = new
        elif cond in out:
            out[cond] = np.where(ok, np.clip(out[cond], lo, hi), out[cond])

    def _fill_required(self, out, seeds, partners, ctxs):
        s = self.schema
        cond = s.availability_condition
        if not s.availability:
            return
        dd = self.cfg["constraints"].get("date_diff")
        if dd and dd["target"] == cond:
            ref = (pd.Timestamp(str(dd["ref"])) - pd.Timestamp("1970-01-01")).days
            age = (ref - out[dd["date_col"]]) / 365
        else:
            age = out[cond]
        for c, t in s.availability.items():
            need = np.isnan(out[c]) & (age >= t)
            if not need.any():
                continue
            col = self.real[c].to_numpy(dtype=float)
            for i in np.where(need)[0]:
                cand = [partners[i]] + list(ctxs[i])
                vals = col[cand]
                vals = vals[~np.isnan(vals)]
                if len(vals):
                    out[c][i] = vals[0]

    def _next_id(self, c: str) -> int:
        """跨批次连续编号：同一模型多次 sample 不会产生重复主键。"""
        if not hasattr(self, "_id_cursor"):
            self._id_cursor = {}
        return self._id_cursor.get(c, int(self.real[c].max()) + 1)

    def _commit_ids(self, syn: pd.DataFrame):
        if not hasattr(self, "_id_cursor"):
            self._id_cursor = {}
        for c in self.schema.cols("id"):
            self._id_cursor[c] = int(syn[c].max()) + 1

    def _new_keys(self, real: pd.Series, n: int, col: str = "") -> np.ndarray:
        if not hasattr(self, "_issued_keys"):
            self._issued_keys = {}
        used = self._issued_keys.setdefault(col, set(real.tolist()))
        lo, hi = int(real.min()), max(int(real.max()), 999999)
        out = []
        while len(out) < n:
            cand = self.rng.integers(lo, hi + 1, n * 2)
            for v in cand:
                if v not in used:
                    used.add(v)
                    out.append(int(v))
                    if len(out) == n:
                        break
        return np.array(out)

    def _cast(self, syn: pd.DataFrame) -> pd.DataFrame:
        for c in syn.columns:
            dt = self.schema.dtypes[c]
            try:
                if dt.startswith("int") and syn[c].notna().all():
                    syn[c] = syn[c].astype(dt)
                elif dt.startswith("datetime"):
                    syn[c] = pd.to_datetime(syn[c])
                elif dt.startswith("float"):
                    syn[c] = syn[c].astype(float)
            except (ValueError, TypeError):
                pass
        return syn

    # ------------------------------------------------------------------
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "GraphGuidedSynthesizer":
        with open(path, "rb") as f:
            return pickle.load(f)

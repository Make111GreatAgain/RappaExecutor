"""名称类文本生成：从真实数据学习“品牌 + 核心词 + 份额后缀 / 类型尾缀”的结构，
对种子与伙伴的核心词做片段重组，生成与真实数据不重名的新基金名称和全称；
以及基金经理名（同公司经理池采样或生成化名）。"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_COMPANY_SUFFIX = ["基金管理有限公司", "资产管理有限公司", "证券资产管理", "资产管理", "基金管理", "资管", "基金", "证券", "资产"]
_SHARE_RE = re.compile(r"^(.*[^A-Za-z])([A-Z])$")
_ASCII_RE = re.compile(r"[A-Za-z0-9]")
_DOUBLE_RE = re.compile(r"([\u4e00-\u9fff]{2})\1")   # 相邻重复的双字片段，如“纯债纯债”


def _strip_company(m: str) -> str:
    for s in _COMPANY_SUFFIX:
        if m.endswith(s) and len(m) > len(s) + 1:
            return m[: -len(s)]
    return m


def _best_prefix(names: List[str], default: str) -> str:
    """在一组名称中找覆盖率最高的公共前缀（2~8 字）。"""
    best, best_score = default, 0.0
    for L in range(2, 9):
        cnt = Counter(n[:L] for n in names if len(n) > L)
        if not cnt:
            break
        p, c = cnt.most_common(1)[0]
        cov = c / len(names)
        if cov >= 0.4 and cov * (1 + 0.15 * L) > best_score:
            best, best_score = p, cov * (1 + 0.15 * L)
    return best


def _chunks(s: str) -> List[str]:
    """把核心词切为 2 字片段（中文命名以双字词为主）。"""
    return [s[i:i + 2] for i in range(0, len(s), 2)]


class NameGenerator:
    def __init__(self, name_col: str, full_col: Optional[str], company_col: str, marker: str = "",
                 rng: Optional[np.random.Generator] = None):
        self.name_col, self.full_col, self.company_col = name_col, full_col, company_col
        self.marker = marker
        self.rng = rng or np.random.default_rng(0)

    def fit(self, df: pd.DataFrame, groups: Optional[np.ndarray] = None) -> "NameGenerator":
        """groups: 每行的类别键（如三级分类），用于限制补充片段来自同类基金名称。"""
        self.short_brand, self.full_brand = {}, {}
        for m, g in df.groupby(self.company_col):
            base = _strip_company(str(m))
            self.short_brand[m] = _best_prefix(g[self.name_col].astype(str).tolist(), base)
            if self.full_col:
                self.full_brand[m] = _best_prefix(g[self.full_col].astype(str).tolist(), base)
        self.used_names = set(df[self.name_col].astype(str))
        self.used_full = set(df[self.full_col].astype(str)) if self.full_col else set()
        self.parts = [self._decompose(r) for r in df[[self.name_col, self.company_col] +
                                                    ([self.full_col] if self.full_col else [])].itertuples(index=False)]
        self.groups = np.asarray(groups) if groups is not None else np.zeros(len(df), dtype=object)
        pools = defaultdict(list)
        for g, p in zip(self.groups, self.parts):
            if not _ASCII_RE.search(p["core"]):
                pools[g].extend(c for c in _chunks(p["core"]) if len(c) == 2)
        allc = [c for v in pools.values() for c in v]
        self.chunk_pools = {g: (v if len(v) >= 10 else allc) for g, v in pools.items()}
        self.chunk_pool = allc
        return self

    def _decompose(self, row) -> Dict:
        name, comp = str(row[0]), row[1]
        full = str(row[2]) if self.full_col else ""
        sb = self.short_brand.get(comp, "")
        style, core, share = "plain", name, ""
        if sb and name.startswith(sb) and len(name) > len(sb):
            style, core = "prefix", name[len(sb):]
        elif sb and name.endswith(sb) and len(name) > len(sb):
            style, core = "suffix", name[: -len(sb)]
        m = _SHARE_RE.match(core)
        if m and len(core) > 2:
            core, share = m.group(1), m.group(2)
        out = {"style": style, "core": core, "share": share, "mid": "", "tail": ""}
        if full:
            fb = self.full_brand.get(comp, "")
            rest = full[len(fb):] if fb and full.startswith(fb) else full
            pos = rest.find(core) if core else -1
            if pos >= 0:
                out["mid"], out["tail"] = rest[: pos + len(core)], rest[pos + len(core):]
            else:
                out["mid"], out["tail"] = rest, ""
        return out

    def _frag(self, g) -> str:
        pool = self.chunk_pools.get(g, self.chunk_pool)
        return str(pool[self.rng.integers(len(pool))])

    def _recombine(self, a: str, b: str, g=None) -> Tuple[str, str, str]:
        """返回 (新核心词, 被替换的种子片段, 替换成的片段)。指数/ETF 类（含字母数字）核心词不重组。"""
        if _ASCII_RE.search(a) or len(a) < 2:
            return a, "", ""
        ca = _chunks(a)
        cb = _chunks(b) if b and not _ASCII_RE.search(b) else []
        ha = max(1, len(ca) // 2)
        old = "".join(ca[ha:])
        if cb:
            hb = len(cb) // 2
            rep = "".join(cb[hb:] or cb[-1:])
        else:
            rep = self._frag(g)
        return "".join(ca[:ha]) + rep, old, rep

    @staticmethod
    def _edit_full(rest: str, seed_core: str, new_core: str, old: str, rep: str, head: str) -> str:
        """把对简称核心词的修改同步到全称中（保持全称其余部分不变）。"""
        if new_core != seed_core:
            if seed_core and seed_core in rest:
                rest = rest.replace(seed_core, new_core, 1)
            elif old and old in rest:
                rest = rest.replace(old, rep, 1)
            else:
                first = new_core[: len(new_core) - len(rep)] if rep else new_core
                pos = rest.find(first) if first else -1
                rest = rest[: pos + len(first)] + rep + rest[pos + len(first):] if pos >= 0 else new_core + rest
        return head + rest

    def generate(self, seed_idx: int, partner_idx: int, company: str) -> Tuple[str, str]:
        ps, pp = self.parts[seed_idx], self.parts[partner_idx]
        sb = self.short_brand.get(company, _strip_company(str(company)))
        fb = self.full_brand.get(company, sb)
        g = self.groups[seed_idx]
        core, old, rep = self._recombine(ps["core"], pp["core"], g)
        head = ""     # 重名时插入的双字片段（同时作用于简称与全称）
        name = full = ""
        for attempt in range(15):
            c = head + core
            if ps["style"] == "suffix":
                name = c + sb
            elif ps["style"] == "prefix":
                name = sb + c + ps["share"]
            else:
                name = c + ps["share"]
            name = name + self.marker
            if self.full_col:
                rest = ps["mid"] + ps["tail"]
                full = fb + self._edit_full(rest, ps["core"], core, old, rep, head)
            if (name not in self.used_names and (not self.full_col or full not in self.used_full)
                    and not _DOUBLE_RE.search(name)):
                break
            for _ in range(10):   # 避免插入片段与核心词开头重复（如“红利红利…”）
                head = self._frag(g)
                if head not in core:
                    break
            if _DOUBLE_RE.search(c) or attempt >= 5:   # 片段重复或多次重名：换一个伙伴片段重组
                head = ""
                core, old, rep = self._recombine(ps["core"], self.parts[self.rng.integers(len(self.parts))]["core"], g)
        k = 2
        while name in self.used_names or (self.full_col and full in self.used_full):   # 兜底：保证唯一
            name, full = f"{name}{k}", (f"{full}{k}" if self.full_col else full)
            k += 1
        self.used_names.add(name)
        if self.full_col:
            self.used_full.add(full)
        return name, full


class PersonGenerator:
    """基金经理名：pool 模式从同公司真实经理池采样；pseudo 模式按姓/名字频生成化名。"""

    def __init__(self, col: str, company_col: str, sep: str, mode: str = "pool",
                 rng: Optional[np.random.Generator] = None):
        self.col, self.company_col, self.sep, self.mode = col, company_col, sep, mode
        self.rng = rng or np.random.default_rng(0)

    def fit(self, df: pd.DataFrame, groups: Optional[np.ndarray] = None) -> "PersonGenerator":
        """groups：每行的类别键（如三级分类）。生成时优先从“同公司 + 同类别”的经理池采样，
        使“同经理”关系保持真实的类型内聚性；该池为空时退回同公司经理池。"""
        self.pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.group_pool: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
        if groups is not None:
            tmp = pd.DataFrame({"c": df[self.company_col].to_numpy(), "g": np.asarray(groups),
                                "p": df[self.col].to_numpy()})
            for (m, gk), g in tmp.groupby(["c", "g"]):
                toks = g["p"].dropna().astype(str).str.split(self.sep).explode().str.strip()
                cnt = Counter(t for t in toks if t)
                if cnt:
                    names, w = zip(*cnt.items())
                    self.group_pool[(m, gk)] = (np.array(names), np.array(w, float) / sum(w))
        allnames = Counter()
        for m, g in df.groupby(self.company_col):
            toks = g[self.col].dropna().astype(str).str.split(self.sep).explode().str.strip()
            cnt = Counter(t for t in toks if t)
            allnames.update(cnt)
            if cnt:
                names, w = zip(*cnt.items())
                self.pool[m] = (np.array(names), np.array(w, float) / sum(w))
        names, w = zip(*allnames.items())
        self.global_pool = (np.array(names), np.array(w, float) / sum(w))
        self.real = set(allnames)
        self.surnames = Counter(n[0] for n in allnames if 2 <= len(n) <= 3)
        self.given = Counter(ch for n in allnames if 2 <= len(n) <= 3 for ch in n[1:])
        return self

    def _pseudo(self) -> str:
        s, sw = zip(*self.surnames.items())
        g, gw = zip(*self.given.items())
        sw, gw = np.array(sw, float) / sum(sw), np.array(gw, float) / sum(gw)
        for _ in range(50):
            L = 1 if self.rng.random() < 0.3 else 2
            nm = self.rng.choice(s, p=sw) + "".join(self.rng.choice(g, size=L, p=gw))
            if nm not in self.real:
                return nm
        return nm

    def generate(self, company: str, k: int, group=None) -> str:
        if k <= 0:
            return np.nan
        if self.mode == "pseudo":
            return self.sep.join(self._pseudo() for _ in range(k))
        gp = self.group_pool.get((company, group)) if group is not None else None
        names, p = gp if gp is not None else self.pool.get(company, self.global_pool)
        k = min(k, len(names))
        return self.sep.join(self.rng.choice(names, size=k, replace=False, p=p))

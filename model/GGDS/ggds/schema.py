"""数据模式推断：字段角色、函数依赖层级块、共缺失分组、可得性（缺失）规则。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import expand


def _is_str(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _looks_like_yyyymmdd(s: pd.Series) -> bool:
    if not pd.api.types.is_integer_dtype(s):
        return False
    v = s.dropna()
    if v.empty or v.min() < 18000101 or v.max() > 21001231:
        return False
    parsed = pd.to_datetime(v.astype(str), format="%Y%m%d", errors="coerce")
    # 日期列通常取值很多；取值极少的 8 位整数更可能是分类编码（如 20010102）
    return parsed.notna().mean() > 0.99 and v.nunique() > 50


@dataclass
class Schema:
    columns: List[str]
    dtypes: Dict[str, str]
    roles: Dict[str, str]                      # 列 -> 角色
    multilabel_sep: Dict[str, str] = field(default_factory=dict)
    person_sep: Dict[str, str] = field(default_factory=dict)
    fds: List[Tuple[str, str, float]] = field(default_factory=list)
    blocks: List[List[str]] = field(default_factory=list)        # 函数依赖块
    root_block: List[str] = field(default_factory=list)
    root_col: Optional[str] = None
    donor_groups: List[List[str]] = field(default_factory=list)  # 联合继承的列组
    availability: Dict[str, float] = field(default_factory=dict)  # 列 -> 条件列阈值
    availability_condition: Optional[str] = None

    def cols(self, role: str) -> List[str]:
        return [c for c in self.columns if self.roles[c] == role]

    def summary(self) -> str:
        lines = ["字段角色:"]
        for r in ["id", "key", "constant", "date", "numeric", "categorical", "multilabel",
                  "person_list", "text", "datetime"]:
            cs = self.cols(r)
            if cs:
                lines.append(f"  {r:12s}({len(cs):2d}): {', '.join(cs)}")
        lines.append(f"层级根列: {self.root_col}  根块: {self.root_block}")
        lines.append("其它函数依赖块: " + "; ".join("+".join(b) for b in self.blocks if b != self.root_block))
        lines.append("联合继承组: " + " | ".join("+".join(g) for g in self.donor_groups))
        if self.availability:
            lines.append(f"可得性规则（{self.availability_condition} < 阈值 ⇒ 缺失）: "
                         + ", ".join(f"{c}<{t:g}" for c, t in self.availability.items()))
        return "\n".join(lines)


def _fd_strength(df: pd.DataFrame, a: str, b: str) -> float:
    sub = df[[a, b]].astype(str)
    counts = sub.groupby([a, b], sort=False).size()
    best = counts.groupby(level=0).max().sum()
    return float(best) / len(sub)


def _learn_availability(df: pd.DataFrame, cols: List[str], cond: str) -> Dict[str, float]:
    """对每列学习阈值 t：cond < t ⇔ 缺失。仅当规则准确且解释大部分缺失时采纳。"""
    rules: Dict[str, float] = {}
    c = df[cond].to_numpy(dtype=float)
    order = np.argsort(c, kind="mergesort")
    cs = c[order]
    for col in cols:
        miss = df[col].isna().to_numpy()[order]
        if miss.mean() < 0.01:
            continue
        # 预测：前 i 个（cond 最小的 i 个）为缺失
        cum_miss = np.concatenate([[0], np.cumsum(miss)])
        total_obs = (~miss).sum()
        cum_obs = np.concatenate([[0], np.cumsum(~miss)])
        # 正确数 = 前 i 个中的缺失 + 后面的观测
        correct = cum_miss + (total_obs - cum_obs)
        # 仅在值变化处切分
        valid = np.concatenate([[True], cs[1:] != cs[:-1], [True]])
        correct = np.where(valid, correct, -1)
        i = int(np.argmax(correct))
        acc = correct[i] / len(cs)
        recall = cum_miss[i] / max(miss.sum(), 1)
        if i == 0 or acc < 0.98 or recall < 0.9:
            continue
        thr = cs[i] if i < len(cs) else cs[-1] + 1e-9
        rules[col] = float(thr)
    return rules


def infer_schema(df: pd.DataFrame, cfg: Dict) -> Schema:
    sc = cfg["schema"]
    cols = list(df.columns)
    roles: Dict[str, str] = {}

    explicit = {
        "id": expand(sc["id_cols"], cols),
        "key": expand(sc["key_cols"], cols),
        "constant": expand(sc["constant_cols"], cols),
        "text": expand(sc["text_cols"], cols),
        "date": expand(sc["date_cols"], cols),
        "numeric": expand(sc["numeric_cols"], cols),
        "categorical": expand(sc["categorical_cols"], cols),
        "multilabel": [c for c in cols if c in (sc.get("multilabel_cols") or {})],
        "person_list": [c for c in cols if c in (sc.get("person_list_cols") or {})],
    }
    for r, cs in explicit.items():
        for c in cs:
            roles[c] = r

    n = len(df)
    for c in cols:
        if c in roles:
            continue
        s = df[c]
        nu = s.nunique(dropna=True)
        if nu <= 1:
            roles[c] = "constant"
        elif pd.api.types.is_datetime64_any_dtype(s):
            roles[c] = "datetime"
        elif _looks_like_yyyymmdd(s):
            roles[c] = "date"
        elif pd.api.types.is_integer_dtype(s) and nu == n:
            v = np.sort(s.to_numpy())
            roles[c] = "id" if (np.diff(v) == 1).mean() > 0.99 else "key"
        elif pd.api.types.is_numeric_dtype(s):
            roles[c] = "categorical" if (pd.api.types.is_integer_dtype(s) and nu <= 100) else "numeric"
        elif _is_str(s):
            v = s.dropna().astype(str)
            has_sep = v.str.contains(",").mean()
            toks = v.str.split(",").explode().str.strip() if has_sep > 0.2 else None
            if toks is not None and nu > 200 and toks[toks != ""].nunique() < nu / 3:
                roles[c] = "multilabel"      # 人名列表等需在配置中显式声明 person_list_cols
            elif nu > sc["max_categorical_card"]:
                roles[c] = "text"
            else:
                roles[c] = "categorical"
        else:
            roles[c] = "categorical"

    schema = Schema(columns=cols, dtypes={c: str(df[c].dtype) for c in cols}, roles=roles)
    schema.multilabel_sep = {c: (sc.get("multilabel_cols") or {}).get(c, ",") for c in schema.cols("multilabel")}
    schema.person_sep = {c: (sc.get("person_list_cols") or {}).get(c, ",") for c in schema.cols("person_list")}

    # ---------- 函数依赖与层级块 ----------
    cats = schema.cols("categorical")
    fds = []
    for a in cats:
        for b in cats:
            if a == b or df[a].nunique() < df[b].nunique():
                continue
            st = _fd_strength(df, a, b)
            if st >= sc["fd_threshold"]:
                fds.append((a, b, st))
    schema.fds = fds
    deps: Dict[str, List[str]] = {a: [] for a in cats}
    for a, b, _ in fds:
        deps[a].append(b)

    root = sc.get("block_root")
    order = sorted(cats, key=lambda a: (-len(deps[a]), -df[a].nunique()))
    if root is None and order and deps[order[0]]:
        root = order[0]
    assigned: set = set()
    blocks: List[List[str]] = []
    if root:
        blk = [root] + [b for b in cats if b in deps.get(root, [])]
        blocks.append(blk)
        assigned |= set(blk)
    for a in order:
        if a in assigned:
            continue
        blk = [a] + [b for b in deps[a] if b not in assigned]
        blocks.append(blk)
        assigned |= set(blk)
    schema.blocks = blocks
    schema.root_col = root
    schema.root_block = blocks[0] if root else []

    # ---------- 共缺失分组（联合继承组）----------
    unit_list = [b for b in blocks if b != schema.root_block]
    unit_list += [[c] for c in schema.cols("multilabel")]
    masks = [df[u].isna().all(axis=1).to_numpy() for u in unit_list]
    parent = list(range(len(unit_list)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(unit_list)):
        for j in range(i + 1, len(unit_list)):
            mi, mj = masks[i], masks[j]
            if mi.mean() < 0.02 or mj.mean() < 0.02:
                continue
            jac = (mi & mj).sum() / max((mi | mj).sum(), 1)
            if jac >= sc["comiss_jaccard"]:
                parent[find(i)] = find(j)
    groups: Dict[int, List[str]] = {}
    for i, u in enumerate(unit_list):
        groups.setdefault(find(i), []).extend(u)
    schema.donor_groups = [sorted(g, key=cols.index) for g in groups.values()]

    # ---------- 可得性规则 ----------
    cond = cfg["constraints"].get("availability_condition")
    if cfg["constraints"].get("learn_availability") and cond and cond in df.columns:
        num = [c for c in schema.cols("numeric") if c != cond]
        schema.availability = _learn_availability(df, num, cond)
        schema.availability_condition = cond
    return schema

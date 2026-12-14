"""配置管理：默认配置 + YAML 覆盖（深度合并）。"""
from __future__ import annotations

import copy
import fnmatch
from typing import Any, Dict, Iterable, List

import yaml

DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 42,
    # ---------------- 字段角色 ----------------
    # 未显式指定的列会自动推断；显式指定优先。
    "schema": {
        "id_cols": [],            # 自增主键：合成时从 max+1 续编
        "key_cols": [],           # 唯一编码：合成时生成不与真实数据冲突的新编码
        "constant_cols": [],      # 常量列：直接复制
        "text_cols": [],          # 名称类文本：模板/片段重组生成
        "multilabel_cols": {},    # {列名: 分隔符}，如 {"cur_topn_ind": ","}
        "person_list_cols": {},   # {列名: 分隔符}，人名列表（如基金经理）
        "date_cols": [],          # yyyymmdd 整数日期，当作数值插值
        "numeric_cols": [],
        "categorical_cols": [],
        "max_categorical_card": 1000,   # 字符串列唯一值 <= 该值视为类别
        "fd_threshold": 0.999,           # 函数依赖判定阈值
        "comiss_jaccard": 0.85,          # 共缺失分组阈值
        "block_root": None,              # 层级块根列（如 wd_lv3_code），None 则自动选
    },
    # ---------------- 图构建 ----------------
    "graph": {
        "embed_dim": 32,
        "numeric_weight": 1.0,
        "categorical_weight": 1.0,
        "multilabel_weight": 0.5,
        "max_degree": 30,
        "relations": [
            {"type": "knn", "k": 15, "metric": "cosine", "weight": 1.0},
        ],
        "community": {"method": "louvain", "resolution": 1.0},
    },
    # ---------------- 合成 ----------------
    "synth": {
        "seed_strategy": "community",   # uniform | degree | inverse_degree | community
        "walk_length": 3,                # 随机游走步数
        "restart_prob": 0.3,             # 重启概率
        "num_walks": 4,                  # 每个种子游走次数（构成上下文）
        "partner_same": [],              # 插值伙伴需同值的列（如层级块根列）
        "lambda_beta": [1.0, 1.0],       # 插值系数 λ~Beta(a,b)，再映射到 [0, lambda_max]
        "lambda_max": 1.0,
        "noise_scale": 0.15,             # 差分噪声强度（局部流形自适应）
        "donor_mix": 0.5,                # 类别组以该概率从邻居而非种子继承
        "multilabel_mix": 0.4,           # 多标签中替换为邻居标签的比例
        "person_mode": "pool",           # pool: 同公司经理池采样 | pseudo: 生成化名
        "name_marker": "",               # 合成名称后缀标记（如 "(S)"），默认不加
        # 隐私守卫：拒绝“到最近真实记录距离 < α × 该真实记录自身最近邻距离”的样本并重采样
        "privacy_guard": {"enabled": False, "alpha": 0.5, "max_rounds": 8},
    },
    # ---------------- 约束 ----------------
    "constraints": {
        "learn_availability": True,      # 自动学习“条件列阈值→缺失”规则
        "availability_condition": None,  # 条件列（如 dur_year）
        "clip_to_range": True,
        "date_diff": None,               # {target, date_col, ref, unit: year, round}
        "nonpositive": [],
        "nonnegative": [],
        "monotone_chains": [],           # [{cols: [...], direction: nonincreasing}]
        "upper_bound_if_negative": [],   # [[a, b]]: 若 b<0 则 a<=b
        "formulas": {},                  # {目标列: pandas 表达式}
        "conditional_formulas": [],      # [{target, when, expr, else}]
        "formula_range_fix": {},         # {派生列: 分母列}：派生值越界时截断并反解分母
        "round": {},
    },
    "evaluation": {
        "holdout": 0.2,
        "label_cols": [],                # TSTR 任务标签
        "homophily_cols": [],
        "max_eval_rows": 6000,
    },
}


def deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | None = None, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        with open(path, "r", encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def expand(patterns: Iterable[str], columns: Iterable[str]) -> List[str]:
    """支持通配符的列名展开，保持 columns 中的顺序。"""
    cols = list(columns)
    pats = list(patterns or [])
    return [c for c in cols if any(fnmatch.fnmatchcase(c, p) for p in pats)]

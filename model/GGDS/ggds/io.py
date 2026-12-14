"""读写表格：.xls / .xlsx / .csv / .pkl / .parquet"""
from __future__ import annotations

import os

import pandas as pd


def read_table(path: str, sheet=0) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xls", ".xlsx", ".xlsm"):
        return pd.read_excel(path, sheet_name=sheet)
    if ext == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    if ext in (".pkl", ".pickle"):
        return pd.read_pickle(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"不支持的文件类型: {ext}")


def write_table(df: pd.DataFrame, path: str, sheet_name: str = "synthetic"):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xlsx":
        with pd.ExcelWriter(path, engine="openpyxl") as w:
            df.to_excel(w, index=False, sheet_name=sheet_name[:31])
    elif ext == ".csv":
        df.to_csv(path, index=False, encoding="utf-8-sig")
    elif ext == ".parquet":
        df.to_parquet(path, index=False)
    elif ext in (".pkl", ".pickle"):
        df.to_pickle(path)
    elif ext == ".xls":
        raise ValueError("新版 pandas 已不支持写出 .xls，请使用 .xlsx（Excel/WPS 均可直接打开）")
    else:
        raise ValueError(f"不支持的输出类型: {ext}")

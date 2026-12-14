"""GGDS（Graph-Guided Data Synthesis）执行节点模型实例（继承 BaseSynthesisModel 统一接口）。"""
import hashlib
import os
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

_GGDS_DIR = os.path.dirname(os.path.abspath(__file__))
if _GGDS_DIR not in sys.path:
    sys.path.insert(0, _GGDS_DIR)

from ggds import GraphGuidedSynthesizer, load_config  # noqa: E402
from ggds.io import read_table  # noqa: E402
from config.config import BHExecutionNodeGlobalConfig  # noqa: E402
from logger.logger import logWriter as log  # noqa: E402
from paradigm.model import BaseSynthesisModel, ModelArgs  # noqa: E402
from utils.function.func import get_project_root  # noqa: E402

_NODE_ID_STRIDE = 100_000_000
_SUPPORTED_DATA_EXTS = (".xls", ".xlsx", ".xlsm", ".csv", ".parquet", ".pkl", ".pickle")


def _resolve_path(path_value: Optional[str], project_root: str) -> Optional[str]:
    if not path_value:
        return None
    text = str(path_value).strip()
    if not text:
        return None
    if os.path.isabs(text):
        return text
    return os.path.join(project_root, text)


def _derive_slot_seed(base_seed: int, node_id: int, slot_hash: str, seq: int) -> int:
    payload = f"{base_seed}|{node_id}|{slot_hash}|{seq}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (2**32 - 1)


def _reseed_synthesizer(model: GraphGuidedSynthesizer, seed: int) -> None:
    rng = np.random.default_rng(seed)
    model.rng = rng
    if getattr(model, "namegen", None) is not None:
        model.namegen.rng = rng
    for pgen in (getattr(model, "persongens", None) or {}).values():
        pgen.rng = rng


class GGDS_MODEL_INSTANCE(BaseSynthesisModel):
    def __init__(self, model_args: ModelArgs):
        self.project_root = get_project_root()
        self.models_dir = model_args.model_path or os.path.join(_GGDS_DIR, "models")
        self.data_dir = model_args.args_path or os.path.join(_GGDS_DIR, "data")
        self.config_dir = os.path.join(model_args.model_root or _GGDS_DIR, "configs")

        self._models: Dict[str, GraphGuidedSynthesizer] = {}
        self._model_locks: Dict[str, threading.Lock] = {}
        self._registry_lock = threading.Lock()
        self._slot_counter: Dict[str, int] = {}
        self._node_id_cursors: Dict[Tuple[str, str], int] = {}

        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)
        super().__init__(model_args)

    def load(self) -> None:
        default_dataset = self.model_args.dataset
        if not default_dataset:
            log.write_log(
                "MODEL",
                f"{self.name} initialized in lazy mode (no default dataset configured).",
            )
            return

        try:
            self._get_or_load_model(dataset=default_dataset, params={})
            log.write_log(
                "MODEL",
                f"{self.name} preloaded default dataset '{default_dataset}' successfully.",
            )
        except FileNotFoundError as exc:
            log.write_log(
                "WARNING",
                f"{self.name} ready in lazy mode: default dataset '{default_dataset}' not found yet ({exc}). "
                f"Place pre-trained .pkl in '{self.models_dir}' or raw data in '{self.data_dir}' before running tasks.",
            )
        except Exception as exc:
            log.write_log(
                "WARNING",
                f"{self.name} failed to preload default dataset '{default_dataset}': {exc}",
            )

    def _resolve_dataset_paths(
        self, dataset: str, params: Dict[str, Any]
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        ds_args = self.model_args.datasets.get(dataset)

        model_pkl = _resolve_path(
            params.get("checkpoint_path") or params.get("model_path"),
            self.project_root,
        )
        if not model_pkl and ds_args is not None:
            model_pkl = ds_args.checkpoint_path
        if not model_pkl and dataset:
            model_pkl = os.path.join(self.models_dir, f"{dataset}.pkl")

        config_yaml = _resolve_path(params.get("config_path"), self.project_root)
        if not config_yaml and ds_args is not None:
            config_yaml = ds_args.config_path
        if not config_yaml and dataset:
            candidate_cfg = os.path.join(self.config_dir, f"{dataset}.yaml")
            if os.path.isfile(candidate_cfg):
                config_yaml = candidate_cfg

        data_file = _resolve_path(params.get("data_path"), self.project_root)
        if not data_file and ds_args is not None:
            data_file = ds_args.data_path
        if data_file and not os.path.isfile(data_file):
            stem, _ = os.path.splitext(data_file)
            for ext in _SUPPORTED_DATA_EXTS:
                alt = stem + ext
                if os.path.isfile(alt):
                    data_file = alt
                    break

        if (not data_file or not os.path.isfile(data_file)) and dataset:
            for ext in _SUPPORTED_DATA_EXTS:
                candidate = os.path.join(self.data_dir, f"{dataset}{ext}")
                if os.path.isfile(candidate):
                    data_file = candidate
                    break

        return model_pkl, data_file, config_yaml

    def _get_or_load_model(
        self, dataset: str, params: Dict[str, Any]
    ) -> Tuple[str, GraphGuidedSynthesizer, threading.Lock]:
        model_pkl, data_file, config_yaml = self._resolve_dataset_paths(dataset, params)
        cache_key = model_pkl or data_file or dataset or "default"

        with self._registry_lock:
            if cache_key in self._models:
                return cache_key, self._models[cache_key], self._model_locks[cache_key]

        if model_pkl and os.path.isfile(model_pkl):
            t0 = time.time()
            model = GraphGuidedSynthesizer.load(model_pkl)
            log.write_log(
                "MODEL",
                f"{self.name} loaded pre-trained model '{model_pkl}' in {time.time() - t0:.2f}s",
            )
        elif data_file and os.path.isfile(data_file):
            t0 = time.time()
            overrides = params.get("config_overrides")
            cfg = load_config(config_yaml, overrides=overrides if isinstance(overrides, dict) else None)
            df = read_table(data_file)
            model = GraphGuidedSynthesizer(cfg, verbose=False).fit(df)
            log.write_log(
                "MODEL",
                f"{self.name} fitted dataset '{dataset}' from '{data_file}' "
                f"(rows={len(df)}, cols={df.shape[1]}, config={config_yaml or 'zero-config'}) in {time.time() - t0:.2f}s",
            )
            if model_pkl:
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(model_pkl)), exist_ok=True)
                    model.save(model_pkl)
                    log.write_log("MODEL", f"{self.name} cached fitted model to '{model_pkl}'")
                except Exception as save_exc:
                    log.write_log("WARNING", f"{self.name} failed to cache model '{model_pkl}': {save_exc}")
        else:
            raise FileNotFoundError(
                f"Neither pre-trained model ({model_pkl}) nor raw data ({data_file}) exists for dataset '{dataset}'."
            )

        with self._registry_lock:
            if cache_key not in self._models:
                self._models[cache_key] = model
                self._model_locks[cache_key] = threading.Lock()
            return cache_key, self._models[cache_key], self._model_locks[cache_key]

    def _prepare_node_id_cursor(
        self, cache_key: str, model: GraphGuidedSynthesizer, node_id: int
    ) -> None:
        id_cols = model.schema.cols("id")
        if not id_cols:
            return
        if not hasattr(model, "_id_cursor"):
            model._id_cursor = {}
        for col in id_cols:
            cursor_key = (cache_key, col)
            if cursor_key not in self._node_id_cursors:
                real_max = int(model.real[col].max()) if col in model.real.columns and len(model.real) > 0 else 0
                self._node_id_cursors[cursor_key] = real_max + 1 + max(int(node_id), 0) * _NODE_ID_STRIDE
            model._id_cursor[col] = self._node_id_cursors[cursor_key]

    def _commit_node_id_cursor(self, cache_key: str, model: GraphGuidedSynthesizer, syn_df: pd.DataFrame) -> None:
        for col in model.schema.cols("id"):
            if col in syn_df.columns and len(syn_df) > 0:
                self._node_id_cursors[(cache_key, col)] = int(syn_df[col].max()) + 1

    def _export_optional_artifacts(
        self,
        model: GraphGuidedSynthesizer,
        prov_df: Optional[pd.DataFrame],
        params: Dict[str, Any],
    ) -> Dict[str, str]:
        exported: Dict[str, str] = {}
        want_edges = bool(params.get("export_graph_edges", False))
        want_prov = bool(params.get("return_provenance", False))
        if not want_edges and not want_prov:
            return exported

        sign = str(params.get("__slot_sign") or "local").replace("/", "_")
        slot_hash = str(params.get("__slot_hash") or f"slot_{int(time.time() * 1000)}").replace("/", "_")
        storage_root = _resolve_path(BHExecutionNodeGlobalConfig.STORAGE_PATH, self.project_root) or os.path.join(
            self.project_root, "meta"
        )
        out_dir = os.path.join(storage_root, "ggds_artifacts", sign, slot_hash)
        os.makedirs(out_dir, exist_ok=True)

        if want_edges and getattr(model, "graph", None) is not None:
            id_cols = model.schema.cols("id")
            ids = model.real[id_cols[0]].to_numpy() if id_cols else np.arange(len(model.real))
            edges_df = model.graph.edge_list(ids)
            edges_path = os.path.join(out_dir, "graph_edges.csv")
            edges_df.to_csv(edges_path, index=False, encoding="utf-8-sig")
            exported["graph_edges_path"] = edges_path
            log.write_log("MODEL", f"{self.name} exported graph edges ({len(edges_df)} rows) to {edges_path}")

        if want_prov and prov_df is not None:
            prov_path = os.path.join(out_dir, "provenance.csv")
            prov_df.to_csv(prov_path, index=False, encoding="utf-8-sig")
            exported["provenance_path"] = prov_path

        return exported

    def build_input_meta(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        p = dict(params or {})
        return {
            "dataset": str(p.get("dataset") or self.model_args.dataset or "").strip(),
            "node_id": int(getattr(BHExecutionNodeGlobalConfig, "NODE_ID", 0)),
            "slot_hash": str(p.get("__slot_hash") or ""),
            "seed": p.get("seed"),
            "export_graph_edges": bool(p.get("export_graph_edges", False)),
            "return_provenance": bool(p.get("return_provenance", False)),
        }

    def synthesize(self, num_samples: int, params: Dict[str, Any]) -> pd.DataFrame:
        dataset = str(params.get("dataset") or self.model_args.dataset or "").strip()
        node_id = int(getattr(BHExecutionNodeGlobalConfig, "NODE_ID", 0))
        slot_hash = str(params.get("__slot_hash") or "")

        cache_key, model, lock = self._get_or_load_model(dataset=dataset, params=params)

        with lock:
            seq = self._slot_counter.get(cache_key, 0)
            self._slot_counter[cache_key] = seq + 1

            base_seed = int(model.cfg.get("seed", 42))
            if params.get("seed") is not None:
                slot_seed = int(params["seed"])
            else:
                slot_seed = _derive_slot_seed(base_seed, node_id, slot_hash, seq)

            _reseed_synthesizer(model, slot_seed)
            self._prepare_node_id_cursor(cache_key, model, node_id)

            need_prov = bool(params.get("return_provenance", False))
            t0 = time.time()
            if need_prov:
                syn_df, prov_df = model.sample(num_samples, return_provenance=True)
            else:
                syn_df = model.sample(num_samples, return_provenance=False)
                prov_df = None

            self._commit_node_id_cursor(cache_key, model, syn_df)
            exported = self._export_optional_artifacts(model, prov_df, params)
            if exported:
                params["__ggds_artifacts"] = exported

            elapsed = time.time() - t0
            log.write_log(
                "MODEL",
                f"{self.name} generated {len(syn_df)} records (dataset={dataset}, node={node_id}, seed={slot_seed}) in {elapsed:.2f}s",
            )

        return syn_df

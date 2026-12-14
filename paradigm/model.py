# 统一模型协议与动态配置解析（全部由 config.json 的 "MODELS" 统一 Schema 驱动，无硬编码模型枚举）
import copy
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import networkx as nx
import pandas as pd

from config.config import BHExecutionNodeGlobalConfig
from utils.function.func import get_project_root


class DatasetArgs:
    """统一的数据集路径与默认参数结构（所有模型共用同一套字段）。"""

    def __init__(
        self,
        name: str,
        data_path: Optional[str] = None,
        model_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        args_path: Optional[str] = None,
        config_path: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
    ):
        self.name = name
        self.data_path = data_path
        self.model_path = model_path
        self.checkpoint_path = checkpoint_path
        self.args_path = args_path
        self.config_path = config_path
        self.params: Dict[str, Any] = copy.deepcopy(params or {})


class ModelArgs:
    """统一的模型运行参数结构（所有模型共用同一套字段）。"""

    def __init__(
        self,
        model_root,
        dataset,
        model_path,
        args_path,
        checkpoint_path,
        is_cuda=False,
        model_name="",
        output_type="DATAFRAME",
        data_path=None,
        config_path=None,
        datasets: Optional[Dict[str, DatasetArgs]] = None,
        params: Optional[Dict[str, Any]] = None,
    ):
        self.model_name = model_name
        self.model_root = model_root
        self.dataset = dataset
        self.data_path = data_path
        self.model_path = model_path
        self.args_path = args_path
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path
        self.is_cuda = is_cuda
        self.output_type = (output_type or "DATAFRAME").upper()
        self.datasets: Dict[str, DatasetArgs] = dict(datasets or {})
        self.params: Dict[str, Any] = copy.deepcopy(params or {})

    def resolve_dataset(self, dataset_name: Optional[str] = None) -> DatasetArgs:
        """按数据集名称查找统一的 DatasetArgs；未指定时回退到 default_dataset。"""
        name = (dataset_name or self.dataset or "").strip()
        if name in self.datasets:
            return self.datasets[name]
        if self.dataset and self.dataset in self.datasets:
            return self.datasets[self.dataset]
        return DatasetArgs(
            name=name,
            data_path=self.data_path,
            model_path=self.model_path,
            checkpoint_path=self.checkpoint_path,
            args_path=self.args_path,
            config_path=self.config_path,
            params={},
        )

    def merge_params(self, runtime_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """按统一优先级合并参数：模型默认 params -> 数据集默认 params -> 任务运行时 params。"""
        rt = dict(runtime_params or {})
        dataset_name = str(rt.get("dataset") or self.dataset or "").strip()
        ds_args = self.resolve_dataset(dataset_name)

        merged: Dict[str, Any] = {}
        for k, v in self.params.items():
            if v is not None:
                merged[k] = copy.deepcopy(v)
        for k, v in ds_args.params.items():
            if v is not None:
                merged[k] = copy.deepcopy(v)
        for k, v in rt.items():
            if v is not None:
                merged[k] = v

        if dataset_name and not merged.get("dataset"):
            merged["dataset"] = dataset_name
        return merged


def get_configured_models() -> dict:
    """获取 config.json 中声明的全部模型配置字典。"""
    models = BHExecutionNodeGlobalConfig.ensure_models_loaded()
    if not isinstance(models, dict) or not models:
        raise RuntimeError(
            "No models configured in config.json ('MODELS' is missing or empty)."
        )
    return models


def get_enabled_model_names() -> list:
    """返回 config.json 中 enabled 不为 false 的全部模型名称。"""
    models = get_configured_models()
    return [
        name
        for name, cfg in models.items()
        if isinstance(cfg, dict) and cfg.get("enabled", True)
    ]


def get_model_config(model_name: str) -> dict:
    """按模型名查找配置（优先精确匹配，其次大小写不敏感匹配）。"""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(f"Invalid model name: {model_name!r}")
    models = get_configured_models()
    if model_name in models:
        return models[model_name]
    upper_target = model_name.strip().upper()
    for name, cfg in models.items():
        if name.upper() == upper_target:
            return cfg
    raise KeyError(
        f"Unsupported or unconfigured model '{model_name}'. Configured models: {list(models.keys())}"
    )


def _resolve_path_template(raw_path, project_root: str, variables: dict) -> Optional[str]:
    if raw_path is None:
        return None
    formatted = str(raw_path).format(**variables).strip()
    if not formatted:
        return None
    if os.path.isabs(formatted):
        return formatted
    return os.path.join(project_root, formatted)


def _build_dataset_args(
    ds_name: str, ds_cfg: dict, project_root: str, model_root: str, model_name: str
) -> DatasetArgs:
    ds_vars = {
        "project_root": project_root,
        "model_root": model_root or "",
        "model_name": model_name,
        "dataset": ds_name,
    }
    model_path = _resolve_path_template(ds_cfg.get("model_path"), project_root, ds_vars)
    ds_vars["model_path"] = model_path or ""

    return DatasetArgs(
        name=ds_name,
        data_path=_resolve_path_template(ds_cfg.get("data_path"), project_root, ds_vars),
        model_path=model_path,
        checkpoint_path=_resolve_path_template(ds_cfg.get("checkpoint_path"), project_root, ds_vars),
        args_path=_resolve_path_template(ds_cfg.get("args_path"), project_root, ds_vars),
        config_path=_resolve_path_template(ds_cfg.get("config_path"), project_root, ds_vars),
        params=ds_cfg.get("params") if isinstance(ds_cfg.get("params"), dict) else {},
    )


def load_model_args(model, dataset=None, checkpoint=None, is_cuda=False) -> ModelArgs:
    """完全根据 config.json 中统一的 MODELS Schema 构建 ModelArgs。"""
    model_name = model.name if hasattr(model, "name") else str(model)
    cfg = get_model_config(model_name)
    project_root = get_project_root()

    base_vars = {"project_root": project_root, "model_name": model_name}
    model_root = _resolve_path_template(cfg.get("model_root"), project_root, base_vars)

    raw_datasets = cfg.get("datasets")
    if not isinstance(raw_datasets, dict) or not raw_datasets:
        raise ValueError(
            f"Model '{model_name}' config in config.json must define a non-empty 'datasets' mapping."
        )

    parsed_datasets: Dict[str, DatasetArgs] = {}
    for ds_name, ds_cfg in raw_datasets.items():
        if isinstance(ds_cfg, dict):
            parsed_datasets[ds_name] = _build_dataset_args(
                ds_name=ds_name,
                ds_cfg=ds_cfg,
                project_root=project_root,
                model_root=model_root or "",
                model_name=model_name,
            )

    default_dataset = str(
        dataset if dataset is not None else (cfg.get("default_dataset") or next(iter(parsed_datasets.keys())))
    )
    active_ds = parsed_datasets.get(default_dataset) or next(iter(parsed_datasets.values()))
    model_params = cfg.get("params") if isinstance(cfg.get("params"), dict) else {}

    return ModelArgs(
        model_root=model_root,
        dataset=default_dataset,
        data_path=active_ds.data_path,
        model_path=active_ds.model_path,
        args_path=active_ds.args_path,
        checkpoint_path=active_ds.checkpoint_path,
        config_path=active_ds.config_path,
        is_cuda=is_cuda,
        model_name=model_name,
        output_type=cfg.get("output_type", "DATAFRAME"),
        datasets=parsed_datasets,
        params=model_params,
    )


class LoadModelParams:
    def __init__(self, model: str, checkpoint=None, dataset=None):
        self.model_path_args: ModelArgs = load_model_args(
            model=model, dataset=dataset, checkpoint=checkpoint
        )
        self.dataset = self.model_path_args.dataset
        self.checkpoint = checkpoint


class ModelFormatOutput:
    def __init__(self, model_name, _input, output, params: dict):
        self.name = model_name
        self.input = _input
        self.output = output
        self.params = params

    def format_json(self) -> dict:
        return {
            "model": self.name,
            "input": self.input,
            "output": self.output,
            "params": self.params,
        }


class BaseSynthesisModel(ABC):
    """
    RappaExecutor 所有合成模型必须继承的统一抽象基类（强约束接口）。

    子类只需实现 2 个抽象方法：
      1. load(self) -> None
         节点启动时加载模型或初始化资源（支持懒加载）。
      2. synthesize(self, num_samples: int, params: Dict[str, Any]) -> Any
         生成指定数量 num_samples 的合成数据：
         - output_type == "DATAFRAME": 必须返回 pandas.DataFrame
         - output_type == "NETWORK":   必须返回 list[networkx.Graph]

    可选覆写：
      - build_input_meta(self, params: Dict[str, Any]) -> Any: 返回本次合成的输入元信息。
    """

    def __init__(self, model_args: ModelArgs):
        if not isinstance(model_args, ModelArgs):
            raise TypeError(f"model_args must be ModelArgs, got {type(model_args).__name__}")
        self.model_args: ModelArgs = model_args
        self.name: str = model_args.model_name
        self.output_type: str = model_args.output_type
        self.device = self.get_device()
        self.load()

    def get_device(self):
        try:
            import torch
            return torch.device("cuda:0") if self.model_args.is_cuda else torch.device("cpu")
        except ImportError:
            return "cpu"

    def resolve_dataset(self, dataset_name: Optional[str] = None) -> DatasetArgs:
        return self.model_args.resolve_dataset(dataset_name)

    def merge_params(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.model_args.merge_params(params)

    @abstractmethod
    def load(self) -> None:
        """节点启动时调用，加载模型或初始化运行资源。"""

    @abstractmethod
    def synthesize(self, num_samples: int, params: Dict[str, Any]) -> Any:
        """核心合成方法：根据合并后的 params 生成 num_samples 条数据。"""

    def build_input_meta(self, params: Optional[Dict[str, Any]] = None) -> Any:
        """可选覆写：构造记录到 ModelFormatOutput.input 的输入摘要。"""
        return dict(params or {})

    # 兼容历史调用名
    def generate_input(self, params: Optional[Dict[str, Any]] = None) -> Any:
        return self.build_input_meta(self.merge_params(params))

    def _validate_output(self, raw_output: Any) -> Any:
        if self.output_type == "DATAFRAME":
            if not isinstance(raw_output, pd.DataFrame):
                raise TypeError(
                    f"Model '{self.name}' is configured with output_type='DATAFRAME', "
                    f"but synthesize() returned {type(raw_output).__name__} instead of pandas.DataFrame."
                )
            return raw_output.reset_index(drop=True)
        if self.output_type == "NETWORK":
            if not isinstance(raw_output, list):
                raise TypeError(
                    f"Model '{self.name}' is configured with output_type='NETWORK', "
                    f"but synthesize() returned {type(raw_output).__name__} instead of list[nx.Graph]."
                )
            for idx, item in enumerate(raw_output):
                if not isinstance(item, (nx.Graph, dict)):
                    raise TypeError(
                        f"Model '{self.name}' NETWORK output item[{idx}] must be nx.Graph or dict, "
                        f"got {type(item).__name__}."
                    )
            return raw_output
        return raw_output

    def generate_output(self, num_samples: int = 1, params: Optional[Dict[str, Any]] = None) -> ModelFormatOutput:
        """统一执行模板方法：参数合并 -> 输入元信息 -> 合成 -> 输出类型强校验 -> 统一封装。"""
        n = int(num_samples)
        if n <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples!r}")
        merged_params = self.merge_params(params)
        input_meta = self.build_input_meta(merged_params)
        raw_output = self.synthesize(n, merged_params)
        validated_output = self._validate_output(raw_output)
        return ModelFormatOutput(
            model_name=self.name,
            _input=input_meta,
            output=validated_output,
            params=merged_params,
        )


# 兼容旧名称导出
ModelInstance = BaseSynthesisModel


class CommitSlotModelParams:
    def __init__(self, name, condition_params: dict):
        self.name = name
        self.condition_params: dict = condition_params

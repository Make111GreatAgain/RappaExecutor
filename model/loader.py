import importlib
import os

from logger.logger import logWriter as log
from paradigm.model import (
    BaseSynthesisModel,
    get_enabled_model_names,
    load_model_args,
)
from utils.function.func import get_project_root


def _resolve_instance_module_name(model_root: str) -> str:
    """根据 model_root 目录自动推导 Python 模块名（如 model/GGDS -> model.GGDS.instance）。"""
    project_root = os.path.abspath(get_project_root())
    rel = os.path.relpath(os.path.abspath(model_root), project_root)
    parts = [p for p in rel.replace("\\", "/").split("/") if p and p != "."]
    if not parts or parts[0] == "..":
        raise ValueError(f"model_root '{model_root}' must be inside project root '{project_root}'.")
    return ".".join(parts + ["instance"])


def _discover_model_class(module, model_type: str):
    """在 <model_root>/instance.py 中自动发现继承自 BaseSynthesisModel 的具体模型类。"""
    candidates = [
        obj
        for obj in vars(module).values()
        if isinstance(obj, type)
        and issubclass(obj, BaseSynthesisModel)
        and obj is not BaseSynthesisModel
        and obj.__module__ == module.__name__
    ]
    if not candidates:
        raise TypeError(
            f"No BaseSynthesisModel subclass found in '{module.__name__}' for model '{model_type}'."
        )
    if len(candidates) > 1:
        names = [cls.__name__ for cls in candidates]
        raise TypeError(
            f"Multiple BaseSynthesisModel subclasses found in '{module.__name__}' for model '{model_type}': {names}. "
            f"Please keep exactly one entry model class in instance.py."
        )
    return candidates[0]


class ModelLoader:
    def __init__(self, path):
        """
        初始化 ModelLoader 实例（完全由 config.json 的 "MODELS" 动态驱动）。
        按 model_root 自动加载 <model_root>/instance.py 中继承 BaseSynthesisModel 的唯一入口类。
        """
        self.path = path

    def load_all_model_support(self, is_cuda: bool):
        instances = {}
        model_names = get_enabled_model_names()
        for model_name in model_names:
            log.write_log(
                "INFO",
                "Start Load Model {}, CUDA:{}...".format(
                    model_name, "true" if is_cuda else "false"
                ),
            )
            instance = self.load(model_name, is_cuda)
            instances[model_name] = instance
        log.write_log(
            "INFO",
            "Load All Supported Model Success ({})...".format(", ".join(model_names)),
        )
        return instances

    def load(self, model_type: str, is_cuda: bool) -> BaseSynthesisModel:
        """根据 config.json 的 model_root 自动发现并实例化 BaseSynthesisModel 子类。"""
        model_args = load_model_args(model=model_type, is_cuda=is_cuda)
        if not model_args.model_root:
            raise ValueError(f"Model '{model_type}' config must specify 'model_root'.")

        module_name = _resolve_instance_module_name(model_args.model_root)
        module = importlib.import_module(module_name)
        model_cls = _discover_model_class(module, model_type)
        return model_cls(model_args=model_args)

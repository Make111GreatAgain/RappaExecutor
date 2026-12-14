"""GGDS：图引导数据合成（Graph-Guided Data Synthesis）"""
from .config import load_config
from .synthesizer import GraphGuidedSynthesizer

__version__ = "1.0.0"
__all__ = ["load_config", "GraphGuidedSynthesizer"]

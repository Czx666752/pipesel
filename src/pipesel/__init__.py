# -*- coding: utf-8 -*-
"""pipesel — white-box feature-dimension selection for acoustic foreign-object
detection in pipes.

管道异物声学检测的特征定维流水线：把"候选特征池 → 逐维剔除 → 子集还原 →
学习曲线 → 维数×样本量网格"整条链路做成可复现、每步留痕的命令行工具。
"""
from .config import PROTOCOL, Protocol, version_tuple

__all__ = ["PROTOCOL", "Protocol", "version_tuple"]
__version__ = "1.0.0"

"""Load any model that follows the shared interface from a 'module:factory' string.

    predict(audio: np.ndarray) -> tuple[str, float]

Example:
    load_object("src.models.pretrained.ast_model:load_model")
    load_object("src.eval.dummy_models:RandomModel")
"""
from __future__ import annotations

import importlib


def load_object(spec: str, **kwargs):
    if ":" not in spec:
        raise ValueError(f"Expected 'package.module:factory', got {spec!r}")
    module_name, attr = spec.split(":", 1)
    factory = getattr(importlib.import_module(module_name), attr)
    obj = factory(**kwargs) if callable(factory) else factory
    if not hasattr(obj, "predict"):
        raise TypeError(f"{spec} returned {type(obj).__name__}, which has no predict(audio) method")
    return obj

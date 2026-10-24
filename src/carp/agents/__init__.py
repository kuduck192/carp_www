from __future__ import annotations

import inspect
from typing import Any

from .difftod import DiffTODAssistantAdapter


def _filter_constructor_kwargs(adapter_cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(adapter_cls).parameters
    return {param_name: kwargs[param_name] for param_name in parameters if param_name in kwargs}


def build_assistant_adapter(name: str, **kwargs):
    normalized = name.strip().lower()
    if normalized == "difftod":
        if kwargs.get("difftod_generation_path") is None:
            raise ValueError("`difftod_generation_path` is required for assistant_adapter=difftod.")
        adapter_kwargs = dict(kwargs)
        adapter_kwargs.setdefault("temperature", 0.0)
        adapter_kwargs.setdefault("request_timeout_seconds", 60.0)
        adapter_kwargs.setdefault("difftod_semantic_guidance_number", 5)
        return DiffTODAssistantAdapter(
            **_filter_constructor_kwargs(DiffTODAssistantAdapter, adapter_kwargs)
        )
    raise ValueError(f"Unsupported assistant adapter: {name}")


__all__ = ["DiffTODAssistantAdapter", "build_assistant_adapter"]

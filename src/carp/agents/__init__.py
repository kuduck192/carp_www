from __future__ import annotations

import inspect
from typing import Any

from ..llm.vllm_client import DEFAULT_EMBEDDING_MODEL
from .carp_full import CarpFullAssistant
from .carp_r import CarpRAssistant
from .difftod import DiffTODAssistantAdapter
from .dpdp import DPDPAssistant
from .enpl import EnPLAssistant
from .llm import DirectLLMAssistant
from .procot import ProCoTAssistant
from .scope import ScopeAssistant
from .tepl import TEPLAssistant

# Required asset paths of the ported baselines (pass them with --assistant-kwarg KEY=PATH).
BASELINE_REQUIRED_KWARGS = {
    "enpl": ("enpl_bank_path", "enpl_bank_manifest_path"),
    "dpdp": ("dpdp_checkpoint_path", "dpdp_encoder_path"),
    "scope": (
        "scope_llama_guard_path",
        "scope_llama_guard_manifest_path",
        "scope_transition_path",
        "scope_reward_path",
    ),
    "tepl": ("tepl_checkpoint_path", "tepl_memory_dir", "tepl_encoder_path", "tepl_retrieval_path"),
}
BASELINE_ADAPTERS = {
    "procot": ProCoTAssistant,
    "enpl": EnPLAssistant,
    "scope": ScopeAssistant,
    "dpdp": DPDPAssistant,
    "tepl": TEPLAssistant,
}


def _filter_constructor_kwargs(adapter_cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(adapter_cls).parameters
    return {param_name: kwargs[param_name] for param_name in parameters if param_name in kwargs}


def _build_carp_adapter(adapter_cls: type, adapter_name: str, kwargs: dict[str, Any]):
    if kwargs.get("carp_head_path") is None:
        raise ValueError(f"`carp_head_path` is required for assistant_adapter={adapter_name}.")
    if kwargs.get("carp_graph_path") is None:
        raise ValueError(f"`carp_graph_path` is required for assistant_adapter={adapter_name}.")
    adapter_kwargs = dict(kwargs)
    adapter_kwargs.setdefault("temperature", 0.0)
    adapter_kwargs.setdefault("request_timeout_seconds", 60.0)
    if adapter_cls is CarpFullAssistant:
        adapter_kwargs.setdefault("carp_ood_top_k", 5)
        adapter_kwargs.setdefault("carp_ood_num_candidates", 10)
    if adapter_kwargs.get("carp_embedding_model") is None:
        adapter_kwargs["carp_embedding_model"] = DEFAULT_EMBEDDING_MODEL
    return adapter_cls(**_filter_constructor_kwargs(adapter_cls, adapter_kwargs))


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
    if normalized == "llm":
        adapter_kwargs = dict(kwargs)
        adapter_kwargs.setdefault("temperature", 0.0)
        adapter_kwargs.setdefault("request_timeout_seconds", 60.0)
        return DirectLLMAssistant(**_filter_constructor_kwargs(DirectLLMAssistant, adapter_kwargs))
    if normalized in BASELINE_ADAPTERS:
        missing = [key for key in BASELINE_REQUIRED_KWARGS.get(normalized, ()) if kwargs.get(key) is None]
        if missing:
            raise ValueError(f"assistant_adapter={normalized} requires --assistant-kwarg for: {', '.join(missing)}.")
        adapter_kwargs = dict(kwargs)
        adapter_kwargs.setdefault("temperature", 0.0)
        adapter_kwargs.setdefault("request_timeout_seconds", 60.0)
        adapter_cls = BASELINE_ADAPTERS[normalized]
        return adapter_cls(**_filter_constructor_kwargs(adapter_cls, adapter_kwargs))
    if normalized == "carp_r":
        return _build_carp_adapter(CarpRAssistant, normalized, kwargs)
    if normalized == "carp_full":
        return _build_carp_adapter(CarpFullAssistant, normalized, kwargs)
    raise ValueError(f"Unsupported assistant adapter: {name}")


__all__ = [
    "CarpFullAssistant",
    "CarpRAssistant",
    "DPDPAssistant",
    "DiffTODAssistantAdapter",
    "DirectLLMAssistant",
    "EnPLAssistant",
    "ProCoTAssistant",
    "ScopeAssistant",
    "TEPLAssistant",
    "build_assistant_adapter",
]

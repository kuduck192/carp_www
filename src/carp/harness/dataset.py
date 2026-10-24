from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent.parent.parent

DEFAULT_DATASET_CANDIDATES = (
    PROJECT_ROOT / "data" / "eval" / "topdial_test200_seed2911.jsonl",
)

DOMAIN_LABELS = {
    "movie": "movie",
    "music": "music",
    "food": "food",
    "poi": "poi",
}

DATASET_KINDS = {"auto", "topdial", "durecdial"}

DEMOGRAPHIC_PROFILE_KEYS = {
    "Age Range",
    "Name",
    "Gender",
    "Residence",
    "Occupation",
}


@dataclass(frozen=True)
class Message:
    role: str
    text: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "text": self.text}


@dataclass(frozen=True)
class Scenario:
    id: str
    domain: str
    target_action: str
    target_item: str
    user_profile: dict[str, str]
    user_personality: dict[str, str]
    knowledge: list[tuple[str, str, str]]
    source_path: str | None = None
    dataset_name: str = "topdial"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "domain": self.domain,
            "target_action": self.target_action,
            "target_item": self.target_item,
            "dataset_name": self.dataset_name,
            "user_profile": dict(self.user_profile),
            "user_personality": dict(self.user_personality),
            "knowledge": [list(item) for item in self.knowledge],
            "source_path": self.source_path,
        }


def resolve_dataset_path(dataset_path: str | Path | None = None) -> Path:
    if dataset_path is not None:
        resolved = Path(dataset_path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {resolved}")
        return resolved

    for candidate in DEFAULT_DATASET_CANDIDATES:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not find TopDial unseen split. Tried: "
        + ", ".join(str(path) for path in DEFAULT_DATASET_CANDIDATES)
    )


def infer_domain(target_action: str) -> str:
    action = target_action.strip().lower()
    if "movie" in action:
        return DOMAIN_LABELS["movie"]
    if "music" in action:
        return DOMAIN_LABELS["music"]
    if "food" in action:
        return DOMAIN_LABELS["food"]
    if "poi" in action:
        return DOMAIN_LABELS["poi"]
    raise ValueError(f"Unsupported target action: {target_action!r}")


def normalize_dataset_kind(dataset_kind: str | None = "auto") -> str:
    normalized = str(dataset_kind or "auto").strip().lower()
    if normalized not in DATASET_KINDS:
        raise ValueError(
            f"Unsupported dataset kind: {dataset_kind!r}. "
            f"Expected one of {sorted(DATASET_KINDS)}."
        )
    return normalized


def infer_dataset_name(row: dict[str, Any], source_path: str | None = None) -> str:
    explicit = str(row.get("dataset_name") or row.get("dataset") or "").strip().lower()
    if "durecdial" in explicit:
        return "durecdial"
    if "topdial" in explicit:
        return "topdial"

    row_id = str(row.get("id", "")).strip().lower()
    if row_id.startswith("durecdial"):
        return "durecdial"

    if row.get("target_domain") is not None or row.get("source_split") is not None:
        return "durecdial"

    if source_path and "durecdial" in str(source_path).lower():
        return "durecdial"

    return "topdial"


def resolve_dataset_name(
    row: dict[str, Any],
    *,
    source_path: str | None = None,
    dataset_kind: str | None = "auto",
) -> str:
    normalized_kind = normalize_dataset_kind(dataset_kind)
    if normalized_kind != "auto":
        return normalized_kind
    return infer_dataset_name(row, source_path=source_path)


def parse_target(raw_target: Any, *, allow_missing_item: bool = False) -> tuple[str, str]:
    if raw_target is None and allow_missing_item:
        return "", ""

    if isinstance(raw_target, list) and len(raw_target) >= 2:
        return str(raw_target[0]).strip(), str(raw_target[1]).strip()

    if isinstance(raw_target, list) and allow_missing_item and len(raw_target) == 1:
        return str(raw_target[0]).strip(), ""

    if isinstance(raw_target, list) and allow_missing_item and len(raw_target) == 0:
        return "", ""

    if isinstance(raw_target, tuple) and len(raw_target) >= 2:
        return str(raw_target[0]).strip(), str(raw_target[1]).strip()

    if isinstance(raw_target, tuple) and allow_missing_item and len(raw_target) == 1:
        return str(raw_target[0]).strip(), ""

    if isinstance(raw_target, tuple) and allow_missing_item and len(raw_target) == 0:
        return "", ""

    if isinstance(raw_target, str):
        text = raw_target.strip()
        if text.lower().startswith("target:"):
            text = text.split(":", 1)[1].strip()
        parts = text.split(",", 1)
        if len(parts) != 2:
            if allow_missing_item:
                return text.strip(), ""
            raise ValueError(f"Could not parse target field: {raw_target!r}")
        return parts[0].strip(), parts[1].strip()

    raise TypeError(f"Unsupported target type: {type(raw_target).__name__}")


def infer_domain_from_row(target_action: str, row: dict[str, Any]) -> str:
    try:
        return infer_domain(target_action)
    except ValueError:
        target_domain = str(row.get("target_domain", "")).strip().lower()
        if target_domain in DOMAIN_LABELS:
            return DOMAIN_LABELS[target_domain]
        raise


def parse_profile(raw_profile: Any) -> dict[str, str]:
    if raw_profile is None:
        return {}

    if isinstance(raw_profile, dict):
        return {
            str(key).strip(): str(value).strip()
            for key, value in raw_profile.items()
            if value is not None and str(value).strip() != ""
        }

    if isinstance(raw_profile, str):
        text = raw_profile.strip()
        if text.lower().startswith("user profile:"):
            text = text.split(":", 1)[1].strip()
        profile: dict[str, str] = {}
        for field in text.split("\t"):
            field = field.strip()
            if not field or ":" not in field:
                continue
            key, value = field.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key and value:
                profile[key] = value
        return profile

    raise TypeError(f"Unsupported user profile type: {type(raw_profile).__name__}")


def normalize_profile_item_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").replace("\u00a0", " ")).strip()


def profile_item_key(value: Any) -> str:
    return normalize_profile_item_text(value).casefold()


def split_profile_items(value: Any) -> list[str]:
    text = normalize_profile_item_text(value)
    if not text:
        return []
    return [
        normalize_profile_item_text(part)
        for part in re.split(r"\s*;\s*", text)
        if normalize_profile_item_text(part)
    ]


def join_profile_items(values: list[str]) -> str:
    seen: set[str] = set()
    joined: list[str] = []
    for value in values:
        normalized = normalize_profile_item_text(value)
        if not normalized:
            continue
        key = profile_item_key(normalized)
        if key in seen:
            continue
        seen.add(key)
        joined.append(normalized)
    return "; ".join(joined)


def remove_target_from_profile_value(value: Any, target_item: str) -> str:
    target_key = profile_item_key(target_item)
    if not target_key:
        return normalize_profile_item_text(value)
    return join_profile_items(
        [item for item in split_profile_items(value) if profile_item_key(item) != target_key]
    )


def remove_target_item_from_profile(
    profile: dict[str, str],
    target_item: str,
) -> dict[str, str]:
    target_key = profile_item_key(target_item)
    if not target_key:
        return dict(profile)

    sanitized: dict[str, str] = {}
    for key, value in profile.items():
        if key in DEMOGRAPHIC_PROFILE_KEYS:
            sanitized[key] = value
            continue
        cleaned_value = remove_target_from_profile_value(value, target_item)
        if cleaned_value:
            sanitized[key] = cleaned_value
    return sanitized


def parse_personality(raw_personality: Any) -> dict[str, str]:
    if raw_personality is None:
        return {}

    if isinstance(raw_personality, dict):
        return {
            str(key).strip(): str(value).strip()
            for key, value in raw_personality.items()
            if value is not None and str(value).strip() != ""
        }

    if isinstance(raw_personality, str):
        personality: dict[str, str] = {}
        for field in raw_personality.split("\t"):
            field = field.strip()
            if not field or ":" not in field:
                continue
            key, value = field.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key and value:
                personality[key] = value
        return personality

    raise TypeError(f"Unsupported user personality type: {type(raw_personality).__name__}")


def parse_knowledge(raw_knowledge: Any) -> list[tuple[str, str, str]]:
    if raw_knowledge is None:
        return []

    knowledge: list[tuple[str, str, str]] = []
    if not isinstance(raw_knowledge, list):
        raise TypeError(f"Unsupported knowledge type: {type(raw_knowledge).__name__}")

    for item in raw_knowledge:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            knowledge.append((str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip()))
            continue

        if isinstance(item, dict):
            subject = item.get("subject") or item.get("s")
            relation = item.get("relation") or item.get("r")
            obj = item.get("object") or item.get("o")
            if subject is not None and relation is not None and obj is not None:
                knowledge.append((str(subject).strip(), str(relation).strip(), str(obj).strip()))
                continue

        raise ValueError(f"Could not normalize knowledge entry: {item!r}")

    return knowledge


def normalize_topdial_row(
    row: dict[str, Any],
    source_path: str | None = None,
    *,
    dataset_kind: str | None = "auto",
) -> Scenario:
    dataset_name = resolve_dataset_name(
        row,
        source_path=source_path,
        dataset_kind=dataset_kind,
    )
    target_action, target_item = parse_target(
        row.get("target"),
        allow_missing_item=(dataset_name == "durecdial"),
    )
    domain = infer_domain_from_row(target_action, row)
    user_profile = parse_profile(row.get("user_profile"))
    if dataset_name == "durecdial":
        user_profile = remove_target_item_from_profile(user_profile, target_item)
    user_personality = parse_personality(row.get("user_personality"))
    knowledge = parse_knowledge(row.get("knowledge"))

    return Scenario(
        id=str(row["id"]),
        domain=domain,
        target_action=target_action,
        target_item=target_item,
        user_profile=user_profile,
        user_personality=user_personality,
        knowledge=knowledge,
        source_path=source_path,
        dataset_name=dataset_name,
    )


def load_scenarios(
    dataset_path: str | Path | None = None,
    *,
    dataset_kind: str | None = "auto",
) -> list[Scenario]:
    resolved_path = resolve_dataset_path(dataset_path)
    scenarios: list[Scenario] = []
    with resolved_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {resolved_path}: {exc}"
                ) from exc
            scenarios.append(
                normalize_topdial_row(
                    row,
                    source_path=str(resolved_path),
                    dataset_kind=dataset_kind,
                )
            )

    if not scenarios:
        raise ValueError(f"No scenarios found in dataset: {resolved_path}")

    return scenarios

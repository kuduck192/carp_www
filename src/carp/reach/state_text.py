from __future__ import annotations

from dataclasses import dataclass

from ..harness.dataset import (
    Message,
    Scenario,
    remove_target_from_profile_value,
    split_profile_items,
)
from ..harness.prompts import build_demographic_description, build_environment_description


MOVIE_OR_MUSIC_PROFILE_KEYS = (
    "Accepted movies",
    "Accepted music",
    "Accepted celebrities",
    "Rejected movies",
    "Rejected music",
)

FOOD_OR_POI_PROFILE_KEYS = (
    "Accepted food",
    "Accepted POI",
)


@dataclass(frozen=True)
class StateStreamItem:
    kind: str
    text: str


def build_compact_profile_description(scenario: Scenario) -> str:
    profile_desc = build_demographic_description(scenario.user_profile)
    gender = scenario.user_profile.get("Gender", "").strip()
    pronoun = "his" if gender == "Male" else "her"
    key_names = (
        MOVIE_OR_MUSIC_PROFILE_KEYS
        if scenario.domain in {"movie", "music"}
        else FOOD_OR_POI_PROFILE_KEYS
    )

    suffixes: list[str] = []
    for key in key_names:
        value = scenario.user_profile.get(key, "").strip()
        if not value:
            continue
        if scenario.dataset_name == "durecdial" and scenario.target_item.strip():
            value = remove_target_from_profile_value(value, scenario.target_item)
        values = split_profile_items(value)
        if not values:
            continue
        label = key.replace("Accepted", "preferred").replace("Rejected", "disliked")
        suffixes.append(f"{pronoun} {label}: {'; '.join(values)}")

    if suffixes:
        return profile_desc + "; " + "; ".join(suffixes) + "."
    return profile_desc + "."


def remap_history_role(role: str) -> str:
    normalized = role.strip().lower()
    if normalized == "assistant":
        return "system"
    if normalized == "user":
        return "user"
    if normalized == "system":
        return "system"
    return normalized


def format_state_dialogue(history: list[Message]) -> str:
    lines: list[str] = []
    for message in history:
        text = message.text.strip()
        if not text:
            continue
        lines.append(f"{remap_history_role(message.role)}: {text}")
    if not lines:
        return "[Empty Conversation]"
    return "\n".join(lines)


def build_state_embed_text(scenario: Scenario, history: list[Message]) -> str:
    return (
        f"[Environment]\n{build_environment_description(scenario.domain)}\n\n"
        f"[Domain]\n{scenario.domain}\n\n"
        f'[Target Item]\n"{scenario.target_item}"\n\n'
        f"[User Profile]\n{build_compact_profile_description(scenario)}\n\n"
        f"[Current Dialogue State]\n{format_state_dialogue(history)}\n"
    )


def build_action_embed_text(
    scenario: Scenario,
    history_before_action: list[Message],
    assistant_utterance: str,
) -> str:
    return (
        f"[Environment]\n{build_environment_description(scenario.domain)}\n\n"
        f"[Domain]\n{scenario.domain}\n\n"
        f'[Target Item]\n"{scenario.target_item}"\n\n'
        f"[User Profile]\n{build_compact_profile_description(scenario)}\n\n"
        f"[Dialogue Before Assistant Utterance]\n{format_state_dialogue(history_before_action)}\n\n"
        f"[Assistant Utterance]\n{assistant_utterance.strip()}\n"
    )


def build_stream_items(scenario: Scenario, history: list[Message]) -> list[StateStreamItem]:
    items = [StateStreamItem(kind="state", text=build_state_embed_text(scenario, []))]
    prefix: list[Message] = []

    for message in history:
        normalized_role = remap_history_role(message.role)
        normalized_message = Message(role=normalized_role, text=message.text)
        if normalized_role == "system":
            items.append(
                StateStreamItem(
                    kind="action",
                    text=build_action_embed_text(scenario, prefix, normalized_message.text),
                )
            )
        prefix.append(normalized_message)
        if normalized_role == "user":
            items.append(
                StateStreamItem(
                    kind="state",
                    text=build_state_embed_text(scenario, prefix),
                )
            )

    return items

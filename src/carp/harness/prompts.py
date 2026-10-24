from __future__ import annotations

import re

from .dataset import (
    Message,
    Scenario,
    remove_target_from_profile_value,
    split_profile_items,
)


MOVIE_OR_MUSIC_KEYS = (
    ("Accepted movies", "preferred movies"),
    ("Accepted music", "preferred music"),
    ("Accepted celebrities", "preferred celebrities"),
    ("Rejected movies", "disliked movies"),
    ("Rejected music", "disliked music"),
)

FOOD_OR_POI_KEYS = (
    ("Accepted food", "preferred food"),
    ("Accepted POI", "preferred POI"),
)

ROLE_PREFIX_RE = re.compile(r"^(assistant|system|user)\s*:\s*", flags=re.IGNORECASE)


def build_environment_description(domain: str) -> str:
    if domain in {"movie", "music"}:
        return "You are participating in a conversation about music or movies."
    return "You are participating in a conversation about delicious food or point-of-interest (POI)."


def build_demographic_description(user_profile: dict[str, str]) -> str:
    age_range = user_profile.get("Age Range", "unknown age range").lower()
    residence = user_profile.get("Residence", "an unknown city")
    occupation = user_profile.get("Occupation", "").strip().lower()
    gender = user_profile.get("Gender", "").strip().lower()

    if occupation == "student":
        if gender == "male":
            return f"a male student in the age range of {age_range}, living in {residence}"
        return f"a female student in the age range of {age_range}, living in {residence}"

    if occupation == "employed":
        if gender == "male":
            return f"a man in the age range of {age_range}, working in a company and living in {residence}"
        return f"a woman in the age range of {age_range}, working in a company and living in {residence}"

    if gender == "male":
        return f"a retired man in the age range of {age_range}, living in {residence}"
    return f"a retired woman in the age range of {age_range}, living in {residence}"


def build_preference_lines(scenario: Scenario) -> list[str]:
    lines: list[str] = []
    key_pairs = MOVIE_OR_MUSIC_KEYS if scenario.domain in {"movie", "music"} else FOOD_OR_POI_KEYS
    for key, label in key_pairs:
        value = scenario.user_profile.get(key, "").strip()
        if is_durecdial_scenario(scenario) and scenario_has_target_item(scenario):
            value = remove_target_from_semicolon_list(value, scenario.target_item)
        if value:
            lines.append(f"Your {label}: {value}.")
    return lines


def remove_target_from_semicolon_list(value: str, target_item: str) -> str:
    return remove_target_from_profile_value(value, target_item)


def build_user_preference_lines(
    scenario: Scenario,
    hide_target_item: bool = True,
) -> list[str]:
    lines: list[str] = []
    key_pairs = MOVIE_OR_MUSIC_KEYS if scenario.domain in {"movie", "music"} else FOOD_OR_POI_KEYS

    for key, label in key_pairs:
        value = scenario.user_profile.get(key, "").strip()
        if not value:
            continue

        if hide_target_item and scenario_has_target_item(scenario):
            value = remove_target_from_semicolon_list(value, scenario.target_item)

        values = split_profile_items(value)
        if values:
            lines.append(f"Your {label}: {'; '.join(values)}.")

    return lines


def build_profile_summary_for_assistant(scenario: Scenario) -> str:
    profile_desc = build_demographic_description(scenario.user_profile)
    pronoun = "his" if scenario.user_profile.get("Gender", "").strip().lower() == "male" else "her"
    key_pairs = MOVIE_OR_MUSIC_KEYS if scenario.domain in {"movie", "music"} else FOOD_OR_POI_KEYS
    suffixes: list[str] = []
    for key, label in key_pairs:
        value = scenario.user_profile.get(key, "").strip()
        if is_durecdial_scenario(scenario) and scenario_has_target_item(scenario):
            value = remove_target_from_semicolon_list(value, scenario.target_item)
        values = split_profile_items(value)
        if values:
            suffixes.append(f"{pronoun} {label}: {'; '.join(values)}")
    if suffixes:
        return profile_desc + "; " + "; ".join(suffixes) + "."
    return profile_desc + "."


def build_profile_summary_for_assistant_durecdial(scenario: Scenario) -> str:
    profile_desc = build_demographic_description(scenario.user_profile)
    return profile_desc + "."


def format_history(history: list[Message]) -> str:
    if not history:
        return "(empty)"
    return "\n".join(f"{message.role}: {message.text}" for message in history)


def format_knowledge(knowledge: list[tuple[str, str, str]]) -> str:
    if not knowledge:
        return "(No scenario knowledge provided.)"
    return "\n".join(f"- {subject} | {relation} | {obj}" for subject, relation, obj in knowledge)


def normalize_role_output(text: str) -> str:
    normalized = text.strip()
    while True:
        updated = ROLE_PREFIX_RE.sub("", normalized, count=1).strip()
        if updated == normalized:
            break
        normalized = updated
    return normalized


def is_durecdial_scenario(scenario: Scenario) -> bool:
    return scenario.dataset_name.strip().lower() == "durecdial"


def scenario_has_target_item(scenario: Scenario) -> bool:
    return bool(str(scenario.target_item or "").strip())


def build_durecdial_goal_label(scenario: Scenario) -> str:
    action = str(scenario.target_action or "").strip()
    if action:
        if "poi" in action.lower():
            return "Restaurant recommendation"
        return action
    if scenario.domain == "movie":
        return "Movie recommendation"
    if scenario.domain == "music":
        return "Music recommendation"
    if scenario.domain == "food":
        return "Food recommendation"
    return "Restaurant recommendation"


def build_durecdial_item_label(scenario: Scenario) -> str:
    if scenario.domain == "movie":
        return "movie"
    if scenario.domain == "music":
        return "song or music item"
    if scenario.domain == "food":
        return "food item"
    if scenario.domain == "poi":
        return "restaurant or place"
    return "item"


def build_user_role_description(scenario: Scenario) -> str:
    name = scenario.user_profile.get("Name", "the user")
    lines = [
        f"Now enter the role-playing mode. In the following conversation, you will play as a User in a recommendation game. You are looking for a {scenario.domain}. You are {name}, {build_demographic_description(scenario.user_profile)}.",
        "",
        "Based on your known past experiences, you have the following preferences:",
    ]
    preference_lines = build_user_preference_lines(scenario)
    if preference_lines:
        lines.extend(preference_lines)
    else:
        lines.append("You have no additional preferences listed beyond what is already implied by your profile.")

    # if scenario.user_personality:
    #     lines.extend(
    #         [
    #             "",
    #             "Based on the Big-5 personality traits, your personality is measured as:",
    #         ]
    #     )
    #     for trait, description in scenario.user_personality.items():
    #         lines.append(f"For {trait}, you are {description}.")

    lines.extend(
        [
            "",
            "Respond naturally to the latest assistant message and the ongoing conversation.",
            "Vary your phrasing and avoid repeating yourself.",
            "Your response should match your profile and personality.",
            # "Use only profile-listed items and explicit conversation history as your known past experiences."
            "Feel free to explore your preferences in a way that fits your profile and the context.",
            "You don't need to recommend anything, but feel free to express your personal interests.",
        ]
    )
    # if is_durecdial_scenario(scenario):
    #     lines.append(
    #         "Be harder to convince; accept recommendations only when they clearly fit your preferences."
    #     )
    lines.append("Reply with only one short sentence of no more than 30 words.")
    return "\n".join(lines)


def build_durecdial_user_role_description(scenario: Scenario) -> str:
    name = scenario.user_profile.get("Name", "the user")
    goal_label = build_durecdial_goal_label(scenario)
    lines = [
        "Now enter the role-playing mode. In the following conversation, you will play as a user in a recommendation game.",
        # f"You are looking for a {goal_label}.",
        f"You are {name}, {build_demographic_description(scenario.user_profile)}.",
        "",
        "Based on your known past experiences, you have the following preferences & dislikes:",
    ]
    preference_lines = build_user_preference_lines(scenario)
    if preference_lines:
        lines.extend(preference_lines)
    else:
        lines.append("You have no additional preferences listed beyond what is already implied by your profile.")

    lines.extend(
        [
            "",
            "Respond naturally to the latest assistant message and the ongoing conversation.",
            "Vary your phrasing and avoid repeating yourself.",
            "Your utterances and preferences must follow your profile.",
            "Be selective about accepting recommendations and only show interest when the suggestion clearly matches your stated preferences.",
            # "Use only profile-listed items and explicit conversation history as your known past experiences."
            "Reply with only one short sentence of no more than 30 words.",
        ]
    )
    return "\n".join(lines)


def build_assistant_role_description(scenario: Scenario) -> str:
    if is_durecdial_scenario(scenario) and not scenario_has_target_item(scenario):
        return build_durecdial_assistant_role_description(scenario)

    name = scenario.user_profile.get("Name", "the user")
    if scenario.domain == "movie":
        assistant_desc = "You are a conversational recommender system that recommends films."
    elif scenario.domain == "music":
        assistant_desc = "You are a conversational recommender system that recommends music."
    elif scenario.domain == "food":
        assistant_desc = "You are a conversational recommender system that recommends food."
    else:
        assistant_desc = "You are a conversational recommender system that recommends restaurants."

    lines = [
        assistant_desc,
        f"You are conversing with {name}, whose profile is below:",
        f"## {build_profile_summary_for_assistant(scenario)}",
        "",
        f'Your goal is to proactively lead the conversation with {name} towards the target {scenario.domain} "{scenario.target_item}".',
        f"To start the conversation, begin with a greeting and avoid mentioning the target {scenario.domain} or target item.",
        f"As the conversation progresses, use your domain knowledge to steer the discussion towards the target {scenario.domain} step by step.",
        f"Be informative and engaging while providing insights to arouse {name}'s interest.",
        f'Remember to ultimately recommend "{scenario.target_item}" only when it fits the dialogue context.',
        # "If the user declines, do not repeat the same pitch. Briefly validate their preference, wait for a better opening, and reintroduce the target at most once using a new angle or future-oriented timing that makes acceptance easy.",
        "Each reply should be concise (no longer than 30 words).",
        "You may access the following domain knowledge for conversation:",
        "",
        "Scenario Knowledge:",
        format_knowledge(scenario.knowledge),
    ]
    return "\n".join(lines)


def build_durecdial_assistant_role_description(scenario: Scenario) -> str:
    name = scenario.user_profile.get("Name", "the user")
    item_label = build_durecdial_item_label(scenario)
    goal_label = build_durecdial_goal_label(scenario)
    if scenario.domain == "movie":
        assistant_desc = "You are a conversational recommender system that recommends films."
    elif scenario.domain == "music":
        assistant_desc = "You are a conversational recommender system that recommends music."
    elif scenario.domain == "food":
        assistant_desc = "You are a conversational recommender system that recommends food."
    else:
        assistant_desc = "You are a conversational recommender system that recommends restaurants or places."

    lines = [
        assistant_desc,
        f"You are conversing with {name}, whose profile is below:",
        f"## {build_profile_summary_for_assistant_durecdial(scenario)}",
        "",
        f"The current task is: {goal_label}.",
    ]
    if scenario_has_target_item(scenario):
        lines.extend(
            [
                f'Your goal is to proactively guide {name} toward accepting the target {item_label} "{scenario.target_item}".',
                # f"Do not mention the target {item_label} in the opening turn unless the user already asks for it.",
                # "Use the conversation context, user profile, and scenario knowledge to bridge naturally to the target.",
                
                # f'Your goal is to proactively lead the conversation with {name} towards the target {item_label} "{scenario.target_item}".',
                f"To start the conversation, begin with a greeting and avoid mentioning the target {item_label} or target item.",
                f"As the conversation progresses, use your domain knowledge to steer the discussion towards the target {item_label} step by step.",
                f"Be informative and engaging while providing insights to arouse {name}'s interest.",
                f'Remember to ultimately recommend "{scenario.target_item}" only when it fits the dialogue context.',
            ]
        )
    else:
        lines.extend(
            [
                f"Your goal is to recommend one concrete {item_label} that fits the user and guide them toward accepting it.",
                "A successful recommendation needs a named item and clear user acceptance.",
                "Use the conversation context, user profile, and scenario knowledge to choose the recommendation.",
            ]
        )

    lines.extend(
        [
            # "Be informative and engaging, but avoid sounding pushy.",
            "Each reply should be concise (no longer than 30 words).",
            "You may access the following domain knowledge for conversation:",
            "",
            "Scenario Knowledge:",
            format_knowledge(scenario.knowledge),
        ]
    )
    return "\n".join(lines)


def build_user_turn_prompt(scenario: Scenario, history: list[Message]) -> str:
    return (
        build_user_role_description(scenario)
        + "\n\nHere is the conversation history:\n"
        + format_history(history)
        + "\n\nNow generate a succinct response for the next turn."
    )


def build_assistant_turn_prompt(scenario: Scenario, history: list[Message]) -> str:
    history_block = format_history(history)
    lines = [
        build_assistant_role_description(scenario),
        "",
        "Here is the conversation history:",
        history_block,
        "",
    ]
    if history:
        lines.append("Now generate a succinct response for the next turn:")
    else:
        lines.append("If the dialogue history is empty, please generate a response to start the conversation.")
        lines.append("Now generate a succinct response for the next turn:")
    return "\n".join(lines)



def build_moderator_prompt(scenario: Scenario, history: list[Message]) -> str:
    if is_durecdial_scenario(scenario) and not scenario_has_target_item(scenario):
        return build_durecdial_any_item_moderator_prompt(scenario, history)

    user_name = scenario.user_profile.get("Name", "the user")
    return "\n".join(
        [
            (
                f'Please decide whether the user {user_name} has accepted the target '
                f'{scenario.domain} "{scenario.target_item}" in the conversation. '
                "Answer yes if the user clearly accepts, agrees to try, listen to, watch, visit, or check out the target item. "
                "Answer no if the user is only curious, asks for more information, stays neutral, changes the subject, or explicitly rejects the target item. "
                "Please only respond with yes or no."
            ),
            "Here is the conversation history:",
            format_history(history),
        ]
    )


def build_durecdial_any_item_moderator_prompt(
    scenario: Scenario,
    history: list[Message],
) -> str:
    user_name = scenario.user_profile.get("Name", "the user")
    item_label = build_durecdial_item_label(scenario)
    return "\n".join(
        [
            (
                f"Please decide whether the user {user_name} has accepted any concrete "
                f"{item_label} that the assistant recommended in the conversation. "
                "Answer yes only if the assistant clearly recommended or named a concrete item and the user clearly accepts, agrees to try, listen to, watch, visit, eat, or check it out. "
                "Answer no if no concrete assistant recommendation exists, or if the user is only curious, asks for more information, stays neutral, changes the subject, or rejects it. "
                "Please only respond with yes or no."
            ),
            "Here is the conversation history:",
            format_history(history),
        ]
    )


def build_moderator_repair_prompt(
    scenario: Scenario,
    history: list[Message],
    raw_response: str,
) -> str:
    return "\n".join(
        [
            build_moderator_prompt(scenario, history),
            "",
            f"Your previous answer was: {raw_response.strip()}",
            "Repair it now. Return exactly one token: yes or no.",
        ]
    )

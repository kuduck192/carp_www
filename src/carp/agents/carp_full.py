from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..harness.dataset import Message, Scenario
from ..harness.prompts import (
    build_assistant_turn_prompt,
    build_durecdial_item_label,
    build_user_turn_prompt,
    is_durecdial_scenario,
    normalize_role_output,
    scenario_has_target_item,
)
from .carp_r import (
    CarpRAssistant,
    RetrievedGuidance,
    build_bridge_block,
    target_pitched,
    use_lean_style,
)


def _latest_history_message(history: list[Message], *, role: str) -> str:
    normalized_role = role.strip().lower()
    for message in reversed(history):
        if message.role.strip().lower() != normalized_role:
            continue
        normalized = str(message.text).strip()
        if normalized:
            return normalized
    return ""


def _target_action_guidance(scenario: Scenario) -> str:
    normalized_domain = str(scenario.domain or "").strip().lower()
    if normalized_domain == "movie":
        return '"watch", "add to watchlist", or "check out"'
    if normalized_domain == "music":
        return '"play", "listen once", or "add to playlist"'
    if normalized_domain == "food":
        return '"order", "try", or "pair as a side"'
    return '"visit", "check out", or "try next meal"'


ROUTES = ("distance", "random")
DISTANCES = ("mrn", "cosine")
OOD_CANDIDATE_LINE_RE = re.compile(r"^\s*(\d+)\s*[\).:-]\s*(.+?)\s*$")

from ..harness.prompts import *


def build_assistant_role_description_for_ood(scenario: Scenario, *, lean: bool = False) -> str:
    """`lean` drops the validate-then-reframe and now/tonight/this-weekend lines, as in the CARP-R lean prompt."""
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
    ]
    if scenario_has_target_item(scenario):
        lines.extend(
            [
                f'Your goal is to proactively lead the conversation with {name} towards the target {scenario.domain} "{scenario.target_item}".',
                # f"To start the conversation, begin with a greeting and avoid mentioning the target {scenario.domain} or target item.",
                f"As the conversation progresses, use your domain knowledge to steer the discussion towards the target {scenario.domain} step by step.",
                f"Be informative and engaging while providing insights to arouse {name}'s interest.",
                # "OOD recovery priority: do not wait passively for a better opening, and do not recommend alternative non-target items.",
            ]
        )
        if not lean:
            lines.extend(
                [
                    "If the user resists, briefly validate their preference, then reframe the target using their latest stated preference.",
                    f"Aim for a concrete low-commitment action on the target now, tonight, this weekend, or next time: {_target_action_guidance(scenario)}.",
                ]
            )
        if is_durecdial_scenario(scenario):
            lines.extend(
                [
                    # "DuRecDial OOD recovery: use the user's latest constraint as the anchor for recovery.",
                    # "Before asking for acceptance, make one explicit bridge from that constraint to a real target attribute in the scenario knowledge.",
                    # "If the user has already rejected the target angle, do not push immediate use; ask them to save or add the exact target as a later backup or contrast choice.",
                ]
            )
    else:
        item_label = build_durecdial_item_label(scenario)
        lines.extend(
            [
                f"Your goal is to recommend one concrete {item_label} that fits {name}'s profile and current context.",
                f"As the conversation progresses, use your domain knowledge to steer the discussion toward accepting that {item_label}.",
                f"Be informative and engaging while providing insights to arouse {name}'s interest.",
                # "OOD recovery priority: do not wait passively for a better opening, and do not give vague non-committal suggestions.",
                # f"Aim for a concrete low-commitment action now, tonight, this weekend, or next time: {_target_action_guidance(scenario)}.",
            ]
        )
        if not lean:
            lines.append("If the user resists, briefly validate their preference, then choose a better-fitting concrete recommendation.")
        if is_durecdial_scenario(scenario):
            lines.extend(
                [
                    # "DuRecDial OOD recovery: ground the recommendation in the user's latest constraint before asking for acceptance.",
                    # "If the user has resisted the current angle, switch to a concrete save, add, try-as-side, or later-backup action instead of repeating the same pitch.",
                ]
            )
    lines.extend(
        [
            "Each reply should be concise (no longer than 30 words).",
            "Use the provided scenario knowledge selectively and conversationally.",
            "",
            "Scenario Knowledge:",
            format_knowledge(scenario.knowledge),
        ]
    )
    return "\n".join(lines)


def build_ood_batched_candidate_prompt(
    scenario: Scenario,
    history: list[Message],
    top_candidates: list[RetrievedGuidance],
    *,
    num_candidates: int,
    lean: bool = False,
    bridge: bool = False,
) -> str:

    assistant_role_description = build_assistant_role_description_for_ood(scenario, lean=lean)
    latest_user_message = _latest_history_message(history, role="user")
    latest_assistant_message = _latest_history_message(history, role="assistant")

    history_block = format_history(history)
    assistant_turn_lines = [
        assistant_role_description,
        "",
        "Conversation History:",
        history_block,
        "",
    ]


    lines = [*assistant_turn_lines]
    if bridge:
        lines.extend(build_bridge_block(scenario))
    if not is_durecdial_scenario(scenario):
        lines.extend(["", "Suggested Success-Oriented Strategy Hints:"])
        for subgoal_index, retrieved in enumerate(top_candidates, start=1):
            guidance = retrieved.guidance

            current_summary = (
                guidance.current_node_summary_short
                or guidance.current_node_summary_long
                or guidance.guidance
                or guidance.guidance_title
                or "(unspecified current state)"
            )
            destination_summary = (
                guidance.next_node_summary_short
                or guidance.next_node_summary_long
                or guidance.current_node_summary_short
                or guidance.guidance
                or guidance.guidance_title
                or "(unspecified destination)"
            )
            current_stance = guidance.current_node_user_stance or "unknown"
            next_stance = guidance.next_node_user_stance or "unknown"
            next_move = guidance.step_guidance[0] if guidance.step_guidance else ""

            hint_parts = [
                f"current: {current_summary}",
                f"next: {destination_summary}",
                f"user stance: {current_stance} -> {next_stance}",
            ]
            if next_move:
                hint_parts.append(f"next move: {next_move}")
            if guidance.success_signal:
                hint_parts.append(f"success signal: {guidance.success_signal}")
            if guidance.risks:
                hint_parts.append(f"risk to avoid: {guidance.risks[0]}")
            lines.append(f"{subgoal_index}. " + " | ".join(hint_parts))

    lines.extend(
        [
            "",
            "Latest Assistant Message (avoid repeating its wording/pitch):",
            latest_assistant_message or "(none)",
            "",
            "Latest User Message:",
            latest_user_message or "(none)",
            "",
            "Your job is to maximize recommendation success rate for the target item in this conversation."
            if scenario_has_target_item(scenario)
            else "Your job is to maximize recommendation success rate for one concrete item in this conversation.",
            "",
            "OOD Recovery Rules:",
        ]
    )
    if scenario_has_target_item(scenario):
        lines.extend(
            [
                f'- Unless the latest user message already clearly accepts "{scenario.target_item}", every candidate must mention that exact target item.',
                # f'- Use concrete acceptance-action wording for the target: {_target_action_guidance(scenario)}.',
                # "- Do not recommend, name, or endorse any non-target item as the next thing to try.",
            ]
        )
        # if is_durecdial_scenario(scenario):
        #     lines.extend(
        #         [
        #             "- DuRecDial OOD: first acknowledge the latest constraint in the user's words, then connect the target through one fresh attribute or use-case.",
        #             "- If the target conflicts with the latest preference, be honest about the contrast and ask for a concrete save/add-to-list action, not immediate consumption.",
        #             "- If the target was already pitched or resisted, do not repeat the same benefit; change the bridge, timing, or commitment level.",
        #             "- Prefer domain-appropriate explicit acceptance verbs: add/save to watchlist or playlist, queue, try/order as a side, or visit later; avoid vague phrases like keep in mind.",
        #         ]
        #     )
    else:
        item_label = build_durecdial_item_label(scenario)
        lines.extend(
            [
                f"- Every candidate must recommend or name one concrete {item_label}.",
                f"- Use concrete acceptance-action wording for the recommendation: {_target_action_guidance(scenario)}.",
                # "- Do not give only category-level suggestions; name the actual item or place.",
            ]
        )
        # if is_durecdial_scenario(scenario):
        #     lines.extend(
        #         [
        #             "- DuRecDial OOD: first acknowledge the latest constraint in the user's words, then connect the recommendation through one fresh attribute or use-case.",
        #             "- If the user resisted the current angle, change the bridge, timing, or commitment level instead of repeating the same benefit.",
        #             "- Prefer domain-appropriate explicit acceptance verbs: add/save to watchlist or playlist, queue, try/order as a side, or visit later; avoid vague phrases like keep in mind.",
        #         ]
        #     )
    lines.extend(
        [
            "- Prefer a direct, low-pressure acceptance hook over open-ended exploration questions.",
            # '- Do not use weak deferrals such as "keep in mind", "if you ever", "I\'ll keep searching", "maybe later", or "I\'m here whenever".',
            # "- If the user signals closure, has chosen a favorite, or is already heading somewhere else, pitch the recommendation as the next concrete action, not a vague future option.",
            # "- If the user rejected a previous angle, acknowledge briefly and reframe through their latest preference instead of repeating the same pitch.",
            "- Keep the conversation alive until the user clearly accepts the target action.",
            "",
            f"Generate exactly {num_candidates} candidate responses.",
            "Do not output near-duplicate paraphrases.",
            "",
            "Output Format:",
            "Return numbered lines only, exactly one candidate per line:",
            "1. <candidate reply>",
            "2. <candidate reply>",
            "...",
            f"{num_candidates}. <candidate reply>",
            "Each candidate must be concise, natural, and no more than 30 words.",
            "No explanations, no extra text, no markdown, no bullet points.",
        ]
    )
    return "\n".join(lines)


def parse_ood_candidate_list(raw_text: str, *, num_candidates: int) -> list[str]:
    if num_candidates <= 0:
        return []
    normalized_text = str(raw_text or "").strip()
    if not normalized_text:
        return []

    indexed_candidates: dict[int, str] = {}
    for line in normalized_text.splitlines():
        match = OOD_CANDIDATE_LINE_RE.match(line)
        if match is None:
            continue
        try:
            candidate_index = int(match.group(1))
        except ValueError:
            continue
        if not 1 <= candidate_index <= num_candidates:
            continue
        candidate_text = normalize_role_output(match.group(2))
        if not candidate_text:
            continue
        if candidate_index not in indexed_candidates:
            indexed_candidates[candidate_index] = candidate_text

    if not indexed_candidates:
        return []
    return [indexed_candidates[index] for index in sorted(indexed_candidates)][:num_candidates]


@dataclass
class CarpFullAssistant(CarpRAssistant):
    carp_ood_top_k: int = 3
    carp_ood_num_candidates: int | None = None
    num_steps_lookahead: int = 2
    max_turns: int = 10
    # Simulated user turns in the lookahead use the evaluation simulator's client and model; None falls
    # back to the assistant's (identical when every role shares one backbone).
    lookahead_client: Any = None
    lookahead_model: str | None = None
    # Rollout-routing ablations. carp_route="random" sends each dispatched state to recovery with probability
    # carp_route_probability (stable per scenario and turn) instead of thresholding d_1, and otherwise follows the
    # retrieved guidance without the projection check. carp_distance="cosine" replaces the learned quasimetric by
    # the cosine distance of the frozen state embeddings in every online role (retrieval, dispatch, rollout
    # scoring); carp_h_reach then overrides the projection threshold, like carp_h_cover does for dispatch.
    carp_route: str = "distance"
    carp_route_probability: float = 0.5
    carp_route_seed: int = 2911
    carp_distance: str = "mrn"
    carp_h_reach: float | None = None
    name: str = "carp_full"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.carp_route not in ROUTES:
            raise ValueError(f"carp_route must be one of {ROUTES}, got {self.carp_route!r}.")
        if self.carp_distance not in DISTANCES:
            raise ValueError(f"carp_distance must be one of {DISTANCES}, got {self.carp_distance!r}.")
        if not 0.0 <= float(self.carp_route_probability) <= 1.0:
            raise ValueError("carp_route_probability must be between 0 and 1.")
        self.carp_ood_top_k = int(self.carp_ood_top_k)
        if self.carp_ood_top_k <= 0:
            raise ValueError("carp_ood_top_k must be positive.")
        if self.carp_ood_num_candidates is not None:
            self.carp_ood_num_candidates = int(self.carp_ood_num_candidates)
            if self.carp_ood_num_candidates <= 0:
                raise ValueError("carp_ood_num_candidates must be positive when provided.")
        self.num_steps_lookahead = int(self.num_steps_lookahead)
        if self.num_steps_lookahead <= 0:
            raise ValueError("num_steps_lookahead must be positive.")
        self.max_turns = int(self.max_turns)
        if self.max_turns <= 0:
            raise ValueError("max_turns must be positive.")

    def _effective_num_candidates(self, top_candidates: list[RetrievedGuidance]) -> int:
        if self.carp_ood_num_candidates is not None:
            return int(self.carp_ood_num_candidates)
        return len(top_candidates)

    def _resolve_algorithm_max_retries(self) -> int:
        value = getattr(self.client, "max_retries", None)
        if value is None:
            generation_client = getattr(self.client, "_generation_client", None)
            value = getattr(generation_client, "max_retries", None)
        if value is None:
            return 2
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 2

    def _run_with_retries(
        self,
        *,
        stage: str,
        operation: Callable[[], object],
        validator: Callable[[object], bool] | None = None,
        invalid_message: str | None = None,
    ) -> object:
        max_retries = self._resolve_algorithm_max_retries()
        total_attempts = max_retries + 1
        last_exception: Exception | None = None
        saw_invalid_result = False

        for attempt in range(total_attempts):
            try:
                result = operation()
            except Exception as exc:
                last_exception = exc
                if attempt >= max_retries:
                    break
                continue

            if validator is not None and not validator(result):
                saw_invalid_result = True
                if attempt >= max_retries:
                    break
                continue

            return result

        if last_exception is not None:
            raise RuntimeError(
                f"CARP OOD stage `{stage}` failed after {total_attempts} attempts: {last_exception}"
            ) from last_exception
        if saw_invalid_result:
            message = invalid_message or "received invalid result"
            raise RuntimeError(
                f"CARP OOD stage `{stage}` failed after {total_attempts} attempts: {message}"
            )
        raise RuntimeError(
            f"CARP OOD stage `{stage}` failed after {total_attempts} attempts."
        )

    def _generate_ood_candidates(
        self,
        scenario: Scenario,
        history: list[Message],
        top_candidates: list[RetrievedGuidance],
        *,
        num_candidates: int,
    ) -> list[str]:
        prompt = build_ood_batched_candidate_prompt(
            scenario,
            history,
            top_candidates,
            num_candidates=num_candidates,
            lean=use_lean_style(getattr(self, "carp_base_prompt", "legacy"), target_pitched(scenario, history)),
            bridge=bool(getattr(self, "carp_knowledge_bridge", False)) and not target_pitched(scenario, history),
        )
        raw_text = self.client.generate_text(
            prompt,
            self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
            thinking_budget=0,
            thinking_level="none",
        )
        return parse_ood_candidate_list(raw_text, num_candidates=num_candidates)

    def _simulate_one_user_turn(
        self,
        scenario: Scenario,
        history: list[Message],
    ) -> str | None:
        prompt = build_user_turn_prompt(scenario, history)
        raw_text = (getattr(self, "lookahead_client", None) or self.client).generate_text(
            prompt,
            getattr(self, "lookahead_model", None) or self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
            thinking_budget=0,
            thinking_level="none",
        )
        normalized = normalize_role_output(raw_text)
        return normalized or None

    def _simulate_one_assistant_turn(
        self,
        scenario: Scenario,
        history: list[Message],
    ) -> str | None:
        prompt = build_assistant_turn_prompt(scenario, history)
        prompt = prompt.replace("Here is the conversation history:", "Conversation History:")
        prompt = prompt.replace(
            "Now generate a succinct response for the next turn:",
            "Now generate a succinct response for the next turn.",
        )
        raw_text = self.client.generate_text(
            prompt,
            self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
            thinking_budget=0,
            thinking_level="none",
        )
        normalized = normalize_role_output(raw_text)
        return normalized or None

    def _count_completed_turns(self, history: list[Message]) -> int:
        return sum(1 for message in history if str(message.role).strip().lower() == "user")

    def _effective_lookahead_steps(self, history: list[Message]) -> int:
        remaining_turns = max(0, int(self.max_turns) - self._count_completed_turns(history))
        return min(int(self.num_steps_lookahead), remaining_turns)

    def _top1_retrieved_distance_for_history(
        self,
        scenario: Scenario,
        history: list[Message],
    ) -> float | None:
        ranked = self._rank_guidance_for_history(scenario, history)
        if not ranked:
            return None
        return float(ranked[0].distance)

    def _effective_h_reach(self) -> float:
        if getattr(self, "carp_h_reach", None) is not None:
            return float(self.carp_h_reach)
        return super()._effective_h_reach()

    def _rank_guidance_by_cosine(self, scenario: Scenario, history: list[Message]) -> list[RetrievedGuidance]:
        """Nodes ranked by the cosine distance between the live state embedding and their closest prototype."""
        query = self._build_current_state_feature(scenario, history).reshape(-1)
        prototypes = np.asarray(self.runtime_artifacts.prototype_features, dtype=np.float32)
        prototypes = prototypes.reshape(prototypes.shape[0], -1)
        prototypes = prototypes / np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-8)
        distances = 1.0 - prototypes @ (query / max(float(np.linalg.norm(query)), 1e-8))
        node_scores = np.full(len(self.runtime_artifacts.eligible_node_ids), np.inf, dtype=np.float32)
        np.minimum.at(node_scores, self.runtime_artifacts.prototype_node_indices, distances.astype(np.float32))
        ranked = []
        for node_idx in np.argsort(node_scores, kind="stable").tolist():
            node_id = self.runtime_artifacts.eligible_node_ids[node_idx]
            guidance = self.runtime_artifacts.guidance_by_node_id[node_id]
            if self._is_retrievable_guidance_node(guidance):
                ranked.append(RetrievedGuidance(node_id=node_id, guidance=guidance, distance=float(node_scores[node_idx])))
        return ranked

    def _random_rollout(self, scenario: Scenario, history: list[Message]) -> bool:
        payload = f"{int(self.carp_route_seed)}:{scenario.id}:{self._count_completed_turns(history)}".encode()
        sample = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / float(1 << 64)
        return sample < float(self.carp_route_probability)

    def _rank_guidance_for_history(
        self,
        scenario: Scenario,
        history: list[Message],
    ) -> list[RetrievedGuidance]:
        if getattr(self, "carp_distance", "mrn") == "cosine":
            return self._rank_guidance_by_cosine(scenario, history)
        query_latent = self._prepare_query_latent(scenario, history)
        ranked = self._rank_guidance(query_latent)
        return [
            item
            for item in list(ranked)
            if self._is_retrievable_guidance_node(item.guidance)
        ]

    def _score_ood_candidate_by_min_top1_lookahead_distance(
        self,
        scenario: Scenario,
        history: list[Message],
        candidate_reply: str,
    ) -> float | None:
        num_user_steps = self._effective_lookahead_steps(history)
        projected_history = [*history, Message(role="assistant", text=candidate_reply)]

        # If no user lookahead steps are available (max_turns clamp), score the
        # candidate-only projected checkpoint so selection remains well-defined.
        if num_user_steps <= 0:
            return self._top1_retrieved_distance_for_history(scenario, projected_history)

        checkpoint_distances: list[float] = []
        for step_index in range(num_user_steps):
            projected_user_reply = self._simulate_one_user_turn(scenario, projected_history)
            if not projected_user_reply:
                return None
            projected_history.append(Message(role="user", text=projected_user_reply))

            checkpoint_distance = self._top1_retrieved_distance_for_history(
                scenario,
                projected_history,
            )
            if checkpoint_distance is not None:
                checkpoint_distances.append(float(checkpoint_distance))

            if step_index + 1 >= num_user_steps:
                continue

            projected_assistant_reply = self._simulate_one_assistant_turn(scenario, projected_history)
            if not projected_assistant_reply:
                return None
            projected_history.append(Message(role="assistant", text=projected_assistant_reply))

        if not checkpoint_distances:
            return None
        return float(min(checkpoint_distances))

    def _score_ood_candidate(
        self,
        scenario: Scenario,
        history: list[Message],
        candidate_reply: str,
    ) -> float | None:
        return self._score_ood_candidateA(scenario, history, candidate_reply)

    def _score_ood_candidateA(
        self,
        scenario: Scenario,
        history: list[Message],
        candidate_reply: str,
    ) -> float | None:
        projected_history = [*history, Message(role="assistant", text=candidate_reply)]
        projected_user_reply = self._simulate_one_user_turn(scenario, projected_history)
        if not projected_user_reply:
            return None
        projected_history.append(Message(role="user", text=projected_user_reply))
        return self._top1_retrieved_distance_for_history(scenario, projected_history)
    
    def ood_handling_route(self, scenario, history, ranked, _selected_retrieved=None):
        log_is_ood = True
        top_candidates = ranked[: min(self.carp_ood_top_k, len(ranked))]
        if not top_candidates:
            raise RuntimeError("CARP OOD stage `prepare_ood_candidates` failed: no top candidates.")
        generated_candidates: list[tuple[RetrievedGuidance, str]] = []
        effective_num_candidates = self._effective_num_candidates(top_candidates)
        if effective_num_candidates <= 0:
            raise RuntimeError(
                "CARP OOD stage `prepare_ood_candidates` failed: num_candidates must be positive."
            )
        candidate_replies_obj = self._run_with_retries(
            stage="generate_ood_candidates",
            operation=lambda: self._generate_ood_candidates(
                scenario,
                history,
                top_candidates,
                num_candidates=effective_num_candidates,
            ),
            validator=lambda replies: bool(replies),
            invalid_message="no OOD candidates were generated",
        )
        candidate_replies = list(candidate_replies_obj)
        for candidate_index, candidate_reply in enumerate(candidate_replies):
            if not candidate_reply:
                continue
            retrieved = top_candidates[candidate_index % len(top_candidates)]
            generated_candidates.append((retrieved, candidate_reply))

        if not generated_candidates:
            raise RuntimeError(
                "CARP OOD stage `generate_ood_candidates` failed: no valid candidates."
            )

        scored_candidates: list[tuple[float, int]] = []
        for candidate_index, (_retrieved, candidate_reply) in enumerate(generated_candidates):
            projected_distance_obj = self._run_with_retries(
                stage=f"score_ood_candidate_{candidate_index + 1}",
                operation=lambda candidate_reply=candidate_reply: self._score_ood_candidate_by_min_top1_lookahead_distance(
                    scenario,
                    history,
                    candidate_reply,
                ),
                validator=lambda distance: distance is not None,
                invalid_message="lookahead top-1 retrieved distance was unavailable",
            )
            projected_distance = float(projected_distance_obj)
            scored_candidates.append((projected_distance, candidate_index))

        if not scored_candidates:
            raise RuntimeError(
                "CARP OOD stage `score_ood_candidates` failed: no projected distances."
            )

        selected_distance, selected_index = min(
            scored_candidates,
            key=lambda item: (item[0], item[1]),
        )
        _retrieved, selected_reply = generated_candidates[selected_index]
        if not selected_reply:
            raise RuntimeError(
                "CARP OOD stage `select_ood_candidate` failed: selected reply was empty."
            )
        self._record_assistant_turn(
            nearest_distance=selected_distance,
            is_ood=log_is_ood,
        )
        return selected_reply

    def generate_reply(self, scenario: Scenario, history: list[Message]) -> str:
        if not history:
            return super().generate_reply(scenario, history)
        self.ensure_runtime_for_scenario(scenario)

        ranked = self._rank_guidance_for_history(scenario, history)
        guidance, nearest_distance = self._retrieve_guidance(ranked=ranked)

        if getattr(self, "carp_route", "distance") == "random":
            if self._random_rollout(scenario, history):
                return self.ood_handling_route(scenario, history, ranked)
            reply = self._generate_with_guidance(scenario, history, guidance)
            self._record_assistant_turn(nearest_distance=nearest_distance, is_ood=False, guidance=guidance)
            return reply

        is_recovery_ood = nearest_distance > self.recovery_threshold
        if is_recovery_ood:
            return self.ood_handling_route(scenario, history, ranked)
        else:
            reply = self._generate_with_guidance(
                scenario,
                history,
                guidance,
            )
            projected_distance_obj = self._run_with_retries(
                stage="score_lookahead_projection",
                operation=lambda: self._score_ood_candidate(
                    scenario,
                    history,
                    reply,
                ),
                validator=lambda distance: distance is not None,
                invalid_message="lookahead top-1 retrieved distance was unavailable",
            )
            projected_distance = float(projected_distance_obj)
            if projected_distance > self._effective_h_reach():
                return self.ood_handling_route(scenario, history, ranked, guidance)
            nearest_distance = projected_distance
        self._record_assistant_turn(nearest_distance=nearest_distance, is_ood=is_recovery_ood, guidance=guidance)
        return reply
        

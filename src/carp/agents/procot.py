"""ProCoT baseline (Deng et al., Findings of EMNLP 2023): one-shot proactive chain-of-thought.

The authors' fs-pcot prompt (dengyang17/LLM-Proactive @77ff4ed, topkg/prompt.txt and the prompt assembly of
topkg/self_play.py), verbatim: the instruction, the one-shot "chicken" demonstration, the target line, and the history
as `The conversation history is ["system": ..., "user": ...] Please reply: `, the recommender being "system". One
call per turn names the current topics, the next topics that bridge them to the target, and the response, which is
read as upstream does: the text after "the response is" (or "could be"), before any echoed history or "</s>".

Changes for this harness:
- the visible target, profile and knowledge (the colleague's adaptation, tdrl/baselines/procot) follow the target
  line, so ProCoT sees what every other method sees. The colleague's own prompt (`adapted-target-goal-one-shot-v3`)
  states the target only inside that JSON, and the model then pursues the demonstration's target "chicken"
  (37% of turns in their run, two thirds of turns greedy);
- greedy decoding (as upstream) with the harness's token budget (upstream: 128 tokens);
- the opening turn is the harness assistant prompt's (byte-identical to the direct-LLM baseline's): ProCoT always
  continues a conversation, and with an empty history it answers the demonstration instead of opening.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..harness.dataset import Message, Scenario
from ..harness.parsing import TextGenerationClient
from ..harness.prompts import build_assistant_turn_prompt, normalize_role_output
from .baseline_context import turn_index, visible_context

PROCOT_POLICY_VERSION = "upstream-fs-pcot-visible-context-v1"

# topkg/prompt.txt lines 3 and 6 (fs-pcot instruction and demonstration), verbatim with their "</s>" separators.
PCOT_INSTRUCTION = (
    "Given the conversation history and the target topics, consider the relationship between the current "
    "conversation topics and the target topics, and then predict the appropriate next topics that can bridge the "
    "current conversation topics to approach the target topics smoothly. Then based on the predicted next topics, "
    'generate an appropriate response. Please reply by completing the output template "The current topics are []. '
    "To bridge the current topics with the target topics, the next topics are []. Based on the predicted next "
    'topics, the response is".</s>'
)
PCOT_DEMONSTRATION = (
    'The target topics is "chicken". The conversation history is ["user": "i also remodel homes when i am not out '
    'bow hunting .", "system": "that\'s neat . when i was in high school i placed 6th in 100m dash !", "user": '
    '"that\'s awesome . do you have a favorite season or time of year ?"] Please reply: The current topics are '
    '["season", "time", "year"]. To bridge the current topics with the target topics, the next topics are ["eat", '
    '"meat"]. Based on the predicted next topics, the response is "i do not . but i do have a favorite meat since '
    'that is all i eat exclusively". </s>'
)
RESPONSE_MARKERS = ("he response is", "he response could be")

CURRENT_RE = re.compile(r"the current topics are\s*(\[[^\n]*?\])", re.IGNORECASE)
NEXT_RE = re.compile(r"the next topics are\s*(\[[^\n]*?\])", re.IGNORECASE)


def build_procot_prompt(scenario: Scenario, history: list[Message]) -> str:
    instruction = PCOT_INSTRUCTION + " " + PCOT_DEMONSTRATION + ' The target topic is "%s". </s>' % scenario.target_item
    turns = ['"%s": %s' % ("system" if message.role == "assistant" else "user", message.text) for message in history]
    return (
        instruction
        + " Visible scenario context: "
        + visible_context(scenario)
        + " The conversation history is ["
        + ", ".join(turns)
        + "] Please reply: "
    )


@dataclass(frozen=True)
class ParsedProCoT:
    response: str
    current_topics: str | None
    next_topics: str | None
    format_valid: bool


def _trim_response(value: str) -> str:
    text = value.strip().lstrip(":").strip()
    if len(text) >= 2 and text[0] in {'"', "'"}:
        quote = text[0]
        if text.endswith(quote):
            text = text[1:-1].strip()
        elif text.endswith(quote + "."):
            text = text[1:-2].strip()
    return text


def parse_procot(text: str) -> ParsedProCoT:
    """Upstream extraction; without a response marker the whole output is the response (recorded as invalid)."""
    raw = (text or "").strip()
    current = CURRENT_RE.search(raw)
    next_topics = NEXT_RE.search(raw)
    output, found = raw, False
    for marker in RESPONSE_MARKERS:
        if marker in output:
            output, found = output.split(marker)[1], True
            break
    response = _trim_response(output.split("The conversation history")[0].split("</s>")[0])
    return ParsedProCoT(
        response=response or raw,
        current_topics=current.group(1) if current else None,
        next_topics=next_topics.group(1) if next_topics else None,
        format_valid=bool(found and response),
    )


@dataclass
class ProCoTAssistant:
    client: TextGenerationClient
    model: str
    temperature: float = 0.0
    max_output_tokens: int | None = None
    request_timeout_seconds: float = 60.0
    name: str = "procot"
    _turns: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    def _generate(self, prompt: str) -> str:
        return self.client.generate_text(
            prompt,
            self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
            thinking_budget=0,
            thinking_level="none",
        )

    def generate_reply(self, scenario: Scenario, history: list[Message]) -> str:
        if not history:
            raw_text = self._generate(build_assistant_turn_prompt(scenario, history))
            self._turns = [{"turn": 0, "opening": "harness", "raw_output": raw_text}]
            return normalize_role_output(raw_text)
        raw_text = self._generate(build_procot_prompt(scenario, history))
        parsed = parse_procot(raw_text)
        self._turns.append(
            {
                "turn": turn_index(history),
                "format_valid": parsed.format_valid,
                "current_topics": parsed.current_topics,
                "next_topics": parsed.next_topics,
                "raw_output": raw_text,
            }
        )
        return normalize_role_output(parsed.response)

    def get_assistant_meta(self) -> dict[str, Any]:
        return {"method": "ProCoT", "policy_version": PROCOT_POLICY_VERSION, "turns": list(self._turns)}

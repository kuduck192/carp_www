# Planning baselines (ProCoT, EnPL, SCOPE, DPDP) on the batch-invariant test-200 runs

The four baselines added to paper Table 1 (`results/test200_bic_tables.md`). Table 1's SCOPE row is SCOPE-V2, SCOPE
with its candidates sampled from CARP's prompt (section "SCOPE-V2" below); SCOPE as published is reported here. Each
is a native assistant adapter of this harness (`src/carp/agents/{procot,enpl,scope,dpdp}.py`). Each ports a colleague's frozen implementation (project `tdrl`,
snapshot of 2026-10-20 at /mnt/data/u26anhvl/crs/crs_code/crs_www/tdrl) and reuses its pre-built assets, with no
retraining.

## Protocol

- **Same as the other Table 1 rows:**
  - the same 200 scenarios per dataset;
  - the harness user simulator and moderator;
  - every role on the batch-invariant Qwen3.5-9B server (:8002), thinking off, 3072 output tokens.
- **Run command:** `bash scripts/h100/run_baseline.sh <procot|enpl|scope|dpdp> <topdial|durecdial>`. It uses 24 workers and
  writes to `artifacts/runs/bic/table1/<dataset>/<method>`. Asset paths come from `scripts/h100/env.sh`.
- **GPU:** SCOPE and DPDP load their models on `CARP_TORCH_GPU=0`: about 23 GB per process for SCOPE, under 5 GB
  for DPDP.
- **Requests:** each LLM call is one user message, because Qwen3.5's chat template rejects a system-only request. The
  frozen system prompt comes first, then the dialogue history.
- **Decoding:**
  - ProCoT and EnPL are greedy.
  - SCOPE samples its 5 candidates at T=0.7, top_p 0.8, top_k 20, one seed per (scenario, turn, candidate):
    `derived_seed(17, …)`, as in tdrl. The vLLM client now takes optional `top_p` / `top_k`.
  - DPDP is greedy except for its critic's 10 votes per edge, which are seeded the same way and constrained to four
    labels (vLLM structured outputs).
- **Reproducibility:** every run is deterministic. For each method, 2 scenarios run with 2 workers and again with 1
  worker gave identical transcripts and per-turn metadata.
- **Errors and wall time:** no run had an error. Wall times, all running at once on the one BIC server:
  - ProCoT: 26–27 min per dataset;
  - EnPL: 69–74 min;
  - SCOPE: 88 min (DuRecDial) and 107 min (TopDial);
  - DPDP: 93 min (DuRecDial) and 140 min (TopDial), run later with the two datasets in parallel.

## ProCoT (Deng et al., Findings of EMNLP 2023)

**Prompt:** the authors' fs-pcot prompt verbatim.
- Source: dengyang17/LLM-Proactive @77ff4ed, `topkg/prompt.txt` lines 3 and 6, assembled as in `topkg/self_play.py`.
- Contents: the instruction, the one-shot "chicken" demonstration, `The target topic is "<item>". </s>`, and the
  history as `The conversation history is ["system": …, "user": …] Please reply: `.
- Added after the target line: `Visible scenario context: <json of target, profile, knowledge>`, so ProCoT sees what
  every other method sees.

**One call per turn.** The response is read as upstream does: the text after "the response is", cut before any echoed
history or `</s>`.

**Changes from the colleague's adaptation, both decided after measuring:**
- **Prompt.** The colleague's prompt (`adapted-target-goal-one-shot-v3`) states the target only inside the JSON
  context. The model then pursues the demonstration's target "chicken":
  - 37% of turns in the colleague's own run (T=0.7);
  - 48 of 74 and 50 of 63 turns on 12+12 dev dialogues with greedy decoding.

  With the upstream target line plus the context, 0 and 1 of those dev turns did this.
- **Opening.** With an empty history, ProCoT answers the demonstration instead of opening: it copied it in 9–20 of 24
  openings. So turn 1 is the harness assistant prompt's opening, which is the direct-LLM row's turn 1. Turn 1 (both
  messages) is identical to Qwen3.5 direct in 200/200 scenarios per dataset.

**Diagnostics:**
- The response marker was found in every ProCoT turn (1292 and 1136).
- "chicken / meat" appears in 3.6% (TopDial) and 3.8% (DuRecDial) of assistant turns after the opening, against 4.2% and
  1.3% for the direct LLM. In 37 of the 43 DuRecDial cases, the word also appears in that scenario's knowledge or target.

## EnPL ("Thoughts to Target", EMNLP 2024)

**Method:** the colleague's reconstruction `independent-enpl-domain3-history-conditioned-v4`; the paper released no
code. Every turn:
- retrieve k=3 plans from distinct source conversations of the training-only ConvPlan bank (DuRecDial train,
  11,076 plans);
  - candidates must share the target's coarse domain;
  - they are ranked by exact overlap with the profile's same-domain entities plus the target item;
- one planning call;
- one response call;
- templates `src/carp/agents/enpl_templates/`, copied verbatim.

**Context cap:** prompt plus history is capped at 12,000 characters by dropping the lowest-ranked demonstrations.

**Changes:**
- **History position:** it is inserted where the template says the chat messages follow, before the final cue line.
- **Token budget:** the harness budget for both calls; the original used 256 plan and 128 response tokens.
- **Opening:** EnPL writes turn 1 itself.
- **Overflow:** a request over the cap with no demonstrations left is recorded instead of stopping the run. This
  happened in 29 of 1369 turns (TopDial) and 9 of 1329 (DuRecDial), always because of a long plan.

**Diagnostics:**
- Demonstrations used per turn:
  - TopDial: 3 in 1332 turns, 2 in 37;
  - DuRecDial: 3 in 721, 2 in 499, 1 in 107, 0 in 2.
- 98% of plans have at least two numbered or bulleted steps.

## SCOPE ("Broaden your SCOPE!", ICLR 2025)

**Method:** the colleague's SCOPE-CRS-lite, built on the official release (chenzhiliang94/convo-plan-SCOPE @b35dbc6,
MIT). The models are in `src/carp/agents/scope_models.py`:
- **State space:** dialogues as points in Llama-Guard-2-8B's 1024-d semantic space.
- **Transitions:** the released 4-seed transition ensemble.
- **Reward:** a goal-conditioned reward head trained by the colleague per dataset on train/dev; a step earns
  R(s', g) − R(s, g).
- **Search:** MCTS with an online Q-network.

**Every turn:**
1. Sample 5 candidates from the harness assistant prompt, so SCOPE = the Qwen3.5 direct row plus semantic search.
2. Embed the dialogue and each candidate continuation.
3. Search from the current state with the candidates as root actions.
4. Reply with the candidate of the highest root Q-value.

**Changes:**
- **Search budget:** a fixed 14 simulations instead of 3 s of wall clock. 14 is the median the colleague's runs
  realized; every turn ran exactly 14.
- **Opening:** SCOPE writes turn 1 itself. The empty dialogue is the empty user turn that the encoder puts in front of
  an assistant-first dialogue.
- **Concurrency:** workers share one copy of the models per process. Llama Guard forwards and searches each run one at
  a time, because searches draw from the process-global torch RNG.

**Diagnostics:**
- 1487 and 1193 turns.
- Root choices spread over all five candidates (each index 18–22% of turns).
- 98% of turns had 5 distinct candidates.

## DPDP ("Planning like Human: A Dual-process Framework for Dialogue Planning", ACL 2024)

**Method:** the colleague's reconstruction (tdrl/baselines/dpdp @9f41970, the commit that trained the checkpoints).
The upstream cs-holder/DPDP repository has no license and only ESConv/CIMA code, so the colleague re-implemented it;
the models and search are in `src/carp/agents/dpdp_models.py`.
- **System 1:** a RoBERTa-large policy (actor + Q head) over 6 dialogue actions: acknowledge, ask_preference, clarify,
  explain, recommend, farewell.
  - The colleague trained it per dataset: weak action labels, Qwen-critic returns, offline actor-critic, then MCTS
    self-play. Both self-play checkpoints are reused.
  - If the top action's probability leads the runner-up by at least 0.2, one LLM call realizes it.
- **System 2 otherwise:** open-loop PUCT MCTS (c = 1, 10 simulations, depth min(5, turns left)).
  - Each new edge is one realized assistant move, the simulated user's reply and 10 critic votes: rejected −1,
    no_progress −0.5, interested 0.1, accepted 1. The edge's reward is their mean.
  - A branch ends on a majority "accepted", an explicit acceptance of the target or an explicit refusal.
  - The reply is the realization of the most visited root action.

**Changes, decided with the user:**
- **Simulated user:** the search's simulated user is the harness simulator (its prompt, client and model), as in
  DPDP's own self-play and in CARP-Full's lookahead. The colleague used tdrl's simulator prompt.
- **Decoding:** greedy for the System-1 reply and for the search's assistant and user turns. The critic samples its
  votes (T=0.7, top_p 0.8, top_k 20, one seed per vote, 8 tokens). Text calls use the harness token budget; the
  original used 128 tokens.
- **Opening:** turn 1 is the direct-LLM opening, because the policy was trained on states that hold a user turn.
  Turn 1 is identical to Qwen3.5 direct in 200/200 scenarios per dataset.
- **Refusal guard:** the colleague's guard (a fixed reply for the rest of the dialogue once the user refused) is not
  used. An explicit refusal still ends a simulated branch.

**The search sees the user's real next reply.** Its simulated user sends exactly the request the evaluation simulator
will send, greedy, on the batch-invariant server. So for the chosen root action, the simulated (assistant, user) pair
equals the real next turn in every System-2 turn: 970/970 on TopDial and 451/451 on DuRecDial.
- CARP-Full's lookahead has the same property by construction: same prompt, client, model, decoding and token budget.
- This is the main difference from the colleague's carp-legacy run (TopDial SR 0.400), whose simulated user was a
  separate prompt.
- The user chose to keep this setting, so that DPDP and CARP-Full have the same access to the simulator.

**Diagnostics:**
- **System 2 share:** 970 of 1066 turns on TopDial and 451 of 1002 on DuRecDial. The legacy run had 1109/1206 and
  567/1027.
- **Actions:** the policy rarely picks "recommend" (25 and 4 turns), as in the legacy run (66 and 6). DuRecDial is
  dominated by "acknowledge" (731 turns).
- **Search depth:** searches often stop at depth 1 (473 of 970 TopDial searches), when the chosen edge already earned a
  majority "accepted".
- **Repeats:** DPDP repeats its previous reply word for word 209 times on TopDial and 69 on DuRecDial. The legacy run
  (sampled) did so 101 and 18 times, and greedy Qwen3.5 direct 75 and 66 times. Its TopDial Ovr. on failed dialogues
  (0.76) is the lowest of any method.

## SCOPE-V2: SCOPE with CARP's unguided prompt (the SCOPE row of Table 1)

**Question:** do CARP's prompt-level guidelines help another planner?

**What changes:** SCOPE-V2 is SCOPE with one change. Its 5 candidates are sampled from CARP's unguided prompt instead
of the harness prompt: the planner's base prompt plus CARP's opening move. That is the prompt of the "CARP prompt, no
planning" row (`--assistant-kwarg scope_candidate_prompt=carp`). The search, reward head, seeds and budgets are
SCOPE's.

**In Table 1:** SCOPE-V2 replaces SCOPE there (decided with the user on 2026-10-26). It mixes in a CARP component,
so it is labeled SCOPE-V2. SCOPE as published (the section above) stays here for reference.

**Run:**
- Command: `bash scripts/h100/run_baseline.sh scope <dataset> --assistant-kwarg scope_candidate_prompt=carp --output-dir
  artifacts/runs/bic/analysis/<dataset>/scope_v2`.
- Wall time: 92 min (TopDial) and 77 min (DuRecDial); no errors.

Bootstrap means, as in Table 1:

| Method | TopDial SR | TopDial AvgT | TopDial Ovr. | DuRecDial SR | DuRecDial AvgT | DuRecDial Ovr. |
|---|---|---|---|---|---|---|
| Qwen3.5 (direct LLM) | 0.396 | 6.96 | 1.69 | 0.581 | 5.93 | 1.99 |
| SCOPE | 0.348 | 7.45 | 1.66 | 0.566 | 5.95 | 2.05 |
| CARP prompt, no planning (greedy) | 0.468 | 6.64 | 1.76 | 0.748 | 4.51 | 2.33 |
| SCOPE-V2 | 0.466 | 6.76 | 1.79 | 0.665 | 5.33 | 2.22 |

Paired comparison: scenarios won only by SCOPE-V2 vs only by the other method, exact two-sided sign test:

| SCOPE-V2 vs | TopDial | DuRecDial |
|---|---|---|
| SCOPE | 55–32 (p=0.018) | 53–33 (p=0.040) |
| CARP prompt, no planning | 36–36 | 35–52 (p=0.086) |
| Qwen3.5 (direct LLM) | 42–28 (p=0.12) | 52–35 (p=0.086) |

**Reading:**
- **The prompt helps:** CARP's prompt lifts SCOPE by 12 points (TopDial) and 10 points (DuRecDial); both gains are
  significant.
- **The search adds nothing on top:** SCOPE-V2 ties the greedy CARP prompt on TopDial and trails it by 8 points on
  DuRecDial. The harness prompt shows the same pattern: SCOPE (0.348 / 0.566) trails the greedy direct LLM
  (0.396 / 0.581). Sampling at T=0.7 plus semantic-space selection does not beat one greedy reply from the same prompt.
- **Ovr.:** SCOPE-V2 scores 2.63 / 2.80 on successful dialogues and 1.05 / 1.06 on failed ones (TopDial / DuRecDial).
- **Consistency:** the colleague's diagnostic SCOPE with CARP's base prompt gives similar numbers (see Reference
  numbers): 0.460 on TopDial, 0.645 on DuRecDial (post-hoc).

## Assets (sha256)

| Asset | Path | sha256 |
|---|---|---|
| EnPL plan bank | /mnt/data/u26anhvl/crs/enpl/enpl-fixed1000-60429/bank/plan-bank.jsonl | 16a9cc606f1e7fbb686385a1befcfa376d7fccf2fb8887276c76a8990de4c709 |
| EnPL bank manifest | …/bank/bank-manifest.json | bfb850381306f5270854b9105a92ddce8dbebc1b23449a684fb2211c1b0ef241 |
| Llama Guard 2 8B manifest | /mnt/data/u26anhvl/crs/scope/assets/Meta-Llama-Guard-2-8B/7d257f3c…/scope-asset-manifest.json | 9e11ddc53a562e90012f340e69c3aafcd12499db4f49f4a02755ada46550c1c4 |
| SCOPE transition manifest | /mnt/data/u26anhvl/crs/scope/assets/transition_models/deterministic/manifest.json | f0369f8013d0956d95d8d45f935dc9f066e0b1bf16a81cd245ed0245ccae749a |
| SCOPE reward head, TopDial | /mnt/data/u26anhvl/crs/scope/scope-fixed1000-60461/reward-training/TopDial/checkpoint-best.pt | 14c134549f665db91d5f6c9f82d9e0c20c67eacde3b1afeda146218464c09140 |
| SCOPE reward head, DuRecDial | …/reward-training/DuRecDial2.0/checkpoint-best.pt | 2ddbc20a11ccf3d686353cc81b02c027b1513132dad02f90ce7b8f2c3648b578 |
| DPDP policy, TopDial | /mnt/data/u26anhvl/crs/dpdp/deadline250-60714/selfplay/TopDial/checkpoint-final.pt | 8a0f94a62bb6d9584ff8546d62765ff9ec368616cabadc65ef3f866a5af26bf2 |
| DPDP policy, DuRecDial | …/selfplay/DuRecDial2.0/checkpoint-final.pt | 6b6d422559e2bca25f42235c611a47ec7d6b1c55b4aebc4ace5726862e7b27f1 |

Every file listed in the Llama Guard and transition manifests is re-hashed when the models load. The DPDP adapter
checks its checkpoint's sha256 against the dataset it runs on. The RoBERTa-large tokenizer and config come from
/mnt/data/duclm3/crs_refactor/tdrl/models/roberta-large/722cf37b1afa9454edce342e7895e588b6ff1d59.

## Fidelity checks (`scripts/baseline_fidelity.py`)

- **EnPL:** our port replays the colleague's EnPL runs in this harness (carp-current, their histories) turn by turn.
  It matched 1106/1106 DuRecDial turns and 199/199 TopDial turns on all of:
  - the retrieved plans;
  - the plan prompt sha256;
  - the response prompt sha256;
  - the prompt length.
- **ProCoT:**
  - The instruction and demonstration equal `topkg/prompt.txt`.
  - Without the visible-context line, our prompt equals the colleague's ProCoT-native prompt on 1166/1166 turns of
    their DuRecDial run.
  - Their v3 system prompt also reproduces (`c282a460…`).
- **SCOPE:**
  - Our Llama Guard encoder reproduces the goal and first user-state vectors stored in the colleague's
    reward-training data: min cosine 0.9999999 on GPU, max |diff| 1.2e-4, i.e. one fp16 step.
  - One search with the same seed returns identical Q-values and visits.
- **DPDP**, on every DPDP turn of the colleague's carp-legacy run (TopDial / DuRecDial), all identical:
  - policy probabilities, exactly equal, and System 1/2 choices: 1206/1206 and 1027/1027 turns;
  - System-1 realizer requests rebuilt from our prompt functions (sha256 of their payload): 97/97 and 460/460;
  - critic requests: 60,340/60,340 and 21,690/21,690;
  - their MCTS trees replayed through our search (root visits, Q-values and chosen action): 1109/1109 and 567/567.

## Reference numbers (not comparable: different protocol)

These are the colleague's runs on the same 200 scenarios (/mnt/data/u26anhvl/crs/carp_eval, read 2026-10-26). They
are only a sanity reference, because they differ in:
- a shared opening;
- T=0.7 inside the methods (top_p 0.8, top_k 20), for every carp-legacy and native-bic run;
- for carp-legacy, non-batch-invariant generation.

Runs:
- **carp-legacy:** `carp-legacy-full-v1/<method>/<dataset>`, protocol `carp_legacy_v1`.
- **native-bic:** `durecdial-native-bic-full-v1/<method>/DuRecDial2.0`, `carp_legacy_v1` with variant `native`.
- **carp-current:** `carp-current-e5bf703-full-v2-62061/<method>/<dataset>`, this repository at e5bf703 with the legacy
  base prompt and opening. Only its DuRecDial runs are complete (EnPL TopDial stopped at 34/200).

SR (AvgT); every column covers all 200 scenarios. Our runs use raw means, not the bootstrap means of Table 1.

| Method | carp-legacy TopDial | carp-legacy DuRecDial | native-bic DuRecDial | carp-current DuRecDial | this run TopDial | this run DuRecDial |
|---|---|---|---|---|---|---|
| Qwen3.5 (direct LLM) | 0.315 (7.47) | 0.495 (6.68) | — | — | 0.395 (6.97) | 0.580 (5.94) |
| ProCoT | 0.325 (7.53) | 0.430 (6.93) | — | 0.425 (6.96) v3 / 0.485 (6.83) native | 0.325 (7.46) | 0.510 (6.68) |
| EnPL | 0.370 (7.17) | 0.505 (6.61) | — | 0.525 (6.53) | 0.415 (6.84) | 0.515 (6.64) |
| SCOPE | 0.410 (7.17) | 0.505 (6.50) | 0.500 (6.75) | — | 0.350 (7.43) | 0.565 (5.96) |
| SCOPE, CARP-aligned prompt (diagnostic) | 0.460 (7.03) | 0.645 (5.43) | — | — | — | — |
| DPDP | 0.400 (7.07) | 0.580 (6.13) | 0.520 (6.48) | — | 0.500 (6.33) | 0.600 (6.01) |
| T-EPL | 0.470 (6.70) | 0.660 (5.57) | — | — | — | — |
| CARP-R | — | — | — | — | 0.465 (6.86) | 0.710 (4.86) |
| CARP | — | — | — | — | 0.570 (6.50) | 0.765 (4.78) |

Paired comparison with carp-legacy (scenarios won only by this run vs only by the colleague's run; exact two-sided
sign test, p shown below 0.05):

| Method | TopDial | DuRecDial |
|---|---|---|
| Qwen3.5 (direct LLM) | 37–21 (p=0.048) | 52–35 |
| ProCoT | 28–28 | 36–20 (p=0.044) |
| EnPL | 41–32 | 47–45 |
| SCOPE | 31–43 | 44–32 |
| DPDP | 44–24 (p=0.021) | 39–35 |
| SCOPE, CARP-aligned prompt (diagnostic) | 26–48 (p=0.014) | 36–52 |

SCOPE, CARP-aligned prompt: the colleague's post-hoc diagnostic adapter (`adapter_mode` `carp-v1-core-from-turn-zero`):
SCOPE's candidate generation runs on CARP's legacy base prompt from turn 0, with the same SCOPE search and reward head.
It is marked `diagnostic_only` in the reports, so it is not a Table 1 row.
- **TopDial:** `topdial-scope-aligned-full-v1`, 200 scenarios, one run. SR 0.460 (92/200), AvgT 7.03.
- **DuRecDial:** `durecdial-scope-aligned-full-v1`, 200 scenarios. It merges two 100-scenario shards that were chosen
  from the outcome of the earlier native SCOPE run (variant `carp-v1-failure-recovery-legacy`):
  - the 100 native failures re-run: 64 recovered (SR 0.640, AvgT 5.55);
  - the 100 native successes re-run: 65 retained (SR 0.650, AvgT 5.31);
  - merged SR 0.645 (129/200), AvgT 5.43. The partition uses native outcomes, so this number is post-hoc and not a clean
    estimate of the method.

T-EPL (`tepl_v2`, method T-EPL-v2) has no run in this harness, and CARP-R / CARP (`carp_r_V1`, `carp_full_V1` in `results/test200_bic.md`) have no
colleague run, so none of them has a paired comparison. T-EPL's carp-legacy
runs are imported as-is under `artifacts/runs/external/test200/<dataset>/tepl` (`scripts/import_carp_legacy.py`).

Against native-bic DuRecDial: SCOPE 46–33, DPDP 49–33. DPDP uses the same checkpoint on both sides (`8a0f94a6…` on
TopDial).

Not in the table:
- the colleague's `enpl-core-qwen-e2e400-v1-62061` (another EnPL reconstruction, `enpl_core_qwen`, greedy):
  TopDial 0.355 (7.38), DuRecDial 0.485 (6.77);
- the colleague's CARP-aligned DPDP shard `durecdial-dpdp-scope-failure-recovery-v2` (adapter
  `carp-v1-core-from-turn-zero`, 96 scenarios, SR 0.344);
- runs whose files are not readable to us: `durecdial-dpdp-success-retention-v1`.

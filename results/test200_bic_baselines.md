# Planning baselines (ProCoT, EnPL, SCOPE) on the batch-invariant test-200 runs

The three rows added to paper Table 1 (`results/test200_bic_tables.md`). Each is a native assistant adapter of this
harness (`src/carp/agents/{procot,enpl,scope}.py`). Each ports a colleague's frozen implementation (project `tdrl`,
snapshot of 2026-10-20 at /mnt/data/u26anhvl/crs/crs_code/crs_www/tdrl) and reuses its pre-built assets, with no
retraining.

## Protocol

- **Same as the other Table 1 rows:**
  - the same 200 scenarios per dataset;
  - the harness user simulator and moderator;
  - every role on the batch-invariant Qwen3.5-9B server (:8002), thinking off, 3072 output tokens.
- **Run command:** `bash scripts/h100/run_baseline.sh <procot|enpl|scope> <topdial|durecdial>`. It uses 24 workers and
  writes to `artifacts/runs/bic/table1/<dataset>/<method>`. Asset paths come from `scripts/h100/env.sh`.
- **SCOPE GPU:** SCOPE loads its models on `CARP_TORCH_GPU=0`, about 23 GB per process.
- **Requests:** each LLM call is one user message, because Qwen3.5's chat template rejects a system-only request. The
  frozen system prompt comes first, then the dialogue history.
- **Decoding:**
  - ProCoT and EnPL are greedy.
  - SCOPE samples its 5 candidates at T=0.7, top_p 0.8, top_k 20, one seed per (scenario, turn, candidate):
    `derived_seed(17, …)`, as in tdrl. The vLLM client now takes optional `top_p` / `top_k`.
- **Reproducibility:** every run is deterministic. For each method, 2 scenarios run with 2 workers and again with 1
  worker gave identical transcripts and per-turn metadata.
- **Errors and wall time:** no run had an error. Wall times, all running at once on the one BIC server:
  - ProCoT: 26–27 min per dataset;
  - EnPL: 69–74 min;
  - SCOPE: 88 min (DuRecDial) and 107 min (TopDial).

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

## Assets (sha256)

| Asset | Path | sha256 |
|---|---|---|
| EnPL plan bank | /mnt/data/u26anhvl/crs/enpl/enpl-fixed1000-60429/bank/plan-bank.jsonl | 16a9cc606f1e7fbb686385a1befcfa376d7fccf2fb8887276c76a8990de4c709 |
| EnPL bank manifest | …/bank/bank-manifest.json | bfb850381306f5270854b9105a92ddce8dbebc1b23449a684fb2211c1b0ef241 |
| Llama Guard 2 8B manifest | /mnt/data/u26anhvl/crs/scope/assets/Meta-Llama-Guard-2-8B/7d257f3c…/scope-asset-manifest.json | 9e11ddc53a562e90012f340e69c3aafcd12499db4f49f4a02755ada46550c1c4 |
| SCOPE transition manifest | /mnt/data/u26anhvl/crs/scope/assets/transition_models/deterministic/manifest.json | f0369f8013d0956d95d8d45f935dc9f066e0b1bf16a81cd245ed0245ccae749a |
| SCOPE reward head, TopDial | /mnt/data/u26anhvl/crs/scope/scope-fixed1000-60461/reward-training/TopDial/checkpoint-best.pt | 14c134549f665db91d5f6c9f82d9e0c20c67eacde3b1afeda146218464c09140 |
| SCOPE reward head, DuRecDial | …/reward-training/DuRecDial2.0/checkpoint-best.pt | 2ddbc20a11ccf3d686353cc81b02c027b1513132dad02f90ce7b8f2c3648b578 |

Every file listed in the Llama Guard and transition manifests is re-hashed when the models load.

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

## Reference numbers (not comparable: different protocol)

These are the colleague's runs on the same 200 scenarios. They are only a sanity reference, because they differ in:
- a shared opening;
- T=0.7 inside the methods;
- for carp-legacy, non-batch-invariant generation.

| Method | carp-legacy TopDial SR | carp-legacy DuRecDial SR | carp-current DuRecDial SR | this run TopDial / DuRecDial |
|---|---|---|---|---|
| ProCoT | 0.325 | 0.430 | 0.425 (v3) / 0.485 (native, greedy) | 0.325 / 0.510 |
| EnPL | 0.370 | 0.505 | 0.525 | 0.415 / 0.515 |
| SCOPE | — | 0.505 | — | 0.350 / 0.565 |

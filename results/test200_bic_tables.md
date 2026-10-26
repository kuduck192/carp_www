# Paper Tables 1 and 2 on the batch-invariant test-200 runs

- **Setup:** every role on Qwen3.5-9B with batch-invariant greedy decoding; official CARP prompts (V1, `--carp-opening open`).
  - The exception is the Qwen3.5 (direct LLM) row, which uses the colleague's `carp_legacy_v1` direct-LLM records (`direct_llm_v2`): same 200 scenarios, user simulator and moderator, but a shared opening, temperature 0.7 and non-batch-invariant generation. Imported with `scripts/import_carp_legacy.py` (`artifacts/runs/external/test200/<dataset>/direct_llm`); its Ovr. is judged like the other rows. The same baseline run in this harness (`--assistant-adapter llm`: SR 0.396 / 0.581, AvgT 6.96 / 5.93, Ovr. 1.69 / 1.99) is kept outside Table 1 as `qwen35_bic`.
  - The planning baselines ProCoT, EnPL, SCOPE-V2 and DPDP run under the same protocol (`scripts/h100/run_baseline.sh`).
  - How they were ported and checked: `results/test200_bic_baselines.md`.
- **SR / AvgT:** means over 1000 bootstrap resamples of the 200 scenarios (seed 2911, the same resampled indices for every method).
  - The indices are drawn once with `numpy.random.default_rng(2911)` over the sorted scenario ids.
  - `scripts/paper_tables.py` computes Table 1 and the Ovr. rows; it reproduces the earlier rows exactly.
- **Ovr.:** Qwen3.5-9B judge; see `results/test200_bic_quality.md`.
- **Paired comparisons:** p-values are from an exact two-sided sign test; only those below 0.05 are shown.

## Table 1

| Method | TopDial SR | TopDial AvgT | TopDial Ovr. | DuRecDial SR | DuRecDial AvgT | DuRecDial Ovr. |
|---|---|---|---|---|---|---|
| Qwen3.5 (direct LLM) | 0.319 | 7.44 | 1.64 | 0.493 | 6.69 | 2.19 |
| DiffTOD | 0.479 | 6.63 | 1.81 | 0.653 | 5.34 | 2.24 |
| ProCoT | 0.326 | 7.45 | 1.57 | 0.511 | 6.68 | 1.84 |
| EnPL | 0.415 | 6.84 | 1.89 | 0.515 | 6.65 | 2.10 |
| SCOPE-V2 | 0.466 | 6.76 | 1.79 | 0.665 | 5.33 | 2.22 |
| DPDP | 0.501 | 6.32 | 1.60 | 0.600 | 6.01 | 2.11 |
| CARP-R | 0.467 | 6.83 | 1.72 | 0.710 | 4.86 | 2.28 |
| CARP | 0.572 | 6.48 | 1.97 | 0.765 | 4.77 | 2.35 |

Paired comparison with Qwen3.5 (scenarios won only by the method vs only by Qwen3.5):

| Method | TopDial | DuRecDial |
|---|---|---|
| CARP | 69–18 (p<0.001) | 76–22 (p<0.001) |
| CARP-R | 58–28 (p=0.002) | 70–27 (p<0.001) |
| DPDP | 54–17 (p<0.001) | 49–28 (p=0.022) |
| SCOPE-V2 | 62–32 (p=0.003) | 63–29 (p<0.001) |
| EnPL | 52–32 (p=0.038) | 46–42 |
| ProCoT | 32–30 | 41–38 |
| DiffTOD | 60–27 (p<0.001) | 61–29 (p<0.001) |

How the baseline rows are built (details in `results/test200_bic_baselines.md`):
- **ProCoT** (Deng et al., 2023):
  - The authors' one-shot fs-pcot prompt plus the visible target, profile and knowledge. One call per turn.
  - Turn 1 is the direct-LLM opening, because ProCoT cannot open a conversation.
- **EnPL** (Thoughts to Target, EMNLP 2024): every turn,
  - retrieve 3 demonstration plans from the training-only ConvPlan bank;
  - make one planning call;
  - make one response call.
- **SCOPE-V2**, SCOPE (ICLR 2025) with candidates from CARP's prompt:
  - 5 sampled candidates per turn (seeded; T=0.7, top_p 0.8, top_k 20) from CARP's unguided prompt: the planner's
    base prompt plus CARP's opening move.
  - It picks one by semantic-space MCTS: 14 simulations over the released transition models and a goal-conditioned
    reward head.
  - It replaces SCOPE as published, whose candidates come from the harness prompt (decided with the user). That
    original SCOPE scored 0.348 / 0.566, with paired comparisons 34–43 / 37–40 against Qwen3.5. SCOPE-V2 beats it
    55–32 (p=0.018) and 53–33 (p=0.040), but it does not beat greedy decoding of the same CARP prompt (0.468 / 0.748).
    See `results/test200_bic_baselines.md`.
- **DPDP** (ACL 2024):
  - A RoBERTa-large policy over 6 dialogue actions answers alone when it is confident.
  - Otherwise MCTS (10 simulations) realizes actions with the LLM, simulates the user with the harness simulator,
    and scores each edge with 10 critic votes.
  - Like CARP-Full's lookahead, its search therefore sees the user's real next reply. Greedy decoding on the
    batch-invariant server makes the simulated reply identical to the real one in every System-2 turn.

## Table 2

% Rollouts is the share of dispatched online states (turns after the greeting) routed to off-map recovery.

| Method | TopDial SR | TopDial AvgT | TopDial % Rollouts | DuRecDial SR | DuRecDial AvgT | DuRecDial % Rollouts |
|---|---|---|---|---|---|---|
| CARP-R (no rollouts) | 0.467 | 6.83 | 0% | 0.710 | 4.86 | 0% |
| CARP | 0.572 | 6.48 | 53.41% | 0.765 | 4.77 | 58.47% |
| CARP w/ Qwen3 Embedding value | 0.535 | 6.70 | 100% | 0.739 | 4.89 | 99.87% |
| Random rollouts | 0.536 | 6.70 | 53.72% | 0.746 | 4.87 | 55.94% |
| Rollouts on all states | 0.544 | 6.54 | 100% | 0.690 | 5.26 | 100% |

How the rows are built:
- **CARP w/ Qwen3 Embedding value:** cosine distance of the frozen Qwen3-Embedding-8B state vectors replaces $d_\theta$ in retrieval, dispatch and rollout scoring. The thresholds follow the same rule as for $d_\theta$: H_cover = 0.0391, the median one-step cosine distance; H_reach = 0.0615, at the same ratio to H_cover as for $d_\theta$. Live states sit 3.1–3.7 one-step units from their nearest reference, so almost every state is off-map.
- **Random rollouts:** each state goes to recovery with probability p = CARP's state-level rollout share (TopDial 0.5341, DuRecDial 0.5847).

Paired comparison with CARP (scenarios won only by CARP vs only by the variant):

| Variant | TopDial | DuRecDial |
|---|---|---|
| Qwen3 Embedding value | 45–38 | 36–31 |
| Random rollouts | 38–31 | 28–24 |
| Rollouts on all states | 41–36 | 34–19 (p=0.053) |

None of these differences is significant at 0.05.

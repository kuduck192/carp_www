# Paper Tables 1 and 2 on the batch-invariant test-200 runs

- **Setup:** every role on Qwen3.5-9B with batch-invariant greedy decoding; official CARP prompts (V1, `--carp-opening open`).
- **SR / AvgT:** means over 1000 bootstrap resamples of the 200 scenarios (seed 2911, the same resampled indices for every method).
- **Ovr.:** Qwen3.5-9B judge; see `results/test200_bic_quality.md`.

## Table 1

| Method | TopDial SR | TopDial AvgT | TopDial Ovr. | DuRecDial SR | DuRecDial AvgT | DuRecDial Ovr. |
|---|---|---|---|---|---|---|
| Qwen3.5 (direct LLM, `--assistant-adapter llm`) | 0.396 | 6.96 | 1.69 | 0.581 | 5.93 | 1.99 |
| DiffTOD | 0.479 | 6.63 | 1.81 | 0.653 | 5.34 | 2.24 |
| CARP-R | 0.467 | 6.83 | 1.72 | 0.710 | 4.86 | 2.28 |
| CARP | 0.572 | 6.48 | 1.97 | 0.765 | 4.77 | 2.35 |

Paired comparison with Qwen3.5 (scenarios won only by the method vs only by Qwen3.5):

| Method | TopDial | DuRecDial |
|---|---|---|
| CARP | 55–20 (p<0.001) | 56–19 (p<0.001) |
| CARP-R | 45–31 | 52–26 (p=0.004) |
| DiffTOD | 46–29 | 53–38 |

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

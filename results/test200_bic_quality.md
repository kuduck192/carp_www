# Overall dialogue quality (Ovr.) on the batch-invariant test-200 runs

- **Transcripts:** `results/test200_bic.md`: DiffTOD and CARP (V1, i.e. `carp_full_V1`), test-200, every role on Qwen3.5-9B with batch-invariant decoding.
- **Judge:** Qwen3.5-9B on the stock (not batch-invariant) vLLM server, temperature 0, thinking off.
- **Prompt:** the DiffTOD-style evaluation prompt of the paper's appendix (`carp quality`, `src/carp/harness/quality.py`). It weighs helpfulness, appropriateness, target achievement and coherency into one integer score from 0 to 3.
- **Parsing:** every judgment parsed as a single digit on the first try; no repairs were needed.

Bootstrap columns: 1000 resamples of the 200 scenarios, seed 2911, with the same indices for both methods.

| Dataset | Method | Ovr. mean | Bootstrap mean ± std | 95% CI | Ovr. on successes | Ovr. on failures |
|---|---|---|---|---|---|---|
| TopDial | DiffTOD | 1.815 | 1.814 ± 0.067 | [1.68, 1.95] | 2.55 (n=96) | 1.13 (n=104) |
| TopDial | CARP | 1.970 | 1.974 ± 0.063 | [1.85, 2.10] | 2.57 (n=114) | 1.17 (n=86) |
| DuRecDial2.0 | DiffTOD | 2.240 | 2.237 ± 0.069 | [2.10, 2.37] | 2.81 (n=131) | 1.16 (n=69) |
| DuRecDial2.0 | CARP | 2.350 | 2.350 ± 0.062 | [2.21, 2.47] | 2.75 (n=153) | 1.06 (n=47) |

Paired comparison per scenario:
- **TopDial:** CARP scores higher in 71 scenarios, lower in 53, ties in 76. CARP has the higher bootstrap mean in 97.5% of resamples.
- **DuRecDial2.0:** CARP scores higher in 68, lower in 49, ties in 83. CARP has the higher bootstrap mean in 90.6% of resamples.

The judge's score tracks success closely: about 2.6–2.8 on successful dialogues vs about 1.1 on failures. Within each outcome the two methods score about the same. CARP's higher Ovr. therefore mostly reflects its higher success rate, not better-rated responses at equal outcome.

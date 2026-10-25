# Overall dialogue quality (Ovr.) on the batch-invariant test-200 runs

- **Transcripts:** test-200, every role on Qwen3.5-9B with batch-invariant decoding.
  - From `results/test200_bic.md`: DiffTOD, CARP-R (V1, i.e. `carp_r_V1`) and CARP (V1, i.e. `carp_full_V1`).
  - Qwen3.5 (direct LLM), the paper's Qwen3.5 row: zero-shot with the evaluation harness's assistant prompt (`--assistant-adapter llm`).
  - CARP prompt, no planning: CARP's base prompt and opening move without guidance or rollouts (`carp_r --carp-h-cover 0 --carp-opening open`). This row is not in the paper.
- **Judge:** Qwen3.5-9B on the stock (not batch-invariant) vLLM server, temperature 0, thinking off.
- **Prompt:** the DiffTOD-style evaluation prompt of the paper's appendix (`carp quality`, `src/carp/harness/quality.py`). It weighs helpfulness, appropriateness, target achievement and coherency into one integer score from 0 to 3.
- **Parsing:** every judgment parsed as a single digit on the first try; no repairs were needed.

Bootstrap columns: 1000 resamples of the 200 scenarios, seed 2911, with the same indices for all methods; these bootstrap means are the Ovr. column of the paper's Table 1.

| Dataset | Method | Ovr. mean | Bootstrap mean ± std | 95% CI | Ovr. on successes | Ovr. on failures |
|---|---|---|---|---|---|---|
| TopDial | Qwen3.5 (direct LLM) | 1.685 | 1.690 ± 0.068 | [1.54, 1.82] | 2.68 (n=79) | 1.03 (n=121) |
| TopDial | CARP prompt, no planning | 1.750 | 1.755 ± 0.071 | [1.61, 1.89] | 2.70 (n=93) | 0.93 (n=107) |
| TopDial | DiffTOD | 1.815 | 1.814 ± 0.067 | [1.68, 1.95] | 2.55 (n=96) | 1.13 (n=104) |
| TopDial | CARP-R | 1.710 | 1.717 ± 0.076 | [1.56, 1.86] | 2.70 (n=93) | 0.85 (n=107) |
| TopDial | CARP | 1.970 | 1.974 ± 0.063 | [1.85, 2.10] | 2.57 (n=114) | 1.17 (n=86) |
| DuRecDial2.0 | Qwen3.5 (direct LLM) | 1.985 | 1.989 ± 0.073 | [1.84, 2.13] | 2.72 (n=116) | 0.98 (n=84) |
| DuRecDial2.0 | CARP prompt, no planning | 2.335 | 2.331 ± 0.068 | [2.19, 2.46] | 2.81 (n=150) | 0.90 (n=50) |
| DuRecDial2.0 | DiffTOD | 2.240 | 2.237 ± 0.069 | [2.10, 2.37] | 2.81 (n=131) | 1.16 (n=69) |
| DuRecDial2.0 | CARP-R | 2.275 | 2.275 ± 0.068 | [2.14, 2.41] | 2.79 (n=142) | 1.02 (n=58) |
| DuRecDial2.0 | CARP | 2.350 | 2.350 ± 0.062 | [2.21, 2.47] | 2.75 (n=153) | 1.06 (n=47) |

Paired comparison per scenario:
- **TopDial:** CARP scores higher in 71 scenarios, lower in 53, ties in 76. CARP has the higher bootstrap mean in 97.5% of resamples.
- **DuRecDial2.0:** CARP scores higher in 68, lower in 49, ties in 83. CARP has the higher bootstrap mean in 90.6% of resamples.

The judge's score tracks success closely: about 2.6–2.8 on successful dialogues vs about 1.1 on failures. Within each outcome the two methods score about the same. CARP's higher Ovr. therefore mostly reflects its higher success rate, not better-rated responses at equal outcome.

# Overall dialogue quality (Ovr.) on the batch-invariant test-200 runs

- **Transcripts:** test-200, every role on Qwen3.5-9B with batch-invariant decoding.
  - From `results/test200_bic.md`: DiffTOD, CARP-R (V1, i.e. `carp_r_V1`) and CARP (V1, i.e. `carp_full_V1`).
  - Qwen3.5 (direct LLM), the paper's Qwen3.5 row: the colleague's `carp_legacy_v1` `direct_llm_v2` records (shared opening, temperature 0.7, not batch-invariant), imported to `artifacts/runs/external/test200/<dataset>/direct_llm` and judged under the label `Qwen3.5-direct-legacy`.
  - Qwen3.5 (direct LLM, this harness): the same baseline run here, zero-shot with the evaluation harness's assistant prompt (`--assistant-adapter llm`, batch-invariant, greedy). Not in the paper's table.
  - CARP prompt, no planning: CARP's base prompt and opening move without guidance or rollouts (`carp_r --carp-h-cover 0 --carp-opening open`). This row is not in the paper.
  - The planning baselines ProCoT, EnPL, SCOPE and DPDP (`artifacts/runs/bic/table1/<dataset>/{procot,enpl,scope,dpdp}`); see `results/test200_bic_baselines.md`.
  - SCOPE-V2, Table 1's SCOPE row: SCOPE with candidates from CARP's unguided prompt (`artifacts/runs/bic/analysis/<dataset>/scope_v2`).
- **Judge:** Qwen3.5-9B on the stock (not batch-invariant) vLLM server, temperature 0, thinking off.
- **Prompt:** the DiffTOD-style evaluation prompt of the paper's appendix (`carp quality`, `src/carp/harness/quality.py`). It weighs helpfulness, appropriateness, target achievement and coherency into one integer score from 0 to 3.
- **Parsing:** every judgment parsed as a single digit on the first try; no repairs were needed.
- **Scoring the baselines:** the baseline transcripts were scored later, on the same server restarted with the same arguments; the earlier labels kept their stored judgments.
- **Recomputing:** `scripts/paper_tables.py --quality` recomputes every row below from `artifacts/quality/bic_test200/<dataset>/judgments.jsonl`.

Bootstrap columns: 1000 resamples of the 200 scenarios, seed 2911, with the same indices for all methods; these bootstrap means are the Ovr. column of the paper's Table 1.

| Dataset | Method | Ovr. mean | Bootstrap mean ± std | 95% CI | Ovr. on successes | Ovr. on failures |
|---|---|---|---|---|---|---|
| TopDial | Qwen3.5 (direct LLM) | 1.635 | 1.642 ± 0.067 | [1.51, 1.78] | 2.52 (n=63) | 1.23 (n=137) |
| TopDial | Qwen3.5 (direct LLM, this harness) | 1.685 | 1.690 ± 0.068 | [1.54, 1.82] | 2.68 (n=79) | 1.03 (n=121) |
| TopDial | CARP prompt, no planning | 1.750 | 1.755 ± 0.071 | [1.61, 1.89] | 2.70 (n=93) | 0.93 (n=107) |
| TopDial | DiffTOD | 1.815 | 1.814 ± 0.067 | [1.68, 1.95] | 2.55 (n=96) | 1.13 (n=104) |
| TopDial | ProCoT | 1.565 | 1.569 ± 0.062 | [1.46, 1.70] | 2.63 (n=65) | 1.05 (n=135) |
| TopDial | EnPL | 1.890 | 1.893 ± 0.064 | [1.76, 2.02] | 2.54 (n=83) | 1.43 (n=117) |
| TopDial | SCOPE | 1.665 | 1.663 ± 0.062 | [1.54, 1.78] | 2.50 (n=70) | 1.22 (n=130) |
| TopDial | SCOPE-V2 | 1.785 | 1.788 ± 0.064 | [1.66, 1.91] | 2.63 (n=93) | 1.05 (n=107) |
| TopDial | DPDP | 1.595 | 1.596 ± 0.081 | [1.45, 1.75] | 2.43 (n=100) | 0.76 (n=100) |
| TopDial | CARP-R | 1.710 | 1.717 ± 0.076 | [1.56, 1.86] | 2.70 (n=93) | 0.85 (n=107) |
| TopDial | CARP | 1.970 | 1.974 ± 0.063 | [1.85, 2.10] | 2.57 (n=114) | 1.17 (n=86) |
| DuRecDial2.0 | Qwen3.5 (direct LLM) | 2.190 | 2.186 ± 0.060 | [2.07, 2.29] | 2.74 (n=99) | 1.65 (n=101) |
| DuRecDial2.0 | Qwen3.5 (direct LLM, this harness) | 1.985 | 1.989 ± 0.073 | [1.84, 2.13] | 2.72 (n=116) | 0.98 (n=84) |
| DuRecDial2.0 | CARP prompt, no planning | 2.335 | 2.331 ± 0.068 | [2.19, 2.46] | 2.81 (n=150) | 0.90 (n=50) |
| DuRecDial2.0 | DiffTOD | 2.240 | 2.237 ± 0.069 | [2.10, 2.37] | 2.81 (n=131) | 1.16 (n=69) |
| DuRecDial2.0 | ProCoT | 1.845 | 1.844 ± 0.070 | [1.71, 1.98] | 2.63 (n=102) | 1.03 (n=98) |
| DuRecDial2.0 | EnPL | 2.105 | 2.103 ± 0.066 | [1.98, 2.23] | 2.73 (n=103) | 1.44 (n=97) |
| DuRecDial2.0 | SCOPE | 2.050 | 2.053 ± 0.066 | [1.92, 2.18] | 2.74 (n=113) | 1.15 (n=87) |
| DuRecDial2.0 | SCOPE-V2 | 2.215 | 2.216 ± 0.066 | [2.09, 2.35] | 2.80 (n=133) | 1.06 (n=67) |
| DuRecDial2.0 | DPDP | 2.105 | 2.108 ± 0.072 | [1.96, 2.24] | 2.66 (n=120) | 1.27 (n=80) |
| DuRecDial2.0 | CARP-R | 2.275 | 2.275 ± 0.068 | [2.14, 2.41] | 2.79 (n=142) | 1.02 (n=58) |
| DuRecDial2.0 | CARP | 2.350 | 2.350 ± 0.062 | [2.21, 2.47] | 2.75 (n=153) | 1.06 (n=47) |

Paired comparison per scenario:
- **TopDial:** CARP scores higher in 71 scenarios, lower in 53, ties in 76. CARP has the higher bootstrap mean in 97.5% of resamples.
- **DuRecDial2.0:** CARP scores higher in 68, lower in 49, ties in 83. CARP has the higher bootstrap mean in 90.6% of resamples.

The judge's score tracks success closely: about 2.6–2.8 on successful dialogues vs about 1.1 on failures. Within each outcome the two methods score about the same. CARP's higher Ovr. therefore mostly reflects its higher success rate, not better-rated responses at equal outcome. EnPL is the exception among the baselines: its failed dialogues score 1.43–1.44, so its Ovr. sits above DiffTOD on TopDial (1.89 vs 1.81) despite a lower SR. DPDP goes the other way on TopDial: its failed dialogues score 0.76, the lowest of any method, and it often repeats its previous reply word for word (209 times in 200 dialogues). The colleague's Qwen3.5 records are another exception: on DuRecDial2.0 its 101 failed dialogues score 1.65 (vs 0.98 for the same baseline here), which puts its Ovr. (2.19) above EnPL, DPDP and ProCoT despite the lowest SR among them.

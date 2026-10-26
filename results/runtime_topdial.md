# Runtime per dialogue on one H100 (TopDial)

## Protocol

- **Hardware and servers:** one H100 80GB node (Slurm job 61554).
  - Every LLM role (assistant, user simulator, moderator, and any lookahead) uses one stock vLLM 0.30 Qwen3.5-9B server on GPU0; it is not batch-invariant.
  - Embeddings come from Qwen3-Embedding-8B on GPU1.
  - Method-specific models (DiffTOD's SEDD, SCOPE's guard and transition models, DPDP's RoBERTa policy, T-EPL's BERT policy and MiniLM retriever) run on GPU1.
- **Scenarios:** 5 TopDial test scenarios (seed 2911) on which every method below ran all 10 turns in its Table 1 run: s_2100_1, s_3464_1, s_4484_1, s_5268_2, s_5935_0.
- **Method settings:** each method replays its Table 1 configuration (the run's `config.json`) with `scripts/runtime_benchmark.py`.
  - T-EPL's Table 1 records were imported, so it has no run in this harness. It uses the `tepl` adapter instead, a port of the colleague's `tepl_v2` ([baseline_crs](https://github.com/VuLamAnh151203/baseline_crs) @64ed80e).
  - The adapter loads the colleague's trained TopDial policy checkpoint and experience memory (`/mnt/data/u26anhvl/crs/epl/epl-fixed1000-60111`). Its config is `artifacts/runs/runtime/configs/tepl_topdial.json`: the DPDP Table 1 config with the adapter and these paths swapped.
- **Execution:** one dialogue at a time (one worker), one method after another, with no other load on the servers.
- **Timing:**
  - The first dialogue (s_3464_1) is a warm-up for every method and is excluded. It carries one-off model loading and CUDA start-up.
  - Times are normalized to a 10-turn dialogue, because EnPL ended one dialogue at turn 1.
- **What is counted:**
  - *Assistant s/dialogue* is the method's own time: every LLM, embedding and model call it makes.
  - *End-to-end* adds the user simulator and moderator.
  - DiffTOD also pays its plan generation: 5 SEDD-medium samples per dialogue, 1024 steps, sequence length 1024, measured with `scripts/difftod_plan_runtime.py` on the same GPU type. It took 78.6 s per dialogue, or about 15.7 s per plan.

## Table

| Method | Assistant s/dialogue | End-to-end s/dialogue | LLM calls / turn | Prompt tokens / turn | Embedded texts / turn |
|---|---|---|---|---|---|
| Qwen3.5 (direct LLM) | 2.3 | 4.7 | 1.0 | 1139 | 0.0 |
| ProCoT | 8.9 | 11.3 | 1.0 | 1487 | 0.0 |
| EnPL | 21.8 | 24.2 | 2.0 | 4352 | 0.0 |
| T-EPL | 27.8 | 30.1 | 9.4 | 13131 | 0.0 |
| DiffTOD | 81.1 (2.5 online + 78.6 plan generation) | 83.6 | 1.0 | 1232 | 0.0 |
| SCOPE-V2 | 50.9 | 53.3 | 5.0 | 6072 | 0.0 |
| DPDP | 41.3 | 43.5 | 57.1 | 76928 | 0.0 |
| CARP-R | 3.5 | 6.1 | 1.0 | 1244 | 1.9 |
| CARP | 15.9 | 18.4 | 4.9 | 4827 | 6.5 |

## Notes

- **DPDP:** its time varies widely between dialogues (20–79 s), depending on how often its policy falls back to MCTS.
- **CARP:** it spends rollouts only on off-map states, so its cost depends on coverage. On these 5 hard (all-failed) scenarios it routed most states to recovery.
- **SCOPE-V2:** samples 5 candidates per turn and runs 14 MCTS simulations over its transition models.
- **T-EPL:**
  - Every turn after the opening runs P-UCT with 5 simulations. Each new edge costs two LLM calls (the assistant move and the simulated user's reply), one BERT policy call and one MiniLM embedding of the state; a final call then writes the reply.
  - Here that came to 10.4 LLM calls per planned turn, plus per turn 4.2 MiniLM embeddings and 4.7 BERT calls on GPU1. The embedding column counts only server embeddings, so it shows 0. No turn hit its refusal guard.
  - **Port check against the colleague's records** on the same 5 scenarios:
    - the same request structure: 11 calls per planned turn, 7 on the last turn;
    - the same tokens per request: about 1.4k prompt and 33 completion tokens;
    - the same chosen action: `ask_preference` on every planned turn (2 exceptions here).
  - Their run took about 106 s per dialogue, because their server returned only about 30 output tokens per second of request time. On this table's shared server, T-EPL takes 27.8 s.
- **Table 1 runs:** these used the batch-invariant server at 24 workers per run, so their wall times are not comparable with this table.

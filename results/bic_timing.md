# Batch-invariant serving: wall time of the test-200 runs

## Setup

- **Server:** one batch-invariant Qwen3.5-9B server on GPU1:8002 serves every role (assistant, user simulator,
  moderator, CARP-Full lookahead).
  - vLLM 0.30 + PR #60033 with `VLLM_BATCH_INVARIANT=1`.
  - `--max-num-batched-tokens 32768 --max-num-seqs 256`, util 0.50. The embedding server shares the GPU, so
    the KV cache is 17.6 GiB, about 510k tokens.
- **Load:** 14 eval processes ran at once from 14:18 UTC, with 24 workers each, on 2026-10-24. Seven started
  at 14:18 and seven at 14:22.
- **Determinism:** the CARP-R legacy dev-200 run reproduces `bic_check` (batch-invariant at 8192/64 with 2
  concurrent runs) exactly, with 200/200 identical transcripts. Outputs therefore do not depend on server
  flags or load.

## Wall time per run (14 runs sharing one server)

| Run | DuRecDial | TopDial |
|---|---|---|
| DiffTOD | 61.5 min | 71.5 min |
| CARP-R V0 / V1 / V8 | 70 / 61 / 58 min | 75 / 74 / 73 min |
| CARP-R dev-200 V0 | – | 72 min |
| CARP-Full V0 / V1 / V8 | 118 / 111 / 112 min | 121 / 116 min / – |
| **Whole batch** | **2 h 0.5 min** (14:18 → 16:18:43) | |

## Server during the batch (10 s log samples)

| | median | p90 | max |
|---|---|---|---|
| prompt tokens/s | 8.1k | 9.9k | 15.5k |
| generated tokens/s | 247 | 289 | 412 |
| running requests | 183 | 193 | 221 |
| waiting requests | 38 | 133 | 142 |
| KV cache use | 94% | 97% | 99.7% |

The KV cache, not `--max-num-seqs`, is the binding limit: running requests never reached 256.

## Comparison

| Setup | Throughput or time |
|---|---|
| Batch-invariant, 8192/64, 2 concurrent CARP-R dev runs (`bic_check`) | 32.7 min per run, median 2.9k prompt tok/s |
| Batch-invariant, 32768/256, 14 concurrent runs (this batch) | median 8.1k prompt tok/s, about 2.8× the old aggregate throughput |
| Stock server on GPU0, 4 concurrent runs (`test200.md`) | DiffTOD 2.6–3.1 min, CARP-R 5–6 min, CARP-Full 11–11.5 min per run |
| Stock server on GPU0, 2 concurrent CARP-R dev runs | median 33.6k prompt tok/s |

Under batch invariance the GDN layers prefill with a recurrent kernel, sequentially over tokens. Long CARP
prompts therefore cost much more than under stock kernels.

A peer benchmark measured a synthetic deep queue on the same GPU (256 clients, ~990-token prompts):

| Server | req/s |
|---|---|
| Stock | 20.9 |
| Batch-invariant 32768/256 | 12.7 |
| Batch-invariant, default 8192/64 | 7.7 |

A batch-invariant server on GPU0 at util 0.85 would have about 2.7× the KV cache. A second replica would
spread the load further. Both need the stock GPU0 server (Slurm step 61554.142) stopped first.

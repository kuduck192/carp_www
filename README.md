# CARP

Coverage-Aware Reachability Planning for target-driven conversational recommendation.

The interactive evaluation harness, prompts, graph pipeline, and planners are ported from the legacy
research code with three changes: a learned MRN quasimetric (Bellman + hinge objective over frozen
Qwen3-Embedding-8B states), self-hosted vLLM Qwen3.5-9B for every LLM role, and broader baselines.

## Layout

- `src/carp/harness/` – dialogue loop, user simulator, moderator, prompts (byte-identical to the legacy harness).
- `src/carp/agents/` – assistant adapters: `difftod`, `carp_r` (retrieved guidance only), `carp_full`.
- `src/carp/llm/` – OpenAI-compatible vLLM client.
- `src/carp/reach/`, `src/carp/graph/` – reachability head, planning graphs, node/path annotation.
- `data/eval/` – fixed evaluation sets: 200 scenarios per dataset (`random.Random(2911)`), and 200 TopDial
  dev scenarios with unseen targets for threshold selection. `data/difftod/` – SEDD plans for the test sets.
- `scripts/h100/` – Slurm helpers (`serve.sh` starts both vLLM servers, `run.sh` runs a CLI step).

## Running on the H100 allocation

```bash
cp scripts/h100/env.example.sh scripts/h100/env.sh   # fill in paths
nohup srun --jobid=$CARP_JOB_ID --overlap --ntasks=1 --cpus-per-task=16 \
  --gres=gpu:nvidia_h100_80gb_hbm3:2 bash scripts/h100/serve.sh > serve.out 2>&1 &
bash scripts/h100/run.sh eval --assistant-adapter difftod \
  --dataset-path data/eval/topdial_test200_seed2911.jsonl \
  --difftod-generation-path data/difftod/topdial_sedd_test200.jsonl \
  --output-dir artifacts/runs/topdial/difftod --max-output-tokens 3072 \
  --max-retries 1 --retry-backoff-seconds 5 --num-workers 16 --resume
```

## Tests

```bash
pytest -q
```

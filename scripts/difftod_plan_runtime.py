"""Wall-clock time of DiffTOD's plan generation per dialogue (the offline SEDD step), for the runtime table.

Mirrors run_sample_topdial.py: per scenario, one SEDD sample (batch 1, sequence length 1024, 1024 analytic
predictor-corrector steps) for each of its semantic-guidance sentences, with the user profile and the sentence
projected into the sequence. The model is the TopDial run's SEDD-medium architecture (its Hydra config) with random
weights: the sampler runs a fixed number of steps, so its time does not depend on the weight values.

    python plan_runtime.py --run RUN_DIR --scenarios scenarios.jsonl --guidance guidance.jsonl --out OUT.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
import graph_lib  # noqa: E402
import noise_lib  # noqa: E402
import sampling  # noqa: E402
from model import SEDD  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from transformers import GPT2TokenizerFast  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--guidance", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--sequence-length", type=int, default=1024)
    args = parser.parse_args()

    device = torch.device("cuda")
    cfg = OmegaConf.load(args.run / ".hydra" / "config.yaml")
    graph = graph_lib.get_graph(cfg, device)
    noise = noise_lib.get_noise(cfg).to(device)
    model = SEDD(cfg).to(device)
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    guidance = {d["id"]: d["target_semantic_guidance"] for d in map(json.loads, args.guidance.open())}

    def sample(user_profile, sentence):
        sentence_ids = tokenizer("system: " + sentence)["input_ids"]
        profile_ids = tokenizer(user_profile)["input_ids"]
        locs = np.concatenate((np.arange(len(profile_ids)), np.arange(192, 192 + len(sentence_ids)) + len(profile_ids)))
        ids = torch.tensor(profile_ids + sentence_ids, device=device)[None]

        def proj_fun(x):
            x[:, locs] = ids
            return x

        sampling_fn = sampling.get_pc_sampler(graph, noise, (1, args.sequence_length), "analytic", args.steps,
                                              device=device, proj_fun=proj_fun)
        return tokenizer.batch_decode(proj_fun(sampling_fn(model)))

    scenarios = [json.loads(line) for line in args.scenarios.open()]
    profile = lambda s: "user profile: " + "".join("%s: %s\t" % (k, v) for k, v in s["user_profile"].items())  # noqa: E731
    sample(profile(scenarios[0]), guidance[scenarios[0]["id"]][0])  # warm-up, not timed
    torch.cuda.synchronize()
    per_dialogue = {}
    for scenario in scenarios:
        start = time.perf_counter()
        for sentence in guidance[scenario["id"]]:
            sample(profile(scenario), sentence)
        torch.cuda.synchronize()
        per_dialogue[scenario["id"]] = time.perf_counter() - start
        print(scenario["id"], f"{per_dialogue[scenario['id']]:.1f}s for {len(guidance[scenario['id']])} plans", flush=True)
    result = {"gpu": torch.cuda.get_device_name(0), "steps": args.steps, "sequence_length": args.sequence_length,
              "plans_per_dialogue": {k: len(guidance[k]) for k in per_dialogue}, "seconds_per_dialogue": per_dialogue,
              "mean_seconds_per_dialogue": sum(per_dialogue.values()) / len(per_dialogue)}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

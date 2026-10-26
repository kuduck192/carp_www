"""Failure-signal ablation (paper Figure 4): how well each retrieval representation predicts dialogue failure.

All representations score the same online states (the frozen CARP-R trace, from scripts/failure_signal_extract.py)
against the same guidance-backed bank of the target's domain graph; only the representation changes. Per dialogue:
- max_distance: the largest top-1 distance over its states;
- off_map_count: how many states exceed the off-map threshold. CARP uses H_cover. Every other representation uses
  the quantile of its own state distances that gives the same off-map rate.
Each evaluated method's failures are the positive labels. A representation keeps whichever score has the higher mean
AUPRC over methods. The figure shows per-method AUPRC, its mean, and a 95% bootstrap CI over methods.

    python scripts/failure_signal.py --states EXTRACT.json --run "DiffTOD=RUN/results.jsonl" ... --out-dir DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score

REPRESENTATIONS = {
    "bellman": "CARP Bellman",
    "qwen_cosine": "Qwen3 emb.",
    "tfidf": "TF-IDF",
    "bm25": "BM25",
    "bge_large": "BGE-large",
    "minilm": "MiniLM",
}
ST_MODELS = {"bge_large": "BAAI/bge-large-en-v1.5", "minilm": "sentence-transformers/all-MiniLM-L6-v2"}
SCORES = ("max_distance", "off_map_count")


def by_domain_min(query_vectors, bank_vectors, query_domains, bank_domains, similarity) -> np.ndarray:
    """Top-1 distance of every query against the bank rows of its own domain; `similarity` maps (Q, B) -> sims."""
    out = np.full(len(query_domains), np.nan)
    for domain in sorted(set(query_domains)):
        q = np.flatnonzero(np.asarray(query_domains) == domain)
        b = np.flatnonzero(np.asarray(bank_domains) == domain)
        out[q] = similarity(query_vectors[q], bank_vectors[b])
    return out


def lexical_distances(states, bank_texts, bank_domains, kind: str) -> np.ndarray:
    query_texts, query_domains = [s["text"] for s in states], [s["domain"] for s in states]
    if kind == "tfidf":
        vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.98,
                                     max_features=120_000, norm="l2")
        bank, query = vectorizer.fit_transform(bank_texts), vectorizer.transform(query_texts)
        return by_domain_min(query, bank, query_domains, bank_domains,
                             lambda q, b: 1.0 - np.asarray((q @ b.T).max(axis=1).toarray()).ravel())
    # BM25 (k1 1.5, b 0.75) over the bank, query terms counted once; distance = 1 / (1 + top-1 score).
    vectorizer = CountVectorizer(lowercase=True, stop_words="english", min_df=2, max_features=120_000)
    counts = vectorizer.fit_transform(bank_texts).astype(np.float32).tocsr()
    doc_freq = np.diff(counts.tocsc().indptr).astype(np.float32)
    idf = np.log((counts.shape[0] - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
    doc_len = np.asarray(counts.sum(axis=1)).ravel()
    rows = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
    weights = counts.copy()
    weights.data = weights.data * 2.5 / (weights.data + 1.5 * (0.25 + 0.75 * doc_len[rows] / doc_len.mean()))
    weights = weights.multiply(idf).tocsr()
    query = vectorizer.transform(query_texts).astype(np.float32).tocsr()
    query.data[:] = 1.0
    return by_domain_min(query, weights, query_domains, bank_domains,
                         lambda q, b: 1.0 / (1.0 + np.asarray((q @ b.T).max(axis=1).toarray()).ravel()))


def dense_distances(states, bank_texts, bank_domains, model_name: str, bank_cache: Path, query_cache: Path) -> np.ndarray:
    """Cosine top-1 distance under a sentence-transformers model; the bank and query embeddings are cached."""
    model = None

    def encode(texts, cache: Path) -> np.ndarray:
        nonlocal model
        if cache.exists():
            return np.load(cache)
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device="cuda" if _cuda() else "cpu")
            if _cuda():
                model.half()
        vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        np.save(cache, vectors)
        return vectors

    bank = encode(bank_texts, bank_cache)
    query = encode([s["text"] for s in states], query_cache)
    return by_domain_min(query, bank, [s["domain"] for s in states], bank_domains,
                         lambda q, b: 1.0 - (q @ b.T).max(axis=1))


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()


def dialogue_scores(states, distances, threshold, scenario_ids) -> dict[str, np.ndarray]:
    """max_distance and off_map_count per scenario; dialogues that ended at the greeting have no states and score 0."""
    worst = {sid: 0.0 for sid in scenario_ids}
    count = {sid: 0 for sid in scenario_ids}
    for state, distance in zip(states, distances, strict=True):
        worst[state["scenario_id"]] = max(worst[state["scenario_id"]], float(distance))
        count[state["scenario_id"]] += int(distance > threshold)
    return {"max_distance": np.array([worst[s] for s in scenario_ids]),
            "off_map_count": np.array([count[s] for s in scenario_ids], dtype=float)}


def analyse(states_path: Path, runs: dict[str, Path], out_dir: Path, *, seed: int = 2911, resamples: int = 5000) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(states_path.read_text(encoding="utf-8"))
    states, h_cover = data["states"], float(data["h_cover"])
    bank_texts = [t for bank in data["banks"].values() for t in bank["texts"]]
    bank_domains = [d for d, bank in data["banks"].items() for _ in bank["texts"]]
    labels = {}
    for method, path in runs.items():
        rows = {r["scenario_id"]: r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())}
        labels[method] = rows
    scenario_ids = sorted(next(iter(labels.values())))
    for method, rows in labels.items():
        if sorted(rows) != scenario_ids:
            raise ValueError(f"{method} does not cover the same scenarios")

    distances = {"bellman": np.array([s["bellman_logged"] for s in states]),
                 "qwen_cosine": np.array([s["qwen_cosine"] for s in states]),
                 "tfidf": lexical_distances(states, bank_texts, bank_domains, "tfidf"),
                 "bm25": lexical_distances(states, bank_texts, bank_domains, "bm25")}
    for key, model_name in ST_MODELS.items():
        # The bank is shared by every trace of the same graphs, so its embeddings are cached one level up.
        distances[key] = dense_distances(states, bank_texts, bank_domains, model_name,
                                         out_dir.parent / f"bank_{key}.npy", out_dir / f"query_{key}.npy")
    off_rate = float(np.mean(distances["bellman"] > h_cover))

    rng = np.random.default_rng(seed)
    methods = list(runs)
    result = {"off_map_rate": off_rate, "num_states": len(states), "methods": methods, "representations": {}}
    for key, values in distances.items():
        threshold = h_cover if key == "bellman" else float(np.quantile(values, 1.0 - off_rate))
        scores = dialogue_scores(states, values, threshold, scenario_ids)
        first = {s["scenario_id"]: v for s, v in zip(states, values, strict=True) if s["turn"] == 0}
        scores["first_state_distance"] = np.array([first.get(sid, 0.0) for sid in scenario_ids])
        per_score = {}
        for score_name, score in scores.items():
            per_method = {}
            for method in methods:
                failure = np.array([0 if labels[method][sid]["success"] else 1 for sid in scenario_ids])
                per_method[method] = {"auprc": float(average_precision_score(failure, score)),
                                      "auroc": float(roc_auc_score(failure, score)),
                                      "failure_rate": float(failure.mean())}
            per_score[score_name] = per_method
        best = max(SCORES, key=lambda name: np.mean([m["auprc"] for m in per_score[name].values()]))
        auprc = np.array([per_score[best][m]["auprc"] for m in methods])
        boot = auprc[rng.integers(0, len(auprc), size=(resamples, len(auprc)))].mean(axis=1)
        result["representations"][key] = {
            "label": REPRESENTATIONS[key], "threshold": threshold, "best_score": best,
            "mean_auprc": float(auprc.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "scores": per_score,
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "failure_signal.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


PLOT_FONT = {"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
             "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 9}


def representation_order(results: list[dict], ours: str = "bellman") -> list[str]:
    """`ours` first, then the other representations by their mean AUPRC averaged over `results`."""
    keys = list(results[0]["representations"])
    return sorted(keys, key=lambda k: (k != ours, -np.mean([r["representations"][k]["mean_auprc"] for r in results])))


def draw_panel(ax, result: dict, order: list[str], ours: str = "bellman") -> None:
    """One dot-and-CI panel: per-method AUPRC as grey dots, the mean with its 95% CI on top, one row per representation."""
    import matplotlib

    reps = [(key, result["representations"][key]) for key in order]
    points = [m["auprc"] for _, r in reps for m in r["scores"][r["best_score"]].values()]
    lo, hi = min(points + [r["ci95"][0] for _, r in reps]), max(points + [r["ci95"][1] for _, r in reps])
    pad = 0.05 * (hi - lo)
    rng = np.random.default_rng(0)
    for row, (key, rep) in enumerate(reps):
        y = len(reps) - 1 - row
        if row % 2 == 1:
            ax.axhspan(y - 0.5, y + 0.5, color="#f6f8fa", zorder=0, lw=0)
        values = [m["auprc"] for m in rep["scores"][rep["best_score"]].values()]
        ax.scatter(values, y + rng.uniform(-0.12, 0.12, len(values)), s=14, color="#b8bec7", zorder=2, lw=0)
        is_ours = key == ours
        ax.errorbar(rep["mean_auprc"], y, xerr=[[rep["mean_auprc"] - rep["ci95"][0]], [rep["ci95"][1] - rep["mean_auprc"]]],
                    fmt="none", ecolor="#7a2e00" if is_ours else "#111827", elinewidth=1.4 if is_ours else 1.0,
                    capsize=2.5, capthick=1.4 if is_ours else 1.0, zorder=3)
        ax.scatter(rep["mean_auprc"], y, marker="D", s=30, color="#d55e00" if is_ours else "#0072b2",
                   edgecolor="white", lw=0.6, zorder=4)
        ax.text(1.02, y, f"{rep['mean_auprc']:.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5)
    ax.set_yticks(range(len(reps)), [rep["label"] for _, rep in reversed(reps)])
    for tick in ax.get_yticklabels():
        if tick.get_text() == result["representations"][ours]["label"]:
            tick.set_fontweight("bold")
    ax.set_xlim(lo - pad, hi + pad)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    ax.set_ylim(-0.5, len(reps) - 0.5)
    ax.xaxis.grid(True, color="#e5e7eb", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("AUPRC for failure prediction (↑)")
    ax.text(1.02, len(reps) - 0.35, "Avg.", transform=ax.get_yaxis_transform(), fontsize=8.5, color="#374151")


def legend_handles() -> list:
    from matplotlib.lines import Line2D

    return [Line2D([], [], marker="o", ls="", color="#b8bec7", ms=4, label="per-method"),
            Line2D([], [], marker="D", color="#0072b2", mec="white", ms=5, lw=1.0, label="mean ± 95% CI"),
            Line2D([], [], marker="D", color="#d55e00", mec="white", ms=5, lw=0, label="CARP Bellman (ours)")]


def plot(result: dict, out: Path, ours: str = "bellman") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(PLOT_FONT)
    fig, ax = plt.subplots(figsize=(3.1, 2.25))
    draw_panel(ax, result, representation_order([result], ours), ours)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=3, frameon=False, fontsize=7.5, handletextpad=0.3,
               columnspacing=0.8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 0.93, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="<method>=<results.jsonl>; repeat per method.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--figure", type=Path, default=None, help="Output stem for the figure (.pdf and .png).")
    args = parser.parse_args()
    runs = {label: Path(path) for label, path in (item.split("=", 1) for item in args.run)}
    result = analyse(args.states, runs, args.out_dir)
    for _, rep in sorted(result["representations"].items(), key=lambda kv: -kv[1]["mean_auprc"]):
        per = rep["scores"][rep["best_score"]]
        print(f"{rep['label']:13s} {rep['best_score']:13s} mean AUPRC {rep['mean_auprc']:.3f} "
              f"CI [{rep['ci95'][0]:.3f}, {rep['ci95'][1]:.3f}] | "
              + "  ".join(f"{m} {v['auprc']:.3f}/{v['auroc']:.3f}" for m, v in per.items()))
    if args.figure is not None:
        plot(result, args.figure)


if __name__ == "__main__":
    main()

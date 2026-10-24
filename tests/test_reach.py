"""MRN head invariants and the Bellman/hinge training objective."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from carp.reach.head import HeadConfig, MRNHead  # noqa: E402
from carp.reach.train import (  # noqa: E402
    TrainConfig,
    TrajectoryData,
    bellman_targets,
    coverage_diagnostics,
    ema_update,
    failed_terminal_pairs,
    sample_goals,
    terminal_label,
    train_head,
    truncation_length,
)


def make_head(seed=0):
    torch.manual_seed(seed)
    return MRNHead(HeadConfig(input_dim=12, hidden_dim=24, latent_dim=6)).eval()


def test_quasimetric_invariants():
    head = make_head()
    z = torch.randn(40, 12)
    enc = head.encode(z)
    d = head.pairwise_encoded(enc, enc)
    assert torch.all(d >= 0)
    assert torch.allclose(torch.diagonal(d), torch.zeros(40), atol=1e-6)
    # Triangle inequality d(a, c) <= d(a, b) + d(b, c) for all triples.
    assert torch.all(d[:, None, :] <= d[:, :, None] + d[None, :, :] + 1e-5)
    # The residual term makes the distance asymmetric in general.
    assert not torch.allclose(d, d.T)


def test_pairwise_matches_elementwise():
    head = make_head(1)
    a, b = head.encode(torch.randn(7, 12)), head.encode(torch.randn(5, 12))
    full = head.pairwise_encoded(a, b, max_elements=13)  # force several blocks
    direct = head.distance_encoded(a[:, None, :], b[None, :, :])
    assert torch.allclose(full, direct, atol=1e-6)


def test_checkpoint_roundtrip(tmp_path):
    head = make_head(2)
    path = tmp_path / "head.pt"
    torch.save({"head": head.checkpoint()}, path)
    from carp.reach.head import load_head

    loaded = load_head(path)
    z = torch.randn(3, 12)
    assert torch.allclose(head(z, z.flip(0)), loaded(z, z.flip(0)))


def chain_data(num_dialogues=6, length=5, dim=12, seed=0):
    rng = np.random.default_rng(seed)
    rows, starts, lengths = [], [], []
    for d in range(num_dialogues):
        starts.append(d * length)
        lengths.append(length)
        rows.append(rng.normal(size=(length, dim)))
    states = torch.from_numpy(np.concatenate(rows).astype(np.float32))
    labels = ["success" if d % 2 else "failure" for d in range(num_dialogues)]
    return TrajectoryData(states, np.array(starts), np.array(lengths), labels, [str(d) for d in range(num_dialogues)])


def test_bellman_target_cases():
    data = chain_data()
    head = make_head()
    config = TrainConfig(c_step=1.0, gamma=0.9)
    batch = {
        "source": np.array([0, 0, 0]),
        "next": np.array([1, 1, 1]),
        "goal": np.array([0, 1, 3]),
        "is_current": np.array([True, False, False]),
        "is_random": np.array([False, False, False]),
        "next_is_goal": np.array([False, True, False]),
    }
    y = bellman_targets(head, data.states, batch, config)
    bootstrap = head(data.states[1:2], data.states[3:4]).item()
    assert y[0].item() == 0.0  # goal is the current state
    assert y[1].item() == pytest.approx(1.0)  # one-step predecessor
    assert y[2].item() == pytest.approx(1.0 + 0.9 * bootstrap, rel=1e-5)


def test_goal_sampling_sources():
    data = chain_data()
    transitions = data.transitions()
    batch = sample_goals(data, np.repeat(transitions, 50, axis=0), np.random.default_rng(0), TrainConfig())
    owner = np.searchsorted(data.starts, batch["goal"], side="right") - 1
    source_owner = np.searchsorted(data.starts, batch["source"], side="right") - 1
    assert np.all(owner[batch["is_random"]] != source_owner[batch["is_random"]])
    future = ~batch["is_random"] & ~batch["is_current"]
    assert np.all(batch["goal"][future] > batch["source"][future])
    assert np.all(owner[future] == source_owner[future])
    assert np.all(batch["goal"][batch["is_current"]] == batch["source"][batch["is_current"]])


def test_failed_terminal_pairs_use_terminal_states():
    data = chain_data()
    src, goal = failed_terminal_pairs(data, np.random.default_rng(0), 20)
    terminals = set((data.starts + data.lengths - 1).tolist())
    assert set(src.tolist()) <= terminals and set(goal.tolist()) <= terminals


def test_labels_and_truncation():
    assert terminal_label({"label": {"terminal_state": "yes", "accepted_target_item": "yes"}}) == "success"
    assert terminal_label({"label": {"terminal_state": "no", "accepted_target_item": "no"}}) == "failure"
    assert terminal_label({"label": {"terminal_state": "yes", "accepted_target_item": "uncertain"}}) is None
    dialogue = {"states": [{}, {"accepted_target_item": "no"}, {"accepted_target_item": "yes"}, {}]}
    assert truncation_length(dialogue) == 3


def test_ema_update_moves_toward_online():
    online, target = make_head(0), make_head(1)
    before = [p.clone() for p in target.parameters()]
    ema_update(target, online, 0.5)
    for b, t, o in zip(before, target.parameters(), online.parameters(), strict=True):
        assert torch.allclose(t, 0.5 * b + 0.5 * o)
        assert t.dtype == torch.float32


def test_training_learns_step_scale(tmp_path):
    rng = np.random.default_rng(0)
    corpus, rows = [], []
    for d in range(30):
        base = rng.normal(size=12) * 0.2
        states = []
        for t in range(5):
            states.append({"t": t, "text": f"d{d} t{t}"})
            rows.append(base + np.eye(12)[t] * 2.0)
        label = {"terminal_state": "yes", "accepted_target_item": "yes" if d % 3 else "no"}
        corpus.append({"dialogue_id": str(d), "label": label, "T": 4, "states": states})
    matrix = np.asarray(rows, dtype=np.float32)
    config = TrainConfig(epochs=60, eval_every=60, batch_size=64, hidden_dim=32, latent_dim=8, lr=3e-3)
    summary = train_head([(corpus, matrix)], config, out_dir=tmp_path, device=torch.device("cpu"))
    best = summary["best"]
    assert 0.5 < best["one_step_median"] < 1.5
    assert best["spearman_distance_gap"] > 0.5
    assert (tmp_path / "head.pt").exists()


def test_coverage_diagnostics_distinguishes_near_and_far_banks():
    head = make_head()
    queries = chain_data(seed=1)
    near = TrajectoryData(queries.states + 1e-4, queries.starts, queries.lengths, queries.labels, queries.dialogue_ids)
    far = TrajectoryData(queries.states * 50.0, queries.starts, queries.lengths, queries.labels, queries.dialogue_ids)
    close = coverage_diagnostics(head, near, queries, max_queries=20)
    distant = coverage_diagnostics(head, far, queries, max_queries=20)
    assert close["d1_median"] < 1e-2 and close["d1_le_one_step"] == 1.0
    assert distant["d1_median"] > close["d1_median"]
    assert 0.0 <= distant["d1_le_one_step"] <= distant["d1_le_1.5_one_step"] <= 1.0

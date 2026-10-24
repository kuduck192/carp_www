"""Development-set selection of H_cover and the result tables."""

import json

from carp.report import collect_runs, render_report, select_h_cover


def write_run(run_dir, *, h_cover, success, ood_flags, domain="movie"):
    run_dir.mkdir(parents=True)
    results = [
        {"scenario_id": f"s{i}", "success": ok, "turns": 3 if ok else 10, "assistant_meta": {"is_ood": flags}}
        for i, (ok, flags) in enumerate(zip(success, ood_flags, strict=True))
    ]
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    num_success = sum(success)
    summary = {
        "num_scenarios": len(success),
        "num_success": num_success,
        "success_rate": num_success / len(success),
        "average_turns": sum(r["turns"] for r in results) / len(results),
        "error_count": 0,
        "per_domain": {
            domain: {"num_scenarios": len(success), "num_success": num_success,
                     "success_rate": num_success / len(success), "average_turns": 5.0}
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps({"carp_h_cover": h_cover}), encoding="utf-8")
    return run_dir


def test_select_h_cover_prefers_sr_then_lower_ood(tmp_path):
    runs = [
        write_run(tmp_path / "a", h_cover=0.5, success=[True, False], ood_flags=[[True, True], [True]]),
        write_run(tmp_path / "b", h_cover=1.0, success=[True, False], ood_flags=[[False, True], [False]]),
        write_run(tmp_path / "c", h_cover=1.5, success=[False, False], ood_flags=[[False], [False]]),
    ]
    best, candidates = select_h_cover(runs)
    assert best["h_cover"] == 1.0
    assert [c["ood_turn_rate"] for c in candidates] == [1.0, 1 / 3, 0.0]


def test_report_tables(tmp_path):
    write_run(tmp_path / "topdial" / "carp_full", h_cover=1.0, success=[True, False], ood_flags=[[True], [False]])
    markdown, payload = render_report(collect_runs(tmp_path), repo_root=tmp_path, title="t")
    assert "| carp_full | 0.500 (1/2) | 6.500 |" in markdown
    assert payload["topdial"]["carp_full"]["ood_turn_rate"] == 0.5


def test_target_named_sr(tmp_path):
    from carp.report import target_named

    def result(target, text, domain="movie", success=True):
        return {"target_item": target, "domain": domain, "success": success,
                "transcript": [{"role": "assistant", "text": text}, {"role": "user", "text": "Sure, I'd love that!"}]}

    assert target_named(result("The Secret Life of Pets", "Have you seen *The Secret Life of Pets*?"))
    assert target_named(result("The Secret Life of Pets", "Secret Life is a gem."))
    assert target_named(result("Zhongtian Food Sichuan Cuisine(Normal University store)", "Try Zhongtian tonight!", "poi"))
    assert not target_named(result("Mr.Fish Roasted", "Craving warm marinated fish tonight?", "poi"))

    run_dir = tmp_path / "topdial" / "carp_r"
    run_dir.mkdir(parents=True)
    rows = [result("Brother", "Watch *Brother* tonight?"), result("Brother", "How about a family drama?")]
    (run_dir / "results.jsonl").write_text("".join(json.dumps({**r, "scenario_id": f"s{i}", "turns": 1}) + "\n"
                                                   for i, r in enumerate(rows)), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(
        {"num_scenarios": 2, "num_success": 2, "success_rate": 1.0, "average_turns": 1.0}), encoding="utf-8")
    markdown, payload = render_report(collect_runs(tmp_path), repo_root=tmp_path, title="t")
    assert "| carp_r | 0.500 (1/2) |" in markdown
    assert payload["topdial"]["carp_r"]["target_named_success_rate"] == 0.5

# CARP-R prompt versions on dev-200 (TopDial and DuRecDial)

CARP-R, shared H_cover = 1.0 x H_step, stock vLLM server (not batch-invariant), 0 errors. Where two runs exist,
the numbers are their means; the legacy baseline averages 5 TopDial and 2 DuRecDial runs.

> Single-run noise is about 2.5 SR points (stock vLLM is not deterministic under batching), so differences of a
> few points between versions with one run each are not meaningful.

- **Target-named SR**: the 9B moderator also answers yes when the user agrees to some other item (a dish,
  another song). This column keeps only successes whose dialogue names the target.
- **Greeting pitches**: dialogues whose greeting already names the target.
- **First pitch accepted**: target-named successes reached at the first turn that names the target and can
  count. On DuRecDial the first turn never counts.
- **Recovery**: share of dialogues whose first eligible pitch failed that still end in a target-named success.

Flags:
- `--carp-opening open`: the greeting gets an opening move, an open preference question with no target yet.
- `--carp-base-prompt lean`: drops the validate-then-reframe and now/tonight/this-weekend lines on every turn.
- `--carp-base-prompt staged`: drops those lines only until the target is first pitched.
- `--carp-knowledge-bridge`: lists scenario-knowledge facts that link the target to something the user likes,
  until the first pitch.

| Version | Prompt flags | Runs | TopDial SR | TopDial target-named SR | DuRecDial SR | DuRecDial target-named SR | Greeting pitches (T / D) | First pitch accepted (T / D) | Recovery after a failed first pitch (T / D) |
|---|---|---|---|---|---|---|---|---|---|
| base | legacy prompts | 5 / 2 | 0.493 | 0.403 | 0.677 | 0.627 | 42 / 50 | 44 / 68 | 0.26 / 0.55 |
| V1 | --carp-opening open | 2 / 2 | 0.565 | 0.555 | 0.698 | 0.682 | 0 / 4 | 66 / 93 | 0.34 / 0.42 |
| V2 | open + --carp-base-prompt lean | 1 / 1 | 0.530 | 0.500 | 0.715 | 0.675 | 0 / 4 | 64 / 87 | 0.28 / 0.47 |
| V3 | open + lean + bridge on every turn* | 1 / 1 | 0.470 | 0.440 | 0.630 | 0.595 | 0 / 3 | 56 / 84 | 0.23 / 0.33 |
| V4 | open + --carp-base-prompt harness + bridge | 1 / 1 | 0.530 | 0.495 | 0.725 | 0.685 | 0 / 3 | 56 / 98 | 0.31 / 0.41 |
| V5 | open + lean + bridge, --carp-h-cover 0 (no retrieval) | 1 / 1 | 0.465 | 0.440 | 0.660 | 0.630 | 0 / 4 | 56 / 99 | 0.23 / 0.28 |
| V6 | open + --carp-base-prompt staged + bridge | 2 / 2 | 0.483 | 0.455 | 0.720 | 0.690 | 0 / 4 | 54 / 86 | 0.26 / 0.48 |
| V7 | open + lean + bridge | 1 / 1 | 0.480 | 0.440 | 0.655 | 0.630 | 0 / 3 | 55 / 85 | 0.24 / 0.37 |
| V8 | open + staged | 2 / 2 | 0.540 | 0.508 | 0.725 | 0.677 | 0 / 3 | 66 / 84 | 0.28 / 0.49 |
| V9 | open + bridge (legacy style) | 1 / 1 | 0.525 | 0.510 | 0.680 | 0.665 | 0 / 4 | 61 / 84 | 0.30 / 0.43 |

\* V3 ran before the bridge was limited to the turns before the first pitch.

## Reading

- **The opening move (V1) is the largest single lever.** It removes greeting pitches (42 to 0 on TopDial), most
  greeting-time moderator false positives, and raises first-pitch acceptance on both datasets.
- **Lean style helps the first pitch but hurts recovery** (V2/V3/V5/V7).
  - Without the reframe and call-to-action lines, the assistant repeats the same pitch after a rejection.
  - With the bridge shown on every turn (V3), recovery on DuRecDial fell from 0.55 to 0.33.
  - The staged style (V6/V8) restores recovery.
- **The two datasets want different first pitches.**
  - TopDial users accept the legacy, more direct first pitch (V1 > V8).
  - DuRecDial's selective users prefer the soft first pitch of the staged style (V8 and V6 > V1 on raw SR).
- **Retrieval guidance adds nothing measurable on top of these prompts.** V5 (no retrieval) and V7 (same prompt
  with retrieval) agree within noise: paired 39-36 on TopDial and 32-33 on DuRecDial.

Picked on dev before the test runs:
- One configuration for both datasets: **V1**, the highest mean target-named SR.
- Per dataset: **V1** for TopDial and **V8** for DuRecDial.

# Screenshots

Terminal evidence for the README and the demo video. Nothing here is generated
by a script: these are captures of real runs on the team's WSL2 + Docker Desktop
machine.

| File | What it shows |
|---|---|
| `cluster-up.png` | `docker compose up -d --build` then `docker compose ps`: three containers, all `Up (healthy)` |
| `dns-by-name.png` | `docker compose exec node0 ssh node1 hostname` answering `node1` — the name resolved through Docker's embedded DNS on the `clusternet` bridge |
| `serial-baseline.png` | the serial baseline (Quick start, step 4): `ACCURACY_FINAL=` and `TIME_TRAIN_SECONDS=` for the 24-epoch run |
| `distributed-run.png` | the MPI run (Quick start, step 5): per-round `server round N: selected=[...] group size=...` lines |
| `split-skips.png` | the same run: `rank N round M: not selected - skipped`, a client sitting a round out with no collective |
| `correctness-pass.png` | `python3 tests/test_correctness.py` ending in `RESULT: PASS` |

The extension chart is generated, not captured, and lives one level up:
`docs/extension_noniid.png`, drawn by `benchmarks/plot_extension.py` from
`benchmarks/extension_results.csv`.

Screenshot, do not retype: a pasted table proves nothing. On Windows use
`Win+Shift+S`; on macOS `Cmd+Shift+4`.

Keep them small (under ~300 KB each) so the repo stays cloneable.

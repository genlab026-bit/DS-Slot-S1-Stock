"""Run part of one every-origin (cadence) series, so that several machines can share it.

    python tools/cadence_worker.py AAPL primary patchtst 2 0          # h = 1, chunks 0, 2, 4, ...
    python tools/cadence_worker.py AAPL primary patchtst 2 1          # h = 1, chunks 1, 3, 5, ...
    python tools/cadence_worker.py AAPL primary patchtst 1 0 rev      # all chunks, last first
    python tools/cadence_worker.py NVDA primary lstm 1 0 fwd 5        # horizon 5

Each chunk of 50 origins is computed exactly as in Runner.run_cadence (same
tuned configuration, same seed, same training rule) and saved to the same part
file. A chunk whose part file already exists is skipped. Once every part
exists, the next `python -m src.runner cadence` call assembles the series.
Logs go to results/logs/cadence_worker_<kind>.log.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.runner import Runner  # noqa: E402


def cadence_part_path(P, m, t, window, h, start):
    """Same location as src.runner.cadence_part_path (h = 1 keeps the original names)."""
    d = P["predictions"] / "cadence" / ("parts" if h == 1 else f"parts_h{h}")
    return d / f"{m}__{t}__{window}__{start:04d}.parquet"


t, window, kind = sys.argv[1], sys.argv[2], sys.argv[3]
mod, rem = int(sys.argv[4]), int(sys.argv[5])
order = sys.argv[6] if len(sys.argv) > 6 else "fwd"
h = int(sys.argv[7]) if len(sys.argv) > 7 else 1
chunk = 50

r = Runner(f"cadence_worker_{kind}")
r.log(f"=== cadence worker {kind}/{t}/{window}/h{h}: chunks i with i % {mod} == {rem} ({order})")
sp = r.split(t, window)
hp = json.loads((r.P["optuna"] / f"best_{kind}__{t}__{window}.json").read_text())["params"]
m = f"{kind}_every_origin"
origins = sp.origins(h)
blocks = [(i, s) for i, s in enumerate(range(0, len(origins), chunk)) if i % mod == rem]
if order == "rev":  # second worker on a series: start from the end
    blocks = blocks[::-1]
for i, s in blocks:
    sub = origins[s:s + chunk]
    out = cadence_part_path(r.P, m, t, window, h, s)
    out.parent.mkdir(parents=True, exist_ok=True)
    r.job(f"{m}/{t}/{window}/h{h}/{s}", lambda sub=sub, out=out: r._neural(
        sp, kind, hp, h, 1, "cadence", m, out, origins=sub, save_ckpt=False), out)
r.log(f"=== cadence worker {kind}/{t}/{window}/h{h} rem {rem} finished")

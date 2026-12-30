"""Write configs/experiment_config.yaml from src/config.py.   python tools/write_config.py"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

plain = lambda v: {k: plain(x) for k, x in v.items()} if isinstance(v, dict) else [plain(x) for x in v] if isinstance(v, (list, tuple)) else v
d = plain(C.ExperimentConfig().to_dict())
d["constants"] = {k: plain(v) for k, v in vars(C).items() if k.isupper() and k not in ("ROOT", "SEED", "TICKERS")}
(ROOT / "configs" / "experiment_config.yaml").write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf8")

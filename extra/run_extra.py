"""Run every additional analysis from the saved forecasts (no training).

    python -m extra.run_extra
"""
import subprocess
import sys

for m in ("effect_sizes_gate3", "gate3_checks", "power_analysis", "log_return_tests", "additional_baselines",
          "box1_rebuilt_design", "gate_diagram"):
    print(">> python -m extra." + m, flush=True)
    subprocess.run([sys.executable, "-m", f"extra.{m}"], check=True)

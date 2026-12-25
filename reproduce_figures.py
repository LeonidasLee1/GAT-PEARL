"""Rebuild the principal Section 5.2 figures and LaTeX tables from the bundled logs."""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "Draw_paper_figs"
TABLE = "Results_and_analysis/tabulate_47tasks_windows.py"
STEPS = (
    "Results_and_analysis/Draw_overall_smooth.py",
    "Results_and_analysis/Draw_individual_3x3.py",
    TABLE,
)


def main() -> None:
    for index, step in enumerate(STEPS, 1):
        print(f"[{index}/{len(STEPS)}] {step}", flush=True)
        cmd = [sys.executable, "-X", "utf8", SCRIPTS / step]
        if step == TABLE:
            result = subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.PIPE)
            target = ROOT / "paper_figs/Results_and_analysis/47tasks_windows.tex"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(result.stdout)
            print(target)
        else:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

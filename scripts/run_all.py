"""Run the full pipeline (stages 1-4).  ``python scripts/run_all.py --n-jobs 0`` uses all cores."""
import subprocess
import sys
import time
from pathlib import Path

from _common import base_parser

def main():
    ap = base_parser(__doc__)
    args = ap.parse_args()
    here = Path(__file__).parent
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "run_log.txt"
    common = ["--seed", str(args.seed), "--n-jobs", str(args.n_jobs), "--out", str(args.out)] + (["--quick"] if args.quick else [])

    with log_path.open("w", encoding="utf-8") as log_file:
        def emit(line: str):
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()

        t_total = time.time()
        for script in ("01_parameter_recovery.py", "02_model_recovery.py", "03_fit_compare_ppc.py", "04_adaptation_benchmark.py"):
            emit(f"\n{'=' * 80}\n{script}\n{'=' * 80}\n")
            t = time.time()
            proc = subprocess.Popen(
                [sys.executable, "-u", str(here / script), *common],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                emit(line)
            rc = proc.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, proc.args)
            emit(f"[{script} finished in {time.time() - t:.0f}s]\n")
        emit(f"\n[All stages finished in {time.time() - t_total:.1f}s]\n")


if __name__ == "__main__":
    main()

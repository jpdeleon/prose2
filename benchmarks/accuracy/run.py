"""Run a prepared split with installed versions of both releases."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import signal
import subprocess
import pandas as pd


def execute(command, log, cwd, limit):
    """Return the exit status, or "timeout" after stopping the run and its workers."""
    process = subprocess.Popen(
        command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    try:
        return process.wait(limit)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        return "timeout"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split")
    p.add_argument("output", type=Path)
    p.add_argument("--auto", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--limit", type=float, default=1200, help="seconds per reduction")
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    visits = pd.read_csv(here / "visits.csv")
    commands = []
    for v in visits[visits.split == a.split].itertuples():
        folder = (a.output / f"{v.instrument}-{v.date}-{v.band}").resolve()
        if not (folder / "truth.npz").is_file():
            continue
        for release, env in [
            ("3.10.0", "PROSE_BENCH_BASELINE"),
            ("3.11.0", "PROSE_BENCH_CANDIDATE"),
        ]:
            for arm in ("flat", "transit"):
                out = folder / (release + ("-auto" if a.auto else "")) / arm
                out.mkdir(parents=True, exist_ok=True)
                if (out / "status.txt").exists() or any(out.glob("gp-*.npz")):
                    raise FileExistsError(f"use a fresh run directory: {out}")
                commands.append(
                    (
                        out,
                        [
                            os.environ[env],
                            "-I",
                            str(here / "reduce.py"),
                            str(folder),
                            arm,
                            release,
                        ]
                        + (["--auto"] if a.auto else []),
                    )
                )

    def run(job):
        out, cmd = job
        with (out / "cli.log").open("w") as log:
            result = execute(cmd, log, out, a.limit)
        capture_failed = "Del raised" in (out / "cli.log").read_text()
        status = result or int(capture_failed)
        (out / "status.txt").write_text(str(status))
        print(out, status, flush=True)
        return status

    with ThreadPoolExecutor(a.jobs) as pool:
        status = list(pool.map(run, commands))
    raise SystemExit(int(any(status) or not status))

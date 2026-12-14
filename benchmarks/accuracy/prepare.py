import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
from scene import series, write_scene


def prepare(args):
    visit, config = args
    visit = SimpleNamespace(**visit)
    key = f"{visit.instrument}-{visit.date}-{visit.band}"
    dest = config.output / key
    if (dest / "truth.npz").exists():
        raise FileExistsError(f"use a fresh preparation directory: {dest}")
    try:
        rows = series(visit, config.database, config.archive, config.cache)
        write_scene(visit, rows, dest)
        (dest / "qualification.txt").unlink(missing_ok=True)
        print(key, "prepared", flush=True)
    except (ValueError, FileNotFoundError) as error:
        print(key, "unqualified:", error, flush=True)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "qualification.txt").write_text(str(error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare a manifest split of paired FITS fields"
    )
    parser.add_argument("split")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("~/github/research/project/muscat-db/muscat.db").expanduser(),
    )
    parser.add_argument("--archive", type=Path, default=Path("/data"))
    parser.add_argument("--cache", type=Path, default=Path("~/ql/prose").expanduser())
    args = parser.parse_args()
    visits = pd.read_csv(Path(__file__).with_name("visits.csv"))
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                prepare,
                [
                    (v, args)
                    for v in visits[visits.split == args.split].to_dict("records")
                ],
            )
        )

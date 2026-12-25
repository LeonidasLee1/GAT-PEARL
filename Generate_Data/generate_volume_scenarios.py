import argparse
from io import BytesIO
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RN11 = ROOT / "Chengdu_data"
TARGET = 7000
SEED = 4025
HEADER = "id,pickup,deliver,pickup_time,abandon_time"
MINUTES = 480


def areas(root):
    return np.loadtxt(root / "Selected_Areas.csv", delimiter=",", skiprows=1,
                      usecols=0, dtype=str)


def generate(root, target, seed):
    size = len(areas(root))
    src = root / "empiric_od_minute_14_22.csv"
    origin, dest, minute, count = np.loadtxt(
        src, delimiter=",", skiprows=1, dtype=np.int64, unpack=True
    )
    profiles = np.zeros((size * size, MINUTES), dtype=np.int64)
    profiles[origin * size + dest, minute] = count
    p = profiles.sum(axis=1) / profiles.sum()

    quota = target * p
    base = quota.astype(np.int64)
    remainder = target - base.sum()
    base[np.argpartition(base - quota, remainder)[:remainder]] += 1
    rng = np.random.default_rng(seed)
    for _ in range(100):
        n = round(target * rng.uniform(0.95, 1.05))
        allocation = base.copy()
        if n > target:
            allocation += rng.multinomial(n - target, p)
        elif n < target:
            drop = rng.choice(target, size=target - n, replace=False)
            np.add.at(allocation, np.repeat(np.arange(size * size), base)[drop], -1)

        od = np.repeat(np.arange(size * size), allocation)
        times = []
        for pair in np.flatnonzero(allocation):
            curve = profiles[pair]
            bins = rng.multinomial(allocation[pair], curve / curve.sum())
            times.append(np.repeat(np.arange(MINUTES), bins))
        pickup = np.concatenate(times)
        wait = rng.integers(0, 15, size=n, dtype=np.int32)
        rows = np.column_stack((od // size, od % size, pickup,
                                np.minimum(pickup + wait, MINUTES - 1)))
        yield rows[np.argsort(pickup, kind="stable")]


def save(path, header, rows, check):
    stream = BytesIO()
    np.savetxt(stream, rows, fmt="%d", delimiter=",", header=header, comments="",
               newline="\n")
    data = stream.getvalue()
    if check:
        if data != path.read_bytes():
            raise ValueError(f"Byte mismatch: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    folder = RN11 / "Orders_Medium"
    manifest = []
    for i, rows in enumerate(generate(RN11, TARGET, SEED)):
        filename = f"task_{i:03d}_orders.csv"
        manifest.append((i, len(rows)))
        save(folder / filename, HEADER, np.column_stack((np.arange(len(rows)), rows)), args.check)
    save(folder / "manifest.csv", "task_id,n_orders", manifest, args.check)
    print("Verified" if args.check else "Wrote", "100 instances and 1 manifest.")


if __name__ == "__main__":
    main()

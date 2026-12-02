"""Step 0: look at how the downloaded dataset is organised.

Usage:
    python src/inspect_dataset.py data/raw/ISL_CSLRT_Corpus
"""
import argparse
import collections
from pathlib import Path


def print_tree(root: Path, max_depth: int, max_items: int = 6, prefix: str = "", depth: int = 0):
    if depth >= max_depth:
        return
    kids = sorted(root.iterdir(), key=lambda p: p.name)
    dirs = [k for k in kids if k.is_dir()]
    files = [k for k in kids if k.is_file()]
    for d in dirs[:max_items]:
        n = sum(1 for _ in d.iterdir())
        print(f"{prefix}[{d.name}]  ({n} items)")
        print_tree(d, max_depth, max_items, prefix + "    ", depth + 1)
    if len(dirs) > max_items:
        print(f"{prefix}... +{len(dirs) - max_items} more folders")
    for f in files[:max_items]:
        print(f"{prefix}{f.name}")
    if len(files) > max_items:
        print(f"{prefix}... +{len(files) - max_items} more files")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--depth", type=int, default=4)
    a = ap.parse_args()
    root = Path(a.root)
    assert root.exists(), f"{root} does not exist"

    ext = collections.Counter()
    samples = collections.defaultdict(list)
    for p in root.rglob("*"):
        if p.is_file():
            e = p.suffix.lower() or "(none)"
            ext[e] += 1
            if len(samples[e]) < 3:
                samples[e].append(p)

    print("\n=== File counts by extension ===")
    for e, c in ext.most_common():
        print(f"{e:10} {c}")
        for s in samples[e]:
            print(f"      e.g. {s.relative_to(root)}")

    print("\n=== Folder tree (truncated) ===")
    print_tree(root, a.depth)

    print("\n=== CSV files (first 5 lines) ===")
    for c in list(root.rglob("*.csv"))[:5]:
        print(f"\n--- {c.relative_to(root)}")
        try:
            with open(c, encoding="utf-8", errors="replace") as f:
                for _ in range(5):
                    print(f.readline().rstrip())
        except Exception as e:  # noqa: BLE001
            print("could not read:", e)


if __name__ == "__main__":
    main()

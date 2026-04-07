#!/usr/bin/env python3
import os
import shutil
from pathlib import Path

SAME_DIR = Path("/home/hail/chess_pairs_same_4")
DIFF_DIR = Path("/home/hail/chess_pairs_diff_3")
OUT_DIR  = Path("/home/hail/chess_pairs_final")

LEVELS = {
    "begin": {
        "same": SAME_DIR / "begin_noswap",
        "diff": DIFF_DIR / "begin_vs_merged_2",
    },
    "exp": {
        "same": SAME_DIR / "exp_noswap",
        "diff": DIFF_DIR / "exp_vs_merged_2",
    },
    "inter": {
        "same": SAME_DIR / "inter_noswap",
        "diff": DIFF_DIR / "inter_vs_merged_2",
    },
}


def collect_pairs(src: Path) -> list[tuple[Path, Path]]:
    """Return sorted list of (dataA_file, dataB_file) pairs from src directory."""
    dataA = src / "dataA"
    dataB = src / "dataB"
    files = sorted(f.name for f in dataA.iterdir() if f.suffix == ".csv")
    pairs = []
    for fname in files:
        fa = dataA / fname
        fb = dataB / fname
        if not fb.exists():
            print(f"[WARN] missing dataB for {fa}")
            continue
        pairs.append((fa, fb))
    return pairs


def merge_level(level: str, sources: dict) -> None:
    out = OUT_DIR / level
    out_a = out / "dataA"
    out_b = out / "dataB"
    out_a.mkdir(parents=True, exist_ok=True)
    out_b.mkdir(parents=True, exist_ok=True)

    all_pairs: list[tuple[Path, Path]] = []
    for key in ("same", "diff"):
        src = sources[key]
        pairs = collect_pairs(src)
        print(f"  [{level}] {src.name}: {len(pairs)} pairs")
        all_pairs.extend(pairs)

    print(f"  [{level}] total: {len(all_pairs)} pairs → {out}")

    for idx, (fa, fb) in enumerate(all_pairs):
        out_name = f"{idx:06d}.csv"
        shutil.copy2(fa, out_a / out_name)
        shutil.copy2(fb, out_b / out_name)

    print(f"  [{level}] done.")


for level, sources in LEVELS.items():
    print(f"\n=== {level} ===")
    merge_level(level, sources)

print("\nAll done.")

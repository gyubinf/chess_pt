#!/usr/bin/env python3
import csv
import os
import random
import shutil
from pathlib import Path

SEED = 98
BASE_DIR = Path("/media/hail/HDD/HDD")
MIXED_DIR = BASE_DIR / "mixed"

# Each source directory must contain dataA/ and dataB/.
EXPERT_DIR = BASE_DIR / "exp_pairs"
INTERMEDIATE_DIR = BASE_DIR / "inter_pairs"
BEGINNER_DIR = BASE_DIR / "begin_pairs"

MIX_PAIRS = {
    "exp_int_f": [EXPERT_DIR, INTERMEDIATE_DIR],
    "int_beg_f": [INTERMEDIATE_DIR, BEGINNER_DIR],
    "exp_beg_f": [EXPERT_DIR, BEGINNER_DIR],
}


def ensure_output_dirs(base: Path) -> tuple[Path, Path, Path]:
    data_a_dir = base / "dataA"
    data_b_dir = base / "dataB"
    meta_path = base / "pair_meta.csv"
    data_a_dir.mkdir(parents=True, exist_ok=True)
    data_b_dir.mkdir(parents=True, exist_ok=True)
    return data_a_dir, data_b_dir, meta_path


def collect_pair_files(pair_roots: list[Path]) -> list[dict[str, str]]:
    pairs = []
    for root in pair_roots:
        data_a_dir = root / "dataA"
        data_b_dir = root / "dataB"
        if not data_a_dir.is_dir() or not data_b_dir.is_dir():
            raise RuntimeError(f"Missing dataA/dataB under {root}")

        for file_name in sorted(p.name for p in data_a_dir.iterdir() if p.is_file() and p.suffix == ".csv"):
            file_a = data_a_dir / file_name
            file_b = data_b_dir / file_name
            if not file_b.exists():
                print(f"[WARN] missing matching dataB file for {file_a}")
                continue

            pairs.append(
                {
                    "source_root": root.name,
                    "file_name": file_name,
                    "file_a": str(file_a),
                    "file_b": str(file_b),
                }
            )
    return pairs


def write_pair_meta(meta_path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mix_and_copy(pair_roots: list[Path], save_dir: Path) -> None:
    data_a_dir, data_b_dir, meta_path = ensure_output_dirs(save_dir)
    pairs = collect_pair_files(pair_roots)
    rng = random.Random(SEED)
    rng.shuffle(pairs)

    meta_rows = []
    for index, pair in enumerate(pairs):
        out_name = f"{index:06d}.csv"
        swap_ab = (index % 2 == 0)

        src_a = Path(pair["file_a"])
        src_b = Path(pair["file_b"])
        if swap_ab:
            shutil.copy2(src_b, data_a_dir / out_name)
            shutil.copy2(src_a, data_b_dir / out_name)
        else:
            shutil.copy2(src_a, data_a_dir / out_name)
            shutil.copy2(src_b, data_b_dir / out_name)

        meta_rows.append(
            {
                "pair_id": f"{save_dir.name}_{index:06d}",
                "source_root": pair["source_root"],
                "source_file": pair["file_name"],
                "output_file": out_name,
                "swapped_ab": int(swap_ab),
            }
        )

    write_pair_meta(meta_path, meta_rows)
    print(f"[DONE] {save_dir.name}: pairs={len(pairs)} out={save_dir}")


MIXED_DIR.mkdir(parents=True, exist_ok=True)
for name, roots in MIX_PAIRS.items():
    out_dir = MIXED_DIR / name
    print(f"Processing {name}...")
    mix_and_copy(roots, out_dir)

print("done")

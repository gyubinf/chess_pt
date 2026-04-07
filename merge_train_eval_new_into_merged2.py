#!/usr/bin/env python3
"""Build *_vs_merged_2 by copying base files and appending *_new files."""

import argparse
import shutil
from pathlib import Path


MODES = ("exp", "inter", "begin")

DATASET_CONFIG = {
    "train": {
        "base_root": Path("/home/hail/chess_train"),
        "new_root": Path("/home/hail/chess_train_new"),
    },
    "eval": {
        "base_root": Path("/home/hail/chess_eval"),
        "new_root": Path("/home/hail/chess_eval_new"),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create *_vs_merged_2 from *_vs_merged plus *_new, preserving the "
            "original base files and appending new files after the last index."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(DATASET_CONFIG),
        default=sorted(DATASET_CONFIG),
        help="Datasets to process (default: train eval)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
        help="Modes to process (default: exp inter begin)",
    )
    return parser.parse_args()


def ensure_dirs(base: Path) -> None:
    (base / "dataA").mkdir(parents=True, exist_ok=True)
    (base / "dataB").mkdir(parents=True, exist_ok=True)


def fail_if_exists(base: Path) -> None:
    if base.exists():
        raise RuntimeError(f"Destination already exists: {base}")


def csv_names(data_dir: Path) -> set[str]:
    return {
        path.name
        for path in data_dir.iterdir()
        if path.is_file() and path.suffix == ".csv"
    }


def sort_key(filename: str) -> tuple[int, str]:
    stem = Path(filename).stem
    try:
        return (0, f"{int(stem):012d}")
    except ValueError:
        return (1, filename)


def paired_csv_files(base: Path) -> list[str]:
    data_a_dir = base / "dataA"
    data_b_dir = base / "dataB"

    if not data_a_dir.is_dir():
        raise RuntimeError(f"Missing source dir: {data_a_dir}")
    if not data_b_dir.is_dir():
        raise RuntimeError(f"Missing source dir: {data_b_dir}")

    names_a = csv_names(data_a_dir)
    names_b = csv_names(data_b_dir)
    paired = sorted(names_a & names_b, key=sort_key)

    missing_a = sorted(names_b - names_a, key=sort_key)
    missing_b = sorted(names_a - names_b, key=sort_key)
    if missing_a:
        print(f"[WARN] {base}: missing in dataA -> {len(missing_a)} files")
    if missing_b:
        print(f"[WARN] {base}: missing in dataB -> {len(missing_b)} files")

    return paired


def next_output_index(dest_base: Path) -> int:
    data_a_dir = dest_base / "dataA"
    existing = []

    for path in data_a_dir.iterdir():
        if not path.is_file() or path.suffix != ".csv":
            continue
        try:
            existing.append(int(path.stem))
        except ValueError:
            continue

    if not existing:
        return 0
    return max(existing) + 1


def copy_preserving_names(files: list[str], src_base: Path, dest_base: Path, desc: str) -> int:
    copied = 0
    src_data_a = src_base / "dataA"
    src_data_b = src_base / "dataB"
    dest_data_a = dest_base / "dataA"
    dest_data_b = dest_base / "dataB"

    for filename in files:
        shutil.copy2(src_data_a / filename, dest_data_a / filename)
        shutil.copy2(src_data_b / filename, dest_data_b / filename)
        copied += 1

    print(f"[{desc}] copied={copied}, dest={dest_base}")
    return copied


def append_with_next_indices(files: list[str], src_base: Path, dest_base: Path, desc: str) -> int:
    copied = 0
    out_index = next_output_index(dest_base)
    start_index = out_index
    src_data_a = src_base / "dataA"
    src_data_b = src_base / "dataB"
    dest_data_a = dest_base / "dataA"
    dest_data_b = dest_base / "dataB"

    for filename in files:
        out_name = f"{out_index:06d}.csv"
        shutil.copy2(src_data_a / filename, dest_data_a / out_name)
        shutil.copy2(src_data_b / filename, dest_data_b / out_name)
        copied += 1
        out_index += 1

    if copied:
        end_index = out_index - 1
        print(
            f"[{desc}] appended={copied}, start_index={start_index}, "
            f"end_index={end_index}, dest={dest_base}"
        )
    else:
        print(f"[{desc}] appended=0, dest={dest_base}")
    return copied


def process_mode(dataset: str, mode: str, base_root: Path, new_root: Path) -> None:
    src_base = base_root / f"{mode}_vs_merged"
    src_new_base = new_root / f"{mode}_vs_merged"
    dest_base = base_root / f"{mode}_vs_merged_2"

    print(f"\n=== dataset={dataset} mode={mode} ===")

    fail_if_exists(dest_base)
    ensure_dirs(dest_base)

    base_files = paired_csv_files(src_base)
    new_files = paired_csv_files(src_new_base)

    print(f"base_files={len(base_files)} new_files={len(new_files)}")
    copy_preserving_names(base_files, src_base, dest_base, f"{dataset} {mode} base")
    append_with_next_indices(new_files, src_new_base, dest_base, f"{dataset} {mode} new")


def main() -> None:
    args = parse_args()

    for dataset in args.datasets:
        cfg = DATASET_CONFIG[dataset]
        for mode in args.modes:
            process_mode(
                dataset=dataset,
                mode=mode,
                base_root=cfg["base_root"],
                new_root=cfg["new_root"],
            )


if __name__ == "__main__":
    main()

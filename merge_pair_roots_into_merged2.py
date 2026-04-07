#!/usr/bin/env python3
"""Create *_vs_merged_2 under one root by appending files from another root."""

import argparse
import shutil
from pathlib import Path


MODES = ("exp", "inter", "begin")
BASE_ROOT = Path("/home/hail/chess_pairs_diff_3")
APPEND_ROOT = Path("/home/hail/chess_pairs_diff_2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy *_vs_merged from the base root into *_vs_merged_2, then append "
            "files from the append root using the next numeric index."
        )
    )
    parser.add_argument(
        "--base-root",
        type=Path,
        default=BASE_ROOT,
        help="Root whose *_vs_merged directories are preserved as the base.",
    )
    parser.add_argument(
        "--append-root",
        type=Path,
        default=APPEND_ROOT,
        help="Root whose *_vs_merged directories are appended after the base.",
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
        print(
            f"[{desc}] appended={copied}, start_index={start_index}, "
            f"end_index={out_index - 1}, dest={dest_base}"
        )
    else:
        print(f"[{desc}] appended=0, dest={dest_base}")
    return copied


def process_mode(mode: str, base_root: Path, append_root: Path) -> None:
    src_base = base_root / f"{mode}_vs_merged"
    src_append = append_root / f"{mode}_vs_merged"
    dest_base = base_root / f"{mode}_vs_merged_2"

    print(f"\n=== mode={mode} ===")

    fail_if_exists(dest_base)
    ensure_dirs(dest_base)

    base_files = paired_csv_files(src_base)
    append_files = paired_csv_files(src_append)

    print(f"base_files={len(base_files)} append_files={len(append_files)}")
    copy_preserving_names(base_files, src_base, dest_base, f"{mode} base")
    append_with_next_indices(append_files, src_append, dest_base, f"{mode} append")


def main() -> None:
    args = parse_args()

    for mode in args.modes:
        process_mode(
            mode=mode,
            base_root=args.base_root,
            append_root=args.append_root,
        )


if __name__ == "__main__":
    main()

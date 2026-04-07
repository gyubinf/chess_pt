#!/usr/bin/env python3
import argparse
import csv
import os
import random
import re
import shutil


DEFAULT_ROOT = "/media/hail/HDD/HDD/chess_pairs_diff"
DEFAULT_OUT_ROOT = "/media/hail/HDD/HDD/chess_pairs_diff_2"
DEFAULT_SEED = 98
PAIR_ID_NUM_RE = re.compile(r"_(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge begin/inter/exp pair directories by concatenating all existing pairs "
            "while preserving each source pair's dataA/dataB alignment."
        )
    )
    parser.add_argument(
        "--root",
        default=DEFAULT_ROOT,
        help="Input root directory containing mode_vs_* pair directories",
    )
    parser.add_argument(
        "--out-root",
        default=DEFAULT_OUT_ROOT,
        help="Output root directory",
    )
    parser.add_argument(
        "--modes",
        nargs="*",
        default=["begin", "inter", "exp"],
        help="Modes to merge (default: begin inter exp)",
    )
    parser.add_argument(
        "--limit-per-mode",
        type=int,
        default=None,
        help="Optional maximum number of output pairs to write per mode",
    )
    parser.add_argument(
        "--shuffle-order",
        action="store_true",
        help="Shuffle output pair order while keeping each A/B pair aligned",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed used with --shuffle-order",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview only")
    return parser.parse_args()


def extract_row_number(pair_id: str, fallback: int) -> int:
    match = PAIR_ID_NUM_RE.search(pair_id)
    if match:
        return int(match.group(1))
    return fallback


def discover_mode_dirs(root: str, mode: str) -> list[str]:
    prefix = f"{mode}_vs_"
    output_name = f"{mode}_vs_merged"
    found = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isdir(path) and name.startswith(prefix) and name != output_name:
            found.append(path)
    return found


def ensure_output_dirs(out_mode_dir: str, dry_run: bool) -> tuple[str, str, str]:
    data_a_dir = os.path.join(out_mode_dir, "dataA")
    data_b_dir = os.path.join(out_mode_dir, "dataB")
    meta_path = os.path.join(out_mode_dir, "pair_meta.csv")
    if not dry_run:
        os.makedirs(data_a_dir, exist_ok=True)
        os.makedirs(data_b_dir, exist_ok=True)
    return data_a_dir, data_b_dir, meta_path


def load_pair_entries(pair_dir: str) -> list[dict[str, str]]:
    pair_meta_path = os.path.join(pair_dir, "pair_meta.csv")
    data_a_dir = os.path.join(pair_dir, "dataA")
    data_b_dir = os.path.join(pair_dir, "dataB")

    if not os.path.exists(pair_meta_path):
        raise RuntimeError(f"Missing pair_meta.csv: {pair_meta_path}")
    if not os.path.isdir(data_a_dir) or not os.path.isdir(data_b_dir):
        raise RuntimeError(f"Missing dataA/dataB under {pair_dir}")

    entries: list[dict[str, str]] = []
    with open(pair_meta_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_index, row in enumerate(reader):
            file_num = extract_row_number(row.get("pair_id", ""), row_index)
            file_name = f"{file_num:06d}.csv"
            file_a = os.path.join(data_a_dir, file_name)
            file_b = os.path.join(data_b_dir, file_name)
            if not os.path.exists(file_a) or not os.path.exists(file_b):
                continue

            entries.append(
                {
                    "pair_dir": os.path.basename(pair_dir),
                    "pair_id": row["pair_id"],
                    "file_name": file_name,
                    "file_a": file_a,
                    "file_b": file_b,
                    "ply": row["ply"],
                    "prefix": row["prefix"],
                    "last_move_A": row["last_move_A"],
                    "last_prob_A": row["last_prob_A"],
                    "last_move_B": row["last_move_B"],
                    "last_prob_B": row["last_prob_B"],
                    "label_A": row["label_A"],
                    "label_B": row["label_B"],
                    "mode_a": row.get("mode_a", ""),
                    "mode_b": row.get("mode_b", ""),
                }
            )
    return entries


def append_rows(meta_path: str, rows: list[dict[str, str]], dry_run: bool) -> None:
    if dry_run or not rows:
        return

    fieldnames = list(rows[0].keys())
    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def merge_mode(
    root: str,
    out_root: str,
    mode: str,
    limit_per_mode: int | None,
    shuffle_order: bool,
    seed: int,
    dry_run: bool,
) -> dict[str, int]:
    source_dirs = discover_mode_dirs(root, mode)
    if len(source_dirs) < 2:
        raise RuntimeError(f"Mode '{mode}' needs at least 2 directories, found {len(source_dirs)}")
    if len(source_dirs) != 2:
        raise RuntimeError(
            f"Mode '{mode}' currently supports exactly 2 directories, found {len(source_dirs)}: "
            f"{', '.join(os.path.basename(d) for d in source_dirs)}"
        )

    pair_entries: list[dict[str, str]] = []
    for source_dir in source_dirs:
        pair_entries.extend(load_pair_entries(source_dir))

    if shuffle_order:
        rng = random.Random(seed)
        rng.shuffle(pair_entries)

    if limit_per_mode is not None:
        pair_entries = pair_entries[:limit_per_mode]

    out_mode_dir = os.path.join(out_root, f"{mode}_vs_merged")
    data_a_dir, data_b_dir, meta_path = ensure_output_dirs(out_mode_dir, dry_run)

    pending_rows: list[dict[str, str]] = []
    for next_index, entry in enumerate(pair_entries):
        file_name = f"{next_index:06d}.csv"
        if not dry_run:
            shutil.copy2(entry["file_a"], os.path.join(data_a_dir, file_name))
            shutil.copy2(entry["file_b"], os.path.join(data_b_dir, file_name))

        pending_rows.append(
                {
                "pair_id": f"{mode}_merged_{next_index:06d}",
                "ply": entry["ply"],
                "prefix": entry["prefix"],
                "last_move_A": entry["last_move_A"],
                "last_prob_A": entry["last_prob_A"],
                "last_move_B": entry["last_move_B"],
                "last_prob_B": entry["last_prob_B"],
                "label_A": entry["label_A"],
                "label_B": entry["label_B"],
                "mode_a": mode,
                "mode_b": "merged",
                "source_dir": entry["pair_dir"],
                "source_pair_id": entry["pair_id"],
                "source_file": entry["file_name"],
                "source_mode_a": entry["mode_a"],
                "source_mode_b": entry["mode_b"],
            }
        )

    append_rows(meta_path, pending_rows, dry_run)
    return {
        "source_dirs": len(source_dirs),
        "pairs_available": len(pair_entries),
        "pairs_written": len(pair_entries),
    }


def main() -> None:
    args = parse_args()

    if not os.path.isdir(args.root):
        raise RuntimeError(f"Input root directory not found: {args.root}")
    if not args.dry_run:
        os.makedirs(args.out_root, exist_ok=True)

    grand_total = 0
    for mode in args.modes:
        summary = merge_mode(
            root=args.root,
            out_root=args.out_root,
            mode=mode,
            limit_per_mode=args.limit_per_mode,
            shuffle_order=args.shuffle_order,
            seed=args.seed,
            dry_run=args.dry_run,
        )
        grand_total += summary["pairs_written"]
        print(
            f"[{mode}] source_dirs={summary['source_dirs']} "
            f"available={summary['pairs_available']} written={summary['pairs_written']} "
            f"shuffle={args.shuffle_order}"
        )

    print(f"[DONE] out_root={args.out_root} dry_run={args.dry_run} total_written={grand_total}")


if __name__ == "__main__":
    main()

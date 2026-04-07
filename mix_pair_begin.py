#!/usr/bin/env python3
import argparse
import csv
import os
import re
import shutil


DEFAULT_ROOT = "/media/hail/HDD/HDD/chess_pairs_eval"
SOURCE_PAIR_DIR = "begin_vs_begin"
OUT_A_NAME = "begin_eval_swap_A"
OUT_B_NAME = "begin_eval_swap_B"
OUT_META_NAME = "begin_eval_pair_meta_swapped.csv"
PAIR_ID_NUM_RE = re.compile(r"_(\d+)$")


def is_even_file_name(name: str) -> bool:
    stem, ext = os.path.splitext(name)
    if ext.lower() != ".csv" or not stem.isdigit():
        return False
    return int(stem) % 2 == 0


def pair_id_is_even(pair_id: str) -> bool:
    match = PAIR_ID_NUM_RE.search(pair_id)
    if not match:
        return False
    return int(match.group(1)) % 2 == 0


def swap_pair_meta_columns(src_meta_path: str, out_meta_path: str) -> int:
    if not os.path.exists(src_meta_path):
        return 0

    with open(src_meta_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        shutil.copy2(src_meta_path, out_meta_path)
        return 0

    required = {
        "pair_id",
        "last_move_A",
        "last_prob_A",
        "last_move_B",
        "last_prob_B",
        "label_A",
        "label_B",
    }
    if not required.issubset(set(fieldnames)):
        shutil.copy2(src_meta_path, out_meta_path)
        return 0

    changed = 0
    for row in rows:
        if not pair_id_is_even(row.get("pair_id", "")):
            continue
        row["last_move_A"], row["last_move_B"] = row["last_move_B"], row["last_move_A"]
        row["last_prob_A"], row["last_prob_B"] = row["last_prob_B"], row["last_prob_A"]
        row["label_A"], row["label_B"] = row["label_B"], row["label_A"]
        changed += 1

    with open(out_meta_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return changed


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Copy begin_vs_begin into begin_eval_swap_A/B, swapping A/B "
            "only for even-numbered csv indices."
        )
    )
    parser.add_argument("--root", default=DEFAULT_ROOT, help="Input/output root directory")
    parser.add_argument("--dry-run", action="store_true", help="Count only; do not write files")
    args = parser.parse_args()

    root = args.root
    if not os.path.isdir(root):
        raise RuntimeError(f"Root directory not found: {root}")

    pair_dir = os.path.join(root, SOURCE_PAIR_DIR)
    data_a = os.path.join(pair_dir, "dataA")
    data_b = os.path.join(pair_dir, "dataB")
    meta_path = os.path.join(pair_dir, "pair_meta.csv")

    if not os.path.isdir(data_a) or not os.path.isdir(data_b):
        raise RuntimeError(f"Missing data directories: {data_a} or {data_b}")

    out_a = os.path.join(root, OUT_A_NAME)
    out_b = os.path.join(root, OUT_B_NAME)
    out_meta = os.path.join(root, OUT_META_NAME)

    files_a = {f for f in os.listdir(data_a) if f.lower().endswith(".csv")}
    files_b = {f for f in os.listdir(data_b) if f.lower().endswith(".csv")}
    common = sorted(files_a & files_b)

    if not args.dry_run:
        os.makedirs(out_a, exist_ok=True)
        os.makedirs(out_b, exist_ok=True)

    written = 0
    for fname in common:
        src_a = os.path.join(data_a, fname)
        src_b = os.path.join(data_b, fname)
        dst_a = os.path.join(out_a, fname)
        dst_b = os.path.join(out_b, fname)

        if not args.dry_run:
            if is_even_file_name(fname):
                shutil.copy2(src_b, dst_a)
                shutil.copy2(src_a, dst_b)
            else:
                shutil.copy2(src_a, dst_a)
                shutil.copy2(src_b, dst_b)
        written += 1

    meta_swapped = 0
    if not args.dry_run and os.path.exists(meta_path):
        meta_swapped = swap_pair_meta_columns(meta_path, out_meta)

    print(
        f"[DONE] source={SOURCE_PAIR_DIR}, written_files={written}, "
        f"meta_rows_swapped={meta_swapped}, "
        f"out_a={out_a}, out_b={out_b}, out_meta={out_meta}, dry_run={args.dry_run}"
    )


if __name__ == "__main__":
    main()

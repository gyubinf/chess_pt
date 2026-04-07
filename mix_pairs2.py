#!/usr/bin/env python3
import argparse
import csv
import os
import re
import shutil


DEFAULT_ROOT = "/media/hail/HDD/HDD/chess_pairs_same_1"
PAIR_ID_NUM_RE = re.compile(r"_(\d+)$")


def is_even_file_name(name: str) -> bool:
    stem, ext = os.path.splitext(name)
    if ext.lower() != ".csv" or not stem.isdigit():
        return False
    return int(stem) % 2 == 0


def pair_id_is_even(pair_id: str) -> bool:
    m = PAIR_ID_NUM_RE.search(pair_id)
    if not m:
        return False
    return int(m.group(1)) % 2 == 0


def swap_pair_meta_columns(meta_path: str, make_backup: bool) -> int:
    if not os.path.exists(meta_path):
        return 0

    with open(meta_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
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
        return 0

    changed = 0
    for r in rows:
        if not pair_id_is_even(r.get("pair_id", "")):
            continue
        r["last_move_A"], r["last_move_B"] = r["last_move_B"], r["last_move_A"]
        r["last_prob_A"], r["last_prob_B"] = r["last_prob_B"], r["last_prob_A"]
        r["label_A"], r["label_B"] = r["label_B"], r["label_A"]
        changed += 1

    if changed == 0:
        return 0

    if make_backup:
        shutil.copy2(meta_path, meta_path + ".bak")

    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return changed


def make_swap_dir_names(pair_dir_name: str) -> tuple[str, str]:
    if pair_dir_name.endswith("_pairs"):
        stem = pair_dir_name[: -len("_pairs")]
        return f"{stem}_swap_A", f"{stem}_swap_B"
    return f"{pair_dir_name}_swap_A", f"{pair_dir_name}_swap_B"


def process_pair_dir(
    pair_dir: str,
    out_root: str,
    dry_run: bool,
    make_backup: bool,
    swap_pair_meta: bool,
) -> tuple[int, int]:
    data_a = os.path.join(pair_dir, "dataA")
    data_b = os.path.join(pair_dir, "dataB")
    if not os.path.isdir(data_a) or not os.path.isdir(data_b):
        return 0, 0

    pair_name = os.path.basename(pair_dir)
    out_a_name, out_b_name = make_swap_dir_names(pair_name)
    out_a = os.path.join(out_root, out_a_name)
    out_b = os.path.join(out_root, out_b_name)

    files_a_all = {f for f in os.listdir(data_a) if f.lower().endswith(".csv")}
    files_b_all = {f for f in os.listdir(data_b) if f.lower().endswith(".csv")}
    common = sorted(files_a_all & files_b_all)

    if not dry_run:
        os.makedirs(out_a, exist_ok=True)
        os.makedirs(out_b, exist_ok=True)

    processed_files = 0
    for fname in common:
        pa = os.path.join(data_a, fname)
        pb = os.path.join(data_b, fname)
        out_pa = os.path.join(out_a, fname)
        out_pb = os.path.join(out_b, fname)

        if dry_run:
            processed_files += 1
            continue

        # Save all files. Swap only even-numbered file ids.
        if is_even_file_name(fname):
            shutil.copy2(pb, out_pa)
            shutil.copy2(pa, out_pb)
        else:
            shutil.copy2(pa, out_pa)
            shutil.copy2(pb, out_pb)
        processed_files += 1

    meta_changed = 0
    meta_path = os.path.join(pair_dir, "pair_meta.csv")
    if swap_pair_meta and os.path.exists(meta_path) and not dry_run:
        swapped_meta_path = os.path.join(out_root, f"{pair_name}_pair_meta_swapped.csv")
        shutil.copy2(meta_path, swapped_meta_path)
        meta_changed = swap_pair_meta_columns(swapped_meta_path, make_backup=make_backup)

    return processed_files, meta_changed


def main():
    p = argparse.ArgumentParser(
        description="Copy all pair files into *_swap_A/*_swap_B directories, swapping A/B only for even-numbered files."
    )
    p.add_argument("--root", default=DEFAULT_ROOT, help="Root directory (default: chess_pairs_same path)")
    p.add_argument(
        "--out-root",
        default=None,
        help="Output root for generated *_swap_A/*_swap_B directories (default: same as --root)",
    )
    p.add_argument("--dry-run", action="store_true", help="Show how many files would be written")
    p.add_argument("--no-backup", action="store_true", help="Do not create pair_meta.csv.bak")
    p.add_argument(
        "--skip-pair-meta",
        action="store_true",
        help="Do not swap A/B columns in pair_meta.csv",
    )
    args = p.parse_args()

    root = args.root
    if not os.path.isdir(root):
        raise RuntimeError(f"Root directory not found: {root}")
    out_root = args.out_root or root
    if not os.path.isdir(out_root):
        raise RuntimeError(f"Output root directory not found: {out_root}")

    total_swapped = 0
    total_meta = 0
    pair_dirs = sorted(
        os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
    )
    for d in pair_dirs:
        swapped, meta_changed = process_pair_dir(
            d,
            out_root=out_root,
            dry_run=args.dry_run,
            make_backup=(not args.no_backup),
            swap_pair_meta=(not args.skip_pair_meta),
        )
        if swapped or meta_changed:
            print(f"[{os.path.basename(d)}] written_files={swapped}, pair_meta_rows_swapped={meta_changed}")
        total_swapped += swapped
        total_meta += meta_changed

    print(
        f"[DONE] pair_dirs={len(pair_dirs)}, written_files={total_swapped}, pair_meta_rows_swapped={total_meta}, dry_run={args.dry_run}, out_root={out_root}"
    )


if __name__ == "__main__":
    main()

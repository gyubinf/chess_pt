#!/usr/bin/env python3
import os
import csv
import argparse
import hashlib
import shutil


def is_nonempty_csv(path):
    if not path.endswith(".csv"):
        return False
    if not os.path.isfile(path):
        return False
    if os.path.getsize(path) == 0:
        return False
    return True


def has_required_columns(path, required):
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return False
            cols = set(h.strip() for h in header)
            return required.issubset(cols)
    except Exception:
        return False


def sha1_of_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def unique_dst_path(dst_dir, base_name, src_tag):
    base, ext = os.path.splitext(base_name)
    candidate = os.path.join(dst_dir, base_name)
    if not os.path.exists(candidate):
        return candidate
    i = 1
    while True:
        renamed = f"{base}__{src_tag}_{i}{ext}"
        candidate = os.path.join(dst_dir, renamed)
        if not os.path.exists(candidate):
            return candidate
        i += 1


def renumber_csvs_in_dir(output_dir, start_index=0):
    csv_files = [
        os.path.join(output_dir, n)
        for n in sorted(os.listdir(output_dir))
        if n.endswith(".csv") and os.path.isfile(os.path.join(output_dir, n))
    ]
    if not csv_files:
        print("[renumber] no csv files found")
        return

    # Two-phase rename to avoid filename collisions.
    temp_paths = []
    for i, old_path in enumerate(csv_files):
        tmp_name = f".__tmp_renumber_{i:08d}.csv"
        tmp_path = os.path.join(output_dir, tmp_name)
        os.replace(old_path, tmp_path)
        temp_paths.append(tmp_path)

    width = max(5, len(str(start_index + len(temp_paths) - 1)))
    for i, tmp_path in enumerate(temp_paths, start=start_index):
        new_name = f"{i:0{width}d}.csv"
        new_path = os.path.join(output_dir, new_name)
        os.replace(tmp_path, new_path)

    print(f"[renumber] renamed {len(temp_paths)} files from index {start_index}")


def merge_policy_dirs(input_dirs, output_dir, move=False, renumber=False, start_index=0):
    os.makedirs(output_dir, exist_ok=True)
    required_cols = {"rank", "prob"}

    total = 0
    copied = 0
    skipped_empty = 0
    skipped_bad_schema = 0
    skipped_same_content = 0
    renamed_on_collision = 0

    for input_dir in input_dirs:
        src_tag = os.path.basename(os.path.normpath(input_dir)) or "src"
        if not os.path.isdir(input_dir):
            print(f"[skip] not directory: {input_dir}")
            continue

        for name in sorted(os.listdir(input_dir)):
            src_path = os.path.join(input_dir, name)
            if not is_nonempty_csv(src_path):
                skipped_empty += 1
                continue
            if not has_required_columns(src_path, required_cols):
                skipped_bad_schema += 1
                continue

            total += 1
            dst_path = os.path.join(output_dir, name)
            if os.path.exists(dst_path):
                # Same filename: if file content is identical, skip.
                try:
                    if sha1_of_file(src_path) == sha1_of_file(dst_path):
                        skipped_same_content += 1
                        continue
                except Exception:
                    pass
                dst_path = unique_dst_path(output_dir, name, src_tag)
                renamed_on_collision += 1

            if move:
                shutil.move(src_path, dst_path)
            else:
                shutil.copy2(src_path, dst_path)
            copied += 1

    print(f"[done] output_dir={output_dir}")
    print(f"[stats] candidates={total} copied={copied}")
    print(f"[stats] skipped_empty_or_noncsv={skipped_empty}")
    print(f"[stats] skipped_bad_schema={skipped_bad_schema}")
    print(f"[stats] skipped_same_content={skipped_same_content}")
    print(f"[stats] renamed_on_collision={renamed_on_collision}")
    if renumber:
        renumber_csvs_in_dir(output_dir=output_dir, start_index=start_index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge policy shard CSV directories into one directory safely."
    )
    parser.add_argument(
        "--input-dirs",
        nargs="+",
        required=True,
        help="one or more shard directories to merge",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="destination directory for merged CSVs",
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="move files instead of copy",
    )
    parser.add_argument(
        "--renumber",
        action="store_true",
        help="rename merged csv files to sequential numbers (e.g., 00000.csv)",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="starting index for --renumber (default: 0)",
    )
    args = parser.parse_args()

    merge_policy_dirs(
        input_dirs=args.input_dirs,
        output_dir=args.output_dir,
        move=args.move,
        renumber=args.renumber,
        start_index=args.start_index,
    )

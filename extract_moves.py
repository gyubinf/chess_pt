#!/usr/bin/env python3
import ast
import csv
import gzip
from pathlib import Path

RECORD_SIZE = 8356
# played_idx is the first uint16 of the pair (played_idx, best_idx) near the end
PLAYED_IDX_OFFSET = 8356 - 8 - 4  # reserved(Q) + 2*uint16


def load_policy_index(path: Path):
    text = path.read_text()
    import re
    m = re.search(r"policy_index\s*=\s*\[(.*?)]\nPOLICY_INDEX_MAP", text, re.S)
    if not m:
        raise RuntimeError("policy_index list not found in convert2lc.py")
    list_src = "[" + m.group(1) + "]"
    return ast.literal_eval(list_src)


def iter_played_moves(gz_path: Path, policy_index):
    with gzip.open(gz_path, "rb") as f:
        while True:
            rec = f.read(RECORD_SIZE)
            if len(rec) < RECORD_SIZE:
                break
            played_idx = int.from_bytes(rec[PLAYED_IDX_OFFSET:PLAYED_IDX_OFFSET + 2], "little")
            if 0 <= played_idx < len(policy_index):
                yield policy_index[played_idx]
            else:
                # skip invalid index
                continue


def write_moves_from_folder(folder: Path, out_csv: Path, policy_index):
    gz_files = sorted(folder.glob("*.gz"))
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["move"])

        for i, gz_path in enumerate(gz_files, 1):
            for move in iter_played_moves(gz_path, policy_index):
                writer.writerow([move])
            if i % 200 == 0:
                print(f"[{folder.name}] processed {i}/{len(gz_files)} files...")


if __name__ == "__main__":
    base = Path("/home/hail/pt_lc0_expert/chunks")
    folders = [
        base / "elo-1100",
        base / "elo-1800",
    ]

    policy_index = load_policy_index(Path("/home/hail/Desktop/chess_pt/convert2lc.py"))

    for folder in folders:
        out_csv = folder / "moves_only.csv"
        print(f"[START] {folder} -> {out_csv}")
        write_moves_from_folder(folder, out_csv, policy_index)
        print(f"[DONE]  {folder} -> {out_csv}")

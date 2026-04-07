#!/usr/bin/env python3
import csv
from pathlib import Path

from extract_moves import load_policy_index, iter_played_moves


def write_moves_per_gz(input_dir: Path, output_dir: Path, policy_index):
    gz_files = sorted(input_dir.glob("*.gz"))
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, gz_path in enumerate(gz_files, 1):
        out_csv = output_dir / (gz_path.stem.replace("game_", "") + ".csv")
        with out_csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["move"])
            for move in iter_played_moves(gz_path, policy_index):
                writer.writerow([move])
        if i % 200 == 0:
            print(f"[{input_dir.name}] processed {i}/{len(gz_files)} files...")


def main():
    input_dir = Path("/home/hail/.cache/lc0/data-zczzdegdfiwt")
    output_dir = input_dir / "1100"
    policy_index = load_policy_index(Path("/home/hail/Desktop/chess_pt/convert2lc.py"))
    write_moves_per_gz(input_dir, output_dir, policy_index)
    print(f"[DONE] {output_dir}")


if __name__ == "__main__":
    main()

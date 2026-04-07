#!/usr/bin/env python3
import os
import csv
from collections import defaultdict, Counter

import pandas as pd


def parse_ratings(ratings):
    if isinstance(ratings, (list, tuple)):
        return [int(x) for x in ratings]
    if isinstance(ratings, str):
        return [int(x) for x in ratings.split(",") if x.strip()]
    return [int(ratings)]


def bucket_elo(elo, ratings):
    return min(ratings, key=lambda r: abs(elo - r))


def build_ply_policy_csv(
    input_csv,
    out_csv,
    ratings,
    max_ply=80,
    col_elo="white_elo",
    col_ply="move_ply",
    col_move="move",
    chunksize=300_000,
):
    ratings = parse_ratings(ratings)
    counts = {r: defaultdict(Counter) for r in ratings}

    for chunk in pd.read_csv(input_csv, chunksize=chunksize):
        if col_elo not in chunk.columns or col_ply not in chunk.columns or col_move not in chunk.columns:
            raise RuntimeError("필수 컬럼 없음: elo/ply/move 컬럼명을 확인하세요.")

        chunk = chunk.dropna(subset=[col_elo, col_ply, col_move])
        for elo, ply, move in zip(
            chunk[col_elo].astype(float).tolist(),
            chunk[col_ply].astype(int).tolist(),
            chunk[col_move].astype(str).tolist(),
        ):
            if not move or len(move) < 4:
                continue
            if ply <= 0 or ply > max_ply:
                continue
            r = bucket_elo(int(elo), ratings)
            counts[r][ply][move] += 1

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rating", "ply", "move", "count", "total_count", "rank", "prob"])
        for r in sorted(counts.keys()):
            for ply in sorted(counts[r].keys()):
                counter = counts[r][ply]
                total = sum(counter.values())
                if total == 0:
                    continue
                items = sorted(counter.items(), key=lambda x: x[1], reverse=True)
                for i, (move, c) in enumerate(items, start=1):
                    w.writerow([r, ply, move, c, total, i, c / total])


if __name__ == "__main__":
    INPUT_CSV = "/media/hail/HDD/HDD"
    OUT_CSV = "/media/hail/HDD/ply_policy.csv"
    RATINGS = "400,1000,1200,1400,1600,1800,2000,2200,2500"
    MAX_PLY = 80

    build_ply_policy_csv(
        input_csv=INPUT_CSV,
        out_csv=OUT_CSV,
        ratings=RATINGS,
        max_ply=MAX_PLY,
        col_elo="white_elo",
        col_ply="move_ply",
        col_move="move",
    )

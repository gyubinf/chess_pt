#!/usr/bin/env python3
import os
import time
import json
import random
import csv
from collections import defaultdict, Counter

import pandas as pd
import chess

RATING_SETS = {
    "begin":     "400,1000,1200",
    "intermediate": "1400,1600,1800",
    "exp":       "2000,2200,2500",
}

PREFIX_LEN = 5
PER_GAME_SAMPLES = 2
MAX_START_PLY = 40
MAX_PREFIXES = 80_000

TOPK = 4
BOTTOMK = 4
MIN_TOTAL_POS = 50

PAIRS_PER_PREFIX = 4

WRITE_DIST = True
DIST_DIR_NAME = "move_dists"

PLY_POLICY_MIN_COUNT = 5
PLY_POLICY_MAX_PLY = 80


def parse_ratings(ratings):
    if isinstance(ratings, (list, tuple)):
        return [int(x) for x in ratings]
    if isinstance(ratings, str):
        return [int(x) for x in ratings.split(",") if x.strip()]
    return [int(ratings)]


def is_legal_cont(prefix_uci, move_uci):
    b = chess.Board()
    try:
        for u in prefix_uci:
            b.push(chess.Move.from_uci(u))
        mv = chess.Move.from_uci(move_uci)
        return mv in b.legal_moves
    except Exception:
        return False


def write_pair_csv(out_path, pair_id, moves, label):
    df = pd.DataFrame(
        {
            "game_id": [pair_id] * len(moves),
            "move": moves,
            "label": [label] * len(moves),
        }
    )
    df.to_csv(out_path, index=False)


def write_dist_csv(out_path, pair_id, prefix_str, arr, total):
    rows = []
    for i, (u, c, p) in enumerate(arr):
        rows.append({
            "pair_id": pair_id,
            "prefix": prefix_str,
            "move": u,
            "count": c,
            "total_count": total,
            "rank": i + 1,
            "prob": p,
        })
    pd.DataFrame(rows).to_csv(out_path, index=False)


def iter_games_from_long_csv(
    csv_path,
    chunksize=300_000,
    col_game="game_id",
    col_ply="ply",
    col_move="move",
):
    buffer = defaultdict(list)
    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        chunk = chunk.dropna(subset=[col_game, col_ply, col_move])
        last_gid = chunk[col_game].iloc[-1]
        for gid, gdf in chunk.groupby(col_game, sort=False):
            buffer[gid].extend(
                zip(
                    gdf[col_ply].astype(int).tolist(),
                    gdf[col_move].astype(str).tolist(),
                )
            )
        flush = [g for g in list(buffer.keys()) if g != last_gid]
        for gid in flush:
            items = buffer.pop(gid)
            yield gid, items
    for gid, items in buffer.items():
        yield gid, items


def iter_games_from_long_csvs(
    input_path,
    chunksize=300_000,
    col_game="game_id",
    col_ply="ply",
    col_move="move",
):
    if os.path.isdir(input_path):
        files = sorted(
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if f.endswith(".csv")
        )
        for csv_path in files:
            yield from iter_games_from_long_csv(
                csv_path,
                chunksize=chunksize,
                col_game=col_game,
                col_ply=col_ply,
                col_move=col_move,
            )
    else:
        yield from iter_games_from_long_csv(
            input_path,
            chunksize=chunksize,
            col_game=col_game,
            col_ply=col_ply,
            col_move=col_move,
        )


def build_prefix_pool_with_ply(
    csv_path,
    seed=0,
    max_prefixes=MAX_PREFIXES,
    col_game="game_id",
    col_ply="ply",
    col_move="move",
):
    random.seed(seed)
    prefixes, seen = [], set()

    for _, ply_moves in iter_games_from_long_csvs(
        csv_path,
        col_game=col_game,
        col_ply=col_ply,
        col_move=col_move,
    ):
        ply_moves.sort(key=lambda x: x[0])
        moves = [m for _, m in ply_moves if isinstance(m, str) and len(m) >= 4]
        if len(moves) < PREFIX_LEN + 1:
            continue

        b = chess.Board()
        legal = []
        ok = True
        for u in moves:
            try:
                mv = chess.Move.from_uci(u)
                if mv not in b.legal_moves:
                    ok = False
                    break
                b.push(mv)
                legal.append(u)
            except Exception:
                ok = False
                break
        if not ok or len(legal) < PREFIX_LEN + 1:
            continue

        max_start = min(len(legal) - PREFIX_LEN - 1, MAX_START_PLY)
        if max_start < 0:
            continue

        for _ in range(PER_GAME_SAMPLES):
            s = random.randint(0, max_start)
            pref = tuple(legal[s : s + PREFIX_LEN])
            next_ply = s + PREFIX_LEN + 1
            if pref in seen:
                continue
            seen.add(pref)
            prefixes.append((list(pref), next_ply))
            if len(prefixes) >= max_prefixes:
                return prefixes

    return prefixes


def load_ply_policy_counts(policy_csv, ratings=None, max_ply=PLY_POLICY_MAX_PLY):
    ratings = set(parse_ratings(ratings)) if ratings is not None else None
    counts = defaultdict(lambda: defaultdict(Counter))
    with open(policy_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            r = int(row["rating"])
            if ratings is not None and r not in ratings:
                continue
            ply = int(row["ply"])
            if ply <= 0 or ply > max_ply:
                continue
            move = row["move"]
            c = int(row["count"])
            counts[r][ply][move] += c
    return counts


def merge_counts_for_ratings(counts_by_rating, ratings):
    merged = defaultdict(Counter)
    for r in ratings:
        for ply, counter in counts_by_rating.get(r, {}).items():
            merged[ply].update(counter)
    return merged


def collect_move_stats_from_counter(prefix, counter):
    arr = []
    total = 0
    for u, c in counter.items():
        if c < PLY_POLICY_MIN_COUNT:
            continue
        if not is_legal_cont(prefix, u):
            continue
        arr.append((u, c))
        total += c
    if total > 0:
        arr = [(u, c, c / total) for (u, c) in arr]
    else:
        arr = [(u, c, 0.0) for (u, c) in arr]
    arr.sort(key=lambda x: x[2], reverse=True)
    return arr, total


def generate_pairs(arr, topk=TOPK, bottomk=BOTTOMK, pairs_per_prefix=PAIRS_PER_PREFIX, rng=None):
    top = arr[:topk]
    bottom = arr[-bottomk:]
    combos = [(a[0], b[0]) for a in top for b in bottom if a[0] != b[0]]
    if not combos:
        return []
    if pairs_per_prefix == "all":
        return combos
    n = int(pairs_per_prefix)
    if n >= len(combos):
        return combos
    rng = rng or random
    return rng.sample(combos, n)


def build_dataset_mode_ply_policy(
    input_csv,
    out_root,
    mode,
    policy_csv,
    max_pairs=30_000,
    seed=0,
    col_game="game_id",
    col_ply="ply",
    col_move="move",
    pairs_per_prefix=PAIRS_PER_PREFIX,
):
    assert mode in RATING_SETS, f"mode must be one of {list(RATING_SETS.keys())}"
    ratings = parse_ratings(RATING_SETS[mode])

    random.seed(seed)
    counts_by_rating = load_ply_policy_counts(policy_csv, ratings=ratings, max_ply=PLY_POLICY_MAX_PLY)
    mode_counts = merge_counts_for_ratings(counts_by_rating, ratings)

    out_mode = os.path.join(out_root, mode)
    out1 = os.path.join(out_mode, "train1")
    out2 = os.path.join(out_mode, "train2")
    os.makedirs(out1, exist_ok=True)
    os.makedirs(out2, exist_ok=True)

    stats_path = os.path.join(out_mode, "move_stats.csv")
    stats_exists = os.path.exists(stats_path)

    dist_dir = os.path.join(out_mode, DIST_DIR_NAME)
    if WRITE_DIST:
        os.makedirs(dist_dir, exist_ok=True)

    prefixes = build_prefix_pool_with_ply(
        input_csv,
        seed=seed,
        col_game=col_game,
        col_ply=col_ply,
        col_move=col_move,
    )
    print("prefixes:", len(prefixes))
    if not prefixes:
        raise RuntimeError("prefixes=0. (csv 컬럼명/형식 확인 필요)")

    made, bad = 0, 0
    with open(stats_path, "a", newline="", encoding="utf-8") as stats_f:
        if not stats_exists:
            header = "pair_id,prefix,move,count,total_count,rank\n"
            stats_f.write(header)

        for pref, next_ply in prefixes:
            if made >= max_pairs:
                break
            if next_ply not in mode_counts:
                bad += 1
                continue

            arr, total = collect_move_stats_from_counter(pref, mode_counts[next_ply])
            if total < MIN_TOTAL_POS or len(arr) < max(TOPK, BOTTOMK) + 2:
                bad += 1
                continue
            pairs = generate_pairs(arr, pairs_per_prefix=pairs_per_prefix)
            if not pairs:
                bad += 1
                continue

            prefix_str = " ".join(pref)
            for A, B in pairs:
                if made >= max_pairs:
                    break
                if A == B:
                    bad += 1
                    continue

                trajA = pref + [A]
                trajB = pref + [B]

                pathA = os.path.join(out1, f"{made:06d}.csv")
                pathB = os.path.join(out2, f"{made:06d}.csv")

                pair_id = f"{mode}_{made:06d}"
                write_pair_csv(pathA, f"{pair_id}_A", trajA, 1)
                write_pair_csv(pathB, f"{pair_id}_B", trajB, 0)

                stats_rows = [
                    {
                        "pair_id": pair_id,
                        "prefix": prefix_str,
                        "move": u,
                        "count": c,
                        "total_count": total,
                        "rank": i + 1,
                    }
                    for i, (u, c, _) in enumerate(arr)
                ]
                pd.DataFrame(stats_rows).to_csv(stats_f, header=False, index=False)

                if WRITE_DIST:
                    dist_path = os.path.join(dist_dir, f"{pair_id}.csv")
                    write_dist_csv(dist_path, pair_id, prefix_str, arr, total)

                made += 1
            time.sleep(0.01)

    log = {
        "mode": mode,
        "made": made,
        "bad": bad,
        "ratings": ratings,
        "TOPK": TOPK,
        "BOTTOMK": BOTTOMK,
        "MIN_TOTAL_POS": MIN_TOTAL_POS,
        "PREFIX_LEN": PREFIX_LEN,
    }
    os.makedirs(os.path.join(out_root, mode), exist_ok=True)
    with open(os.path.join(out_root, mode, "build_log.json"), "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print("[DONE]", log)


if __name__ == "__main__":
    MODE = "begin"
    INPUT_CSV = "/media/hail/HDD/HDD"
    OUT_ROOT = "/media/hail/HDD/chess_pairs"
    POLICY_CSV = "/media/hail/HDD/ply_policy.csv"
    MAX_PAIRS = 30000
    SEED = 0

    build_dataset_mode_ply_policy(
        input_csv=INPUT_CSV,
        out_root=OUT_ROOT,
        mode=MODE,
        policy_csv=POLICY_CSV,
        max_pairs=MAX_PAIRS,
        seed=SEED,
        col_ply="move_ply",
        pairs_per_prefix=PAIRS_PER_PREFIX,
    )

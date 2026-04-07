#!/usr/bin/env python3
import os
import time
import json
import random
import csv
from collections import defaultdict, Counter

import pandas as pd
import requests
import chess

EXPLORER = "https://explorer.lichess.ovh/lichess"
DEFAULT_SPEEDS = "bullet,blitz,rapid,classical,correspondence"
VARIANT = "standard"

RATING_SETS = {
    "begin":     "400,1000,1200",
    "intermediate": "1400,1600,1800",
    "exp":       "2000,2200,2500",
}
ALL_RATINGS = sorted({int(x) for v in RATING_SETS.values() for x in v.split(",")})

PREFIX_LEN = 5
PER_GAME_SAMPLES = 2
MAX_START_PLY = 40
MAX_PREFIXES = 80_000

TOPK = 4
BOTTOMK = 4
MIN_COUNT_MOVE = 5
MIN_TOTAL_POS = 50

# Number of (top,bottom) pairs to generate per prefix.
# Use an int >=1 or the string 'all' to use all topk x bottomk combos.
PAIRS_PER_PREFIX = 4

# Write full move distribution per pair_id to a separate CSV.
WRITE_DIST = True
DIST_DIR_NAME = "move_dists"

SLEEP = 0.05

# For ply-based generalized policy
PLY_POLICY_MAX_PLY = 80
PLY_POLICY_MIN_COUNT = 5
PLY_POLICY_COL_ELO = "white_elo"


def parse_ratings(ratings):
    if isinstance(ratings, (list, tuple)):
        return [int(x) for x in ratings]
    if isinstance(ratings, str):
        return [int(x) for x in ratings.split(",") if x.strip()]
    return [int(ratings)]


def bucket_elo(elo, ratings):
    # Assign elo to the nearest rating bucket.
    return min(ratings, key=lambda r: abs(elo - r))


def move_count(m):
    return int(m.get("white", 0)) + int(m.get("draws", 0)) + int(m.get("black", 0))


def explorer_query(prefix_uci, ratings, speeds=DEFAULT_SPEEDS, session=None):
    params = {
        "variant": VARIANT,
        "play": ",".join(prefix_uci),
        "ratings": ratings,
        "speeds": speeds,
    }
    sess = session or requests.Session()
    r = sess.get(EXPLORER, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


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


# Write full move distribution for a prefix (one file per pair_id).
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
            next_ply = s + PREFIX_LEN + 1  # 1-based ply index in the game
            if pref in seen:
                continue
            seen.add(pref)
            prefixes.append((list(pref), next_ply))
            if len(prefixes) >= max_prefixes:
                return prefixes

    return prefixes


def build_ply_policy_csv(
    input_csv,
    out_csv,
    ratings=ALL_RATINGS,
    max_ply=PLY_POLICY_MAX_PLY,
    col_elo=PLY_POLICY_COL_ELO,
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


def load_ply_policy_counts(
    policy_csv,
    ratings=None,
    max_ply=None,
):
    ratings = set(parse_ratings(ratings)) if ratings is not None else None
    max_ply = max_ply or PLY_POLICY_MAX_PLY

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


def build_prefix_pool(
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
            if pref in seen:
                continue
            seen.add(pref)
            prefixes.append(list(pref))
            if len(prefixes) >= max_prefixes:
                return prefixes

    return prefixes


def pick_A_B_from_mode(prefix, moves_json, topk=TOPK, bottomk=BOTTOMK):
    arr, total = collect_move_stats(prefix, moves_json)
    if total < MIN_TOTAL_POS or len(arr) < max(topk, bottomk) + 2:
        return None, None
    A, B = pick_A_B_from_arr(arr, topk=topk, bottomk=bottomk)
    if A == B:
        return None, None
    return A, B


def collect_move_stats(prefix, moves_json):
    arr = []
    total = 0
    for m in moves_json:
        u = m.get("uci")
        if not u:
            continue
        c = move_count(m)
        if c < MIN_COUNT_MOVE:
            continue
        if not is_legal_cont(prefix, u):
            continue
        arr.append((u, c))
        total += c
    if total > 0:
        arr = [(u, c, c / total) for (u, c) in arr]
    else:
        arr = [(u, c, 0.0) for (u, c) in arr]
    arr.sort(key=lambda x: x[2], reverse=True)  # sort by prob
    return arr, total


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


def pick_A_B_from_arr(arr, topk=TOPK, bottomk=BOTTOMK):
    A = random.choice(arr[:topk])[0]
    B = random.choice(arr[-bottomk:])[0]
    return A, B


# Generate multiple (top, bottom) pairs for a single prefix.
def generate_pairs(arr, topk=TOPK, bottomk=BOTTOMK, pairs_per_prefix=PAIRS_PER_PREFIX, rng=None):
    top = arr[:topk]
    bottom = arr[-bottomk:]
    combos = [(a[0], b[0]) for a in top for b in bottom if a[0] != b[0]]
    if not combos:
        return []
    if pairs_per_prefix == 'all':
        return combos
    n = int(pairs_per_prefix)
    if n >= len(combos):
        return combos
    rng = rng or random
    return rng.sample(combos, n)


def build_dataset_mode(
    input_csv,
    out_root,
    mode,
    max_pairs=30_000,
    speeds=DEFAULT_SPEEDS,
    seed=0,
    col_game="game_id",
    col_ply="ply",
    col_move="move",
    pairs_per_prefix=PAIRS_PER_PREFIX,
):
    assert mode in RATING_SETS, f"mode must be one of {list(RATING_SETS.keys())}"

    random.seed(seed)
    sess = requests.Session()
    cache = {}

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

    prefixes = build_prefix_pool(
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
    ratings = RATING_SETS[mode]

    with open(stats_path, "a", newline="", encoding="utf-8") as stats_f:
        if not stats_exists:
            header = "pair_id,prefix,move,count,total_count,rank\n"
            stats_f.write(header)

        for pref in prefixes:
            if made >= max_pairs:
                break

            key = (tuple(pref), ratings, speeds)
            if key in cache:
                moves_json = cache[key]
            else:
                try:
                    data = explorer_query(pref, ratings=ratings, speeds=speeds, session=sess)
                    moves_json = data.get("moves", [])
                    cache[key] = moves_json
                except Exception:
                    bad += 1
                    continue

            arr, total = collect_move_stats(pref, moves_json)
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
                time.sleep(SLEEP)

    log = {
        "mode": mode,
        "made": made,
        "bad": bad,
        "ratings": ratings,
        "speeds": speeds,
        "TOPK": TOPK,
        "BOTTOMK": BOTTOMK,
        "MIN_COUNT_MOVE": MIN_COUNT_MOVE,
        "MIN_TOTAL_POS": MIN_TOTAL_POS,
        "PREFIX_LEN": PREFIX_LEN,
    }
    os.makedirs(os.path.join(out_root, mode), exist_ok=True)
    with open(os.path.join(out_root, mode, "build_log.json"), "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print("[DONE]", log)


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
    max_policy_ply=PLY_POLICY_MAX_PLY,
):
    assert mode in RATING_SETS, f"mode must be one of {list(RATING_SETS.keys())}"
    ratings = parse_ratings(RATING_SETS[mode])

    random.seed(seed)
    counts_by_rating = load_ply_policy_counts(policy_csv, ratings=ratings, max_ply=max_policy_ply)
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

    log = {
        "mode": mode,
        "made": made,
        "bad": bad,
        "ratings": ratings,
        "TOPK": TOPK,
        "BOTTOMK": BOTTOMK,
        "MIN_COUNT_MOVE": MIN_COUNT_MOVE,
        "MIN_TOTAL_POS": MIN_TOTAL_POS,
        "PREFIX_LEN": PREFIX_LEN,
    }
    os.makedirs(os.path.join(out_root, mode), exist_ok=True)
    with open(os.path.join(out_root, mode, "build_log.json"), "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print("[DONE]", log)


if __name__ == "__main__":
    MODE = "begin" #begin #inter
    INPUT_CSV = "/media/hail/HDD/HDD"
    OUT_ROOT = "/media/hail/HDD/chess_pairs"
    MAX_PAIRS = 30000
    SEED = 0
    SPEEDS = DEFAULT_SPEEDS
    USE_PLY_POLICY = False
    PLY_POLICY_CSV = "/media/hail/HDD/ply_policy.csv"

    if USE_PLY_POLICY:
        build_dataset_mode_ply_policy(
            input_csv=INPUT_CSV,
            out_root=OUT_ROOT,
            mode=MODE,
            policy_csv=PLY_POLICY_CSV,
            max_pairs=MAX_PAIRS,
            seed=SEED,
            col_ply="move_ply",
            pairs_per_prefix=PAIRS_PER_PREFIX,
        )
    else:
        build_dataset_mode(
            input_csv=INPUT_CSV,
            out_root=OUT_ROOT,
            mode=MODE,
            max_pairs=MAX_PAIRS,
            speeds=SPEEDS,
            seed=SEED,
            col_ply="move_ply",
            pairs_per_prefix=PAIRS_PER_PREFIX,
        )

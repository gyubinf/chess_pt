#!/usr/bin/env python3
import os
import time
import json
import random
from collections import defaultdict

import pandas as pd
import requests
import chess

EXPLORER = "https://explorer.lichess.ovh/lichess"
DEFAULT_SPEEDS = "bullet,blitz,rapid,classical,correspondence"
VARIANT = "standard"

RATING_SETS = {
    "begin":     "400,1000,1200",
    "intermediate": "1400,1600,1800",
    "expert":       "2000,2200,2500",
}

PREFIX_LEN = 5
PER_GAME_SAMPLES = 2
MAX_START_PLY = 40
MAX_PREFIXES = 80_000

TOPK = 8
BOTTOMK = 8
MIN_COUNT_MOVE = 5
MIN_TOTAL_POS = 50

SLEEP = 0.05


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
    arr.sort(key=lambda x: x[1], reverse=True)
    return arr, total


def pick_A_B_from_arr(arr, topk=TOPK, bottomk=BOTTOMK):
    A = random.choice(arr[:topk])[0]
    B = random.choice(arr[-bottomk:])[0]
    return A, B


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
            A, B = pick_A_B_from_arr(arr)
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

            prefix_str = " ".join(pref)
            stats_rows = [
                {
                    "pair_id": pair_id,
                    "prefix": prefix_str,
                    "move": u,
                    "count": c,
                    "total_count": total,
                    "rank": i + 1,
                }
                for i, (u, c) in enumerate(arr)
            ]
            pd.DataFrame(stats_rows).to_csv(stats_f, header=False, index=False)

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


if __name__ == "__main__":
    MODE = "begin" #begin #inter
    INPUT_CSV = "/media/hail/HDD/HDD"
    OUT_ROOT = "/media/hail/HDD/chess_pairs"
    MAX_PAIRS = 30000
    SEED = 0
    SPEEDS = DEFAULT_SPEEDS

    build_dataset_mode(
        input_csv=INPUT_CSV,
        out_root=OUT_ROOT,
        mode=MODE,
        max_pairs=MAX_PAIRS,
        speeds=SPEEDS,
        seed=SEED,
        col_ply="move_ply",
    )

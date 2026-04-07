#!/usr/bin/env python3
import os
import json
import time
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
    "exp":       "2000,2200,2500",
}

PREFIX_LEN = 5
PER_GAME_SAMPLES = 2
MAX_START_PLY = 40
MAX_PREFIXES = 100_000

MIN_COUNT_MOVE = 5
MIN_TOTAL_POS = 50

SLEEP = 0.05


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


def move_count(m):
    return int(m.get("white", 0)) + int(m.get("draws", 0)) + int(m.get("black", 0))


def is_legal_cont(prefix_uci, move_uci):
    b = chess.Board()
    try:
        for u in prefix_uci:
            b.push(chess.Move.from_uci(u))
        mv = chess.Move.from_uci(move_uci)
        return mv in b.legal_moves
    except Exception:
        return False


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
    arr.sort(key=lambda x: x[2], reverse=True)
    return arr, total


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


def build_seed_policies(
    input_csv,
    out_dir,
    seed=0,
    speeds=DEFAULT_SPEEDS,
    col_game="game_id",
    col_ply="ply",
    col_move="move",
    max_prefixes=MAX_PREFIXES,
):
    os.makedirs(out_dir, exist_ok=True)
    sess = requests.Session()
    cache = {}

    prefixes = build_prefix_pool(
        input_csv,
        seed=seed,
        max_prefixes=max_prefixes,
        col_game=col_game,
        col_ply=col_ply,
        col_move=col_move,
    )
    print("prefixes:", len(prefixes))
    if not prefixes:
        raise RuntimeError("prefixes=0. (csv 컬럼명/형식 확인 필요)")

    meta = {
        "prefix_len": PREFIX_LEN,
        "ratings": RATING_SETS,
        "speeds": speeds,
        "min_count_move": MIN_COUNT_MOVE,
        "min_total_pos": MIN_TOTAL_POS,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    for i, pref in enumerate(prefixes):
        prefix_str = " ".join(pref)
        out_path = os.path.join(out_dir, f"{i:06d}.json")
        if os.path.exists(out_path):
            continue

        entry = {
            "id": f"{i:06d}",
            "prefix": pref,
            "prefix_str": prefix_str,
            "policies": {},
        }

        for mode, ratings in RATING_SETS.items():
            key = (tuple(pref), ratings, speeds)
            if key in cache:
                moves_json = cache[key]
            else:
                try:
                    data = explorer_query(pref, ratings=ratings, speeds=speeds, session=sess)
                    moves_json = data.get("moves", [])
                    cache[key] = moves_json
                except Exception:
                    moves_json = []
            arr, total = collect_move_stats(pref, moves_json)
            if total < MIN_TOTAL_POS:
                entry["policies"][mode] = {"total": total, "moves": []}
            else:
                entry["policies"][mode] = {
                    "total": total,
                    "moves": [{"uci": u, "count": c, "prob": p} for (u, c, p) in arr],
                }
            time.sleep(SLEEP)

        with open(out_path, "w") as f:
            json.dump(entry, f, ensure_ascii=False)


if __name__ == "__main__":
    INPUT_CSV = "/media/hail/HDD/HDD"
    OUT_DIR = "/media/hail/HDD/seed_policies"
    SEED = 0
    SPEEDS = DEFAULT_SPEEDS

    build_seed_policies(
        input_csv=INPUT_CSV,
        out_dir=OUT_DIR,
        seed=SEED,
        speeds=SPEEDS,
        col_ply="move_ply",
    )

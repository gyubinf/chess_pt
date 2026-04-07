#!/usr/bin/env python3
import os
import csv
import json
import time
import argparse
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
# Representative Elo value per mode for downstream conditioning.
MODE_TO_ELO = {
    "begin": 1000,
    "intermediate": 1600,
    "exp": 2200,
}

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
    col_ply="move_ply",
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
    col_ply="move_ply",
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


def build_game_policies_csv(
    input_csv,
    out_root,
    mode_filter=None,
    speeds=DEFAULT_SPEEDS,
    col_game="game_id",
    col_ply="move_ply",
    col_move="move",
    chunksize=300_000,
    max_games=None,
    max_ply=None,
    resume=False,
    shard_index=0,
    shard_count=1,
    start_idx=0,
    end_idx=None,
):
    os.makedirs(out_root, exist_ok=True)
    sess = requests.Session()
    cache = {}

    meta = {
        "ratings": RATING_SETS,
        "speeds": speeds,
        "min_count_move": MIN_COUNT_MOVE,
        "min_total_pos": MIN_TOTAL_POS,
    }
    with open(os.path.join(out_root, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    mode_dirs = {}
    modes = list(RATING_SETS.keys())
    if mode_filter:
        modes = [m for m in modes if m in set(mode_filter)]
    for mode in modes:
        mode_dir = os.path.join(out_root, f"{mode}_policy")
        os.makedirs(mode_dir, exist_ok=True)
        mode_dirs[mode] = mode_dir

    game_count = 0
    for idx, (gid, ply_moves) in enumerate(iter_games_from_long_csvs(
        input_csv,
        chunksize=chunksize,
        col_game=col_game,
        col_ply=col_ply,
        col_move=col_move,
    )):
        if idx < start_idx:
            continue
        if end_idx is not None and idx >= end_idx:
            break
        if shard_count > 1 and (idx % shard_count) != shard_index:
            continue
        ply_moves.sort(key=lambda x: x[0])
        moves = [m for _, m in ply_moves if isinstance(m, str) and len(m) >= 4]
        if not moves:
            continue

        # Validate game legality and build prefixes incrementally.
        board = chess.Board()
        prefix = []
        legal = True

        # Use stable per-game id filenames so multiple shards can write
        # into the same mode directory without filename collisions.
        game_name = f"{gid}.csv"
        if resume:
            already_done = True
            for mode, mode_dir in mode_dirs.items():
                path = os.path.join(mode_dir, game_name)
                if not os.path.exists(path):
                    already_done = False
                    break
            if already_done:
                game_count += 1
                if max_games is not None and game_count >= max_games:
                    break
                continue

        file_writers = {}
        files = {}
        for mode, mode_dir in mode_dirs.items():
            path = os.path.join(mode_dir, game_name)
            f = open(path, "w", newline="", encoding="utf-8")
            w = csv.writer(f)
            w.writerow([
                "game_id",
                "ply",
                "prefix",
                "move",
                "count",
                "total_count",
                "rank",
                "prob",
                "mode",
                "elo_set",
                "elo_rating",
            ])
            files[mode] = f
            file_writers[mode] = w

        for ply_idx, u in enumerate(moves, start=1):
            if max_ply is not None and ply_idx > max_ply:
                break
            try:
                mv = chess.Move.from_uci(u)
                if mv not in board.legal_moves:
                    legal = False
                    break
            except Exception:
                legal = False
                break

            # For this ply, policy is queried for prefix BEFORE the move.
            for mode in modes:
                ratings = RATING_SETS[mode]
                key = (tuple(prefix), ratings, speeds)
                if key in cache:
                    moves_json = cache[key]
                else:
                    try:
                        data = explorer_query(prefix, ratings=ratings, speeds=speeds, session=sess)
                        moves_json = data.get("moves", [])
                        cache[key] = moves_json
                    except Exception:
                        moves_json = []
                arr, total = collect_move_stats(prefix, moves_json)
                if total < MIN_TOTAL_POS:
                    continue
                w = file_writers[mode]
                for i, (mv_uci, c, p) in enumerate(arr, start=1):
                    w.writerow([
                        gid,
                        ply_idx,
                        " ".join(prefix),
                        mv_uci,
                        c,
                        total,
                        i,
                        p,
                        mode,
                        ratings,
                        MODE_TO_ELO[mode],
                    ])
                time.sleep(SLEEP)

            board.push(mv)
            prefix.append(u)

        for f in files.values():
            f.close()

        if not legal:
            continue

        game_count += 1
        if max_games is not None and game_count >= max_games:
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["begin", "intermediate", "exp", "all"], default="all")
    parser.add_argument("--max-ply", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=None)
    parser.add_argument("--out-root", type=str, default="/media/hail/HDD/HDD/game_policies")
    args = parser.parse_args()

    INPUTS_BY_MODE = {
        "begin": "/media/hail/HDD/HDD/begin",
        "intermediate": "/media/hail/HDD/HDD/inter",
        "exp": "/media/hail/HDD/HDD/exp",
    }
    OUT_ROOT = args.out_root
    SPEEDS = DEFAULT_SPEEDS
    MAX_GAMES = None

    modes = list(INPUTS_BY_MODE.keys()) if args.mode == "all" else [args.mode]
    for mode in modes:
        input_path = INPUTS_BY_MODE[mode]
        build_game_policies_csv(
            input_csv=input_path,
            out_root=OUT_ROOT,
            mode_filter=[mode],
            speeds=SPEEDS,
            col_ply="move_ply",
            max_games=MAX_GAMES,
            max_ply=args.max_ply,
            resume=args.resume,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
        )

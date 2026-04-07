#!/usr/bin/env python3
import os
import csv
import json
import random
from collections import defaultdict

import pandas as pd


def load_policy_file(path):
    # Returns: dict key=(ply, prefix_str) -> list of move dicts sorted by rank
    rows_by_key = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (int(row["ply"]), row["prefix"])
            rows_by_key[key].append({
                "move": row["move"],
                "count": int(row["count"]),
                "total": int(row["total_count"]),
                "rank": int(row["rank"]),
                "prob": float(row["prob"]),
            })
    for key, rows in rows_by_key.items():
        rows.sort(key=lambda x: x["rank"])
    return rows_by_key


def generate_pairs(top_moves, bottom_moves, pairs_per_prefix, rng):
    combos = [(a, b) for a in top_moves for b in bottom_moves if a != b]
    if not combos:
        return []
    if pairs_per_prefix == "all":
        return combos
    n = int(pairs_per_prefix)
    if n >= len(combos):
        return combos
    return rng.sample(combos, n)


def write_pair_csv(out_path, pair_id, moves, label, probs=None):
    if probs is None:
        probs = [None] * len(moves)
    if len(probs) != len(moves):
        raise ValueError("len(probs) must match len(moves)")
    df = pd.DataFrame(
        {
            "game_id": [pair_id] * len(moves),
            "move": moves,
            "label": [label] * len(moves),
            "prob": probs,
        }
    )
    df.to_csv(out_path, index=False)


def build_pairs_for_modes(
    policy_root,
    out_root,
    mode_a,
    mode_b,
    topk,
    bottomk,
    max_pairs=30_000,
    min_total_pos=50,
    pairs_per_prefix=4,
    seed=0,
):
    rng = random.Random(seed)

    in_a = os.path.join(policy_root, f"{mode_a}_policy")
    in_b = os.path.join(policy_root, f"{mode_b}_policy")
    if not os.path.isdir(in_a) or not os.path.isdir(in_b):
        raise RuntimeError(f"policy dir missing: {in_a} or {in_b}")

    out_dir = os.path.join(out_root, f"{mode_a}_vs_{mode_b}", f"top{topk}_bottom{bottomk}")
    out1 = os.path.join(out_dir, "train1")
    out2 = os.path.join(out_dir, "train2")
    os.makedirs(out1, exist_ok=True)
    os.makedirs(out2, exist_ok=True)

    stats_path = os.path.join(out_dir, "move_stats.csv")
    stats_exists = os.path.exists(stats_path)

    files = sorted(f for f in os.listdir(in_a) if f.endswith(".csv"))
    made, bad = 0, 0

    with open(stats_path, "a", newline="", encoding="utf-8") as stats_f:
        if not stats_exists:
            header = "pair_id,ply,prefix,move,count,total_count,rank,prob,mode\n"
            stats_f.write(header)

        for fname in files:
            if made >= max_pairs:
                break
            path_a = os.path.join(in_a, fname)
            path_b = os.path.join(in_b, fname)
            if not os.path.exists(path_b):
                continue

            map_a = load_policy_file(path_a)
            map_b = load_policy_file(path_b)
            keys = set(map_a.keys()) & set(map_b.keys())
            if not keys:
                bad += 1
                continue

            for (ply, prefix_str) in sorted(keys):
                if made >= max_pairs:
                    break
                moves_a = map_a[(ply, prefix_str)]
                moves_b = map_b[(ply, prefix_str)]
                if not moves_a or not moves_b:
                    continue
                total_a = moves_a[0]["total"] if moves_a else 0
                total_b = moves_b[0]["total"] if moves_b else 0
                if total_a < min_total_pos or total_b < min_total_pos:
                    continue

                top_b = [m["move"] for m in moves_b[:topk]]
                bottom_a = [m["move"] for m in moves_a[-bottomk:]]
                probs_a = {m["move"]: m["prob"] for m in moves_a}
                probs_b = {m["move"]: m["prob"] for m in moves_b}
                pairs = generate_pairs(top_b, bottom_a, pairs_per_prefix, rng)
                if not pairs:
                    continue

                for A, B in pairs:
                    if made >= max_pairs:
                        break
                    pair_id = f"{mode_a}_{mode_b}_{made:06d}"
                    prefix_moves = prefix_str.split(" ") if prefix_str else []

                    trajA = prefix_moves + [A]
                    trajB = prefix_moves + [B]
                    trajA_probs = [None] * len(prefix_moves) + [probs_b.get(A)]
                    trajB_probs = [None] * len(prefix_moves) + [probs_a.get(B)]

                    pathA = os.path.join(out1, f"{made:06d}.csv")
                    pathB = os.path.join(out2, f"{made:06d}.csv")
                    write_pair_csv(pathA, f"{pair_id}_A", trajA, 1, probs=trajA_probs)
                    write_pair_csv(pathB, f"{pair_id}_B", trajB, 0, probs=trajB_probs)

                    stats_rows = []
                    for i, m in enumerate(moves_a):
                        stats_rows.append({
                            "pair_id": pair_id,
                            "ply": ply,
                            "prefix": prefix_str,
                            "move": m["move"],
                            "count": m["count"],
                            "total_count": m["total"],
                            "rank": i + 1,
                            "prob": m["prob"],
                            "mode": mode_a,
                        })
                    for i, m in enumerate(moves_b):
                        stats_rows.append({
                            "pair_id": pair_id,
                            "ply": ply,
                            "prefix": prefix_str,
                            "move": m["move"],
                            "count": m["count"],
                            "total_count": m["total"],
                            "rank": i + 1,
                            "prob": m["prob"],
                            "mode": mode_b,
                        })
                    pd.DataFrame(stats_rows).to_csv(stats_f, header=False, index=False)

                    made += 1

    log = {
        "mode_a": mode_a,
        "mode_b": mode_b,
        "topk": topk,
        "bottomk": bottomk,
        "made": made,
        "bad": bad,
        "pairs_per_prefix": pairs_per_prefix,
    }
    with open(os.path.join(out_dir, "build_log.json"), "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print("[DONE]", log)


if __name__ == "__main__":
    POLICY_ROOT = "/media/hail/HDD/game_policies"
    OUT_ROOT = "/media/hail/HDD/chess_pairs_gamepolicy"
    SEED = 0
    MAX_PAIRS = 30000
    MIN_TOTAL_POS = 50
    PAIRS_PER_PREFIX = 4

    # 목표1 + 목표2: 두 쌍 비교
    MODE_PAIRS = [("begin", "exp"), ("intermediate", "exp"), ("begin", "intermediate")]
    # 한 쌍에서 top/bottom 두 단계
    K_SETTINGS = [(4, 4), (8, 8)]

    for mode_a, mode_b in MODE_PAIRS:
        for topk, bottomk in K_SETTINGS:
            build_pairs_for_modes(
                policy_root=POLICY_ROOT,
                out_root=OUT_ROOT,
                mode_a=mode_a,
                mode_b=mode_b,
                topk=topk,
                bottomk=bottomk,
                max_pairs=MAX_PAIRS,
                min_total_pos=MIN_TOTAL_POS,
                pairs_per_prefix=PAIRS_PER_PREFIX,
                seed=SEED,
            )

    # same-mode pairs (e.g., begin top vs begin bottom)
    SAME_MODE = ["begin", "intermediate", "exp"]
    for mode in SAME_MODE:
        for topk, bottomk in K_SETTINGS:
            build_pairs_for_modes(
                policy_root=POLICY_ROOT,
                out_root=OUT_ROOT,
                mode_a=mode,
                mode_b=mode,
                topk=topk,
                bottomk=bottomk,
                max_pairs=MAX_PAIRS,
                min_total_pos=MIN_TOTAL_POS,
                pairs_per_prefix=4,
                seed=SEED,
            )

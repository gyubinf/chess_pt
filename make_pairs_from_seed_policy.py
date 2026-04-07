#!/usr/bin/env python3
import os
import json
import random

import pandas as pd

TOPK = 4
BOTTOMK = 4
MIN_TOTAL_POS = 50
PAIRS_PER_PREFIX = 4

WRITE_DIST = True
DIST_DIR_NAME = "move_dists"


def pick_top_bottom(moves, topk=TOPK, bottomk=BOTTOMK):
    if len(moves) < max(topk, bottomk) + 2:
        return [], []
    top = moves[:topk]
    bottom = moves[-bottomk:]
    return top, bottom


def generate_pairs(moves, topk=TOPK, bottomk=BOTTOMK, pairs_per_prefix=PAIRS_PER_PREFIX, rng=None):
    top, bottom = pick_top_bottom(moves, topk=topk, bottomk=bottomk)
    combos = [(a["uci"], b["uci"]) for a in top for b in bottom if a["uci"] != b["uci"]]
    if not combos:
        return []
    if pairs_per_prefix == "all":
        return combos
    n = int(pairs_per_prefix)
    if n >= len(combos):
        return combos
    rng = rng or random
    return rng.sample(combos, n)


def write_pair_csv(out_path, pair_id, moves, label):
    df = pd.DataFrame(
        {
            "game_id": [pair_id] * len(moves),
            "move": moves,
            "label": [label] * len(moves),
        }
    )
    df.to_csv(out_path, index=False)


def write_dist_csv(out_path, pair_id, prefix_str, moves, total):
    rows = []
    for i, m in enumerate(moves):
        rows.append({
            "pair_id": pair_id,
            "prefix": prefix_str,
            "move": m["uci"],
            "count": m["count"],
            "total_count": total,
            "rank": i + 1,
            "prob": m["prob"],
        })
    pd.DataFrame(rows).to_csv(out_path, index=False)


def build_pairs_from_seed_policy(
    policy_dir,
    out_root,
    mode_a="begin",
    mode_b="exp",
    seed=0,
    max_pairs=30_000,
):
    random.seed(seed)

    out1 = os.path.join(out_root, "train1")
    out2 = os.path.join(out_root, "train2")
    os.makedirs(out1, exist_ok=True)
    os.makedirs(out2, exist_ok=True)

    stats_path = os.path.join(out_root, "move_stats.csv")
    stats_exists = os.path.exists(stats_path)

    dist_dir = os.path.join(out_root, DIST_DIR_NAME)
    if WRITE_DIST:
        os.makedirs(dist_dir, exist_ok=True)

    files = sorted(
        f for f in os.listdir(policy_dir) if f.endswith(".json") and f != "meta.json"
    )
    made, bad = 0, 0

    with open(stats_path, "a", newline="", encoding="utf-8") as stats_f:
        if not stats_exists:
            header = "pair_id,prefix,move,count,total_count,rank,mode\n"
            stats_f.write(header)

        for fname in files:
            if made >= max_pairs:
                break
            path = os.path.join(policy_dir, fname)
            with open(path, "r") as f:
                entry = json.load(f)

            prefix = entry.get("prefix", [])
            prefix_str = entry.get("prefix_str", " ".join(prefix))
            policies = entry.get("policies", {})
            pa = policies.get(mode_a, {})
            pb = policies.get(mode_b, {})
            if not pa or not pb:
                bad += 1
                continue

            moves_a = pa.get("moves", [])
            moves_b = pb.get("moves", [])
            total_a = pa.get("total", 0)
            total_b = pb.get("total", 0)
            if total_a < MIN_TOTAL_POS or total_b < MIN_TOTAL_POS:
                bad += 1
                continue

            pairs_a = generate_pairs(moves_a)
            pairs_b = generate_pairs(moves_b)
            if not pairs_a or not pairs_b:
                bad += 1
                continue

            # Example strategy: pair top from mode_b vs bottom from mode_a
            # to emphasize rating gap. You can swap this if needed.
            top_b = [m["uci"] for m in moves_b[:TOPK]]
            bottom_a = [m["uci"] for m in moves_a[-BOTTOMK:]]
            combos = [(a, b) for a in top_b for b in bottom_a if a != b]
            if not combos:
                bad += 1
                continue

            if PAIRS_PER_PREFIX == "all":
                use_pairs = combos
            else:
                n = min(int(PAIRS_PER_PREFIX), len(combos))
                use_pairs = random.sample(combos, n)

            for A, B in use_pairs:
                if made >= max_pairs:
                    break
                trajA = prefix + [A]
                trajB = prefix + [B]

                pair_id = f"{mode_a}_{mode_b}_{made:06d}"
                pathA = os.path.join(out1, f"{made:06d}.csv")
                pathB = os.path.join(out2, f"{made:06d}.csv")
                write_pair_csv(pathA, f"{pair_id}_A", trajA, 1)
                write_pair_csv(pathB, f"{pair_id}_B", trajB, 0)

                stats_rows = []
                for i, m in enumerate(moves_a):
                    stats_rows.append({
                        "pair_id": pair_id,
                        "prefix": prefix_str,
                        "move": m["uci"],
                        "count": m["count"],
                        "total_count": total_a,
                        "rank": i + 1,
                        "mode": mode_a,
                    })
                for i, m in enumerate(moves_b):
                    stats_rows.append({
                        "pair_id": pair_id,
                        "prefix": prefix_str,
                        "move": m["uci"],
                        "count": m["count"],
                        "total_count": total_b,
                        "rank": i + 1,
                        "mode": mode_b,
                    })
                pd.DataFrame(stats_rows).to_csv(stats_f, header=False, index=False)

                if WRITE_DIST:
                    dist_path = os.path.join(dist_dir, f"{pair_id}.csv")
                    write_dist_csv(dist_path, pair_id, prefix_str, moves_b, total_b)

                made += 1

    log = {
        "made": made,
        "bad": bad,
        "mode_a": mode_a,
        "mode_b": mode_b,
        "TOPK": TOPK,
        "BOTTOMK": BOTTOMK,
        "MIN_TOTAL_POS": MIN_TOTAL_POS,
        "PAIRS_PER_PREFIX": PAIRS_PER_PREFIX,
    }
    with open(os.path.join(out_root, "build_log.json"), "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print("[DONE]", log)


if __name__ == "__main__":
    POLICY_DIR = "/media/hail/HDD/seed_policies"
    OUT_ROOT = "/media/hail/HDD/chess_pairs_seedpolicy"
    MODE_A = "begin"
    MODE_B = "exp"
    SEED = 0
    MAX_PAIRS = 30000

    build_pairs_from_seed_policy(
        policy_dir=POLICY_DIR,
        out_root=OUT_ROOT,
        mode_a=MODE_A,
        mode_b=MODE_B,
        seed=SEED,
        max_pairs=MAX_PAIRS,
    )

#!/usr/bin/env python3
"""
Build paired train/eval data from game_policies.
A and B are collected independently (same ply, any prefix).

Output structure:
  {out_root}/{mode}_vs_merged/
      train/dataA/  train/dataB/
      eval/dataA/   eval/dataB/

dataA[i] = anchor rank-1 move at ply p
dataB[i] = b_mode non-rank1 move at ply p  (prefix may differ)
90% -> train, 10% -> eval.
"""
import argparse
import csv
import os
import random
from collections import defaultdict


MODE_TO_POLICY_DIR = {
    "begin": "begin_policies",
    "inter": "inter_policies",
    "exp":   "exp_policies",
}

DEFAULT_POLICY_ROOT  = "/media/hail/HDD/HDD/game_policies"
DEFAULT_PAIR_ROOT    = "/home/hail/chess_pairs_diff_3"
DEFAULT_TRAIN_ROOT   = "/home/hail/chess_train_new"
DEFAULT_EVAL_ROOT    = "/home/hail/chess_eval_new"
DEFAULT_EXCLUDE_ROOT = "/home/hail/chess_pairs_test_1"
PRELOAD_N_FILES      = 200000
TRAIN_RATIO          = 0.9

PRESET_ORDER = ["exp", "inter", "begin"]
RUN_PRESETS = {
    "exp": {
        "anchor_mode":  "exp",
        "b_modes":      ["inter", "begin"],
        "max_pairs":    400000,
        "out_subdir":   "exp_vs_merged",
    },
    "inter": {
        "anchor_mode":  "inter",
        "b_modes":      ["exp", "begin"],
        "max_pairs":    400000,
        "out_subdir":   "inter_vs_merged",
    },
    "begin": {
        "anchor_mode":  "begin",
        "b_modes":      ["exp", "inter"],
        "max_pairs":    400000,
        "out_subdir":   "begin_vs_merged",
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-root",   default=DEFAULT_POLICY_ROOT)
    parser.add_argument("--pair-root",     default=DEFAULT_PAIR_ROOT)
    parser.add_argument("--train-root",    default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--eval-root",     default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--exclude-root",  default=DEFAULT_EXCLUDE_ROOT)
    parser.add_argument("--min-ply",       type=int,   default=3)
    parser.add_argument("--max-ply",       type=int,   default=20)
    parser.add_argument("--min-total-pos", type=int,   default=20)
    parser.add_argument("--b-min-rank",    type=int,   default=2)
    parser.add_argument("--max-per-ply",   type=int,   default=None)
    parser.add_argument("--train-ratio",   type=float, default=TRAIN_RATIO)
    parser.add_argument("--seed",          type=int,   default=42)
    parser.add_argument("--preset",
                        choices=list(RUN_PRESETS.keys()) + ["all"],
                        default="all")
    return parser.parse_args()


# ── I/O helpers ───────────────────────────────────────────────────────────────

def load_policy_file(path):
    rows_by_key = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                key = (int(row["ply"]), row["prefix"])
                rows_by_key[key].append({
                    "move":  row["move"],
                    "rank":  int(row["rank"]),
                    "count": int(row["count"]),
                    "total": int(row["total_count"]),
                    "prob":  float(row["prob"]),
                })
            except (KeyError, TypeError, ValueError):
                continue
    for key in rows_by_key:
        rows_by_key[key].sort(key=lambda x: x["rank"])
    return rows_by_key


def load_excluded_trajectories(exclude_root, anchor_mode):
    used = set()
    test_subdir = os.path.join(exclude_root, f"{anchor_mode}_test")
    for split in ("dataA", "dataB"):
        split_dir = os.path.join(test_subdir, split)
        if not os.path.isdir(split_dir):
            continue
        for fname in sorted(os.listdir(split_dir)):
            if not fname.endswith(".csv"):
                continue
            try:
                with open(os.path.join(split_dir, fname), encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        traj = row.get("trajectory", "").strip()
                        if traj:
                            used.add(traj)
            except OSError:
                continue
    return used


def preload_b_lookup(mode_dir, n_files=PRELOAD_N_FILES):
    """Returns dict[(ply, prefix)] -> rows  (first-seen wins)."""
    lookup = {}
    all_files = sorted(f for f in os.listdir(mode_dir) if f.endswith(".csv"))
    sample = all_files[:n_files]
    print(f"  [preload] {len(sample)} files from {os.path.basename(mode_dir)}", flush=True)
    for fname in sample:
        for key, rows in load_policy_file(os.path.join(mode_dir, fname)).items():
            if key not in lookup:
                lookup[key] = rows
    print(f"  [preload] {len(lookup)} unique positions", flush=True)
    return lookup


def prepare_dir(path):
    os.makedirs(path, exist_ok=True)
    for name in os.listdir(path):
        if name.endswith(".csv"):
            os.remove(os.path.join(path, name))


def write_pair_csv(out_path, row, fieldnames):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerow(row)


# ── pick helpers ──────────────────────────────────────────────────────────────

def pick_rank1(rows):
    for r in rows:
        if r["rank"] == 1:
            return r
    return None


def pick_non_rank1(rows, min_rank):
    for r in rows:
        if r["rank"] >= min_rank:
            return r
    return None


def build_trajectory(prefix, move):
    parts = prefix.split(" ") if prefix else []
    return " ".join(parts + [move])


# ── core builder ──────────────────────────────────────────────────────────────

def build_preset(args, preset_name):
    preset      = RUN_PRESETS[preset_name]
    anchor_mode = preset["anchor_mode"]
    b_modes     = [m for m in preset["b_modes"] if m != anchor_mode]
    max_pairs   = preset["max_pairs"]
    subdir      = preset["out_subdir"]

    pair_A = os.path.join(args.pair_root,  subdir, "dataA")
    pair_B = os.path.join(args.pair_root,  subdir, "dataB")
    trn_A  = os.path.join(args.train_root, subdir, "dataA")
    trn_B  = os.path.join(args.train_root, subdir, "dataB")
    val_A  = os.path.join(args.eval_root,  subdir, "dataA")
    val_B  = os.path.join(args.eval_root,  subdir, "dataB")
    for d in (pair_A, pair_B, trn_A, trn_B, val_A, val_B):
        prepare_dir(d)

    excluded = load_excluded_trajectories(args.exclude_root, anchor_mode)
    print(f"  [exclude] {len(excluded)} test trajectories", flush=True)

    # ply cap
    n_ply_range = args.max_ply - args.min_ply + 1
    max_per_ply = args.max_per_ply if args.max_per_ply else max_pairs // n_ply_range
    print(f"  [ply cap] max_per_ply={max_per_ply} over ply {args.min_ply}~{args.max_ply}", flush=True)

    fields = ["game_id", "ply", "prefix", "last_move", "trajectory", "label", "prob"]

    # ── collect dataA (anchor rank-1) independently ───────────────────────────
    anchor_dir = os.path.join(args.policy_root, MODE_TO_POLICY_DIR[anchor_mode])
    all_files  = sorted(f for f in os.listdir(anchor_dir) if f.endswith(".csv"))
    print(f"  [anchor] {len(all_files)} files from {anchor_mode}", flush=True)

    rows_A      = []
    seen_A      = set()
    per_ply_A   = defaultdict(int)

    for fname in all_files:
        if all(per_ply_A[p] >= max_per_ply for p in range(args.min_ply, args.max_ply + 1)):
            break
        anchor_map = load_policy_file(os.path.join(anchor_dir, fname))
        for (ply, prefix), anchor_rows in sorted(anchor_map.items()):
            if not (args.min_ply <= ply <= args.max_ply):
                continue
            if per_ply_A[ply] >= max_per_ply:
                continue
            if not anchor_rows or anchor_rows[0]["total"] < args.min_total_pos:
                continue
            pick = pick_rank1(anchor_rows)
            if pick is None:
                continue
            traj = build_trajectory(prefix, pick["move"])
            if traj in excluded or traj in seen_A:
                continue
            rows_A.append({
                "game_id":    f"{anchor_mode}_A_{len(rows_A):06d}",
                "ply":        ply,
                "prefix":     prefix,
                "last_move":  pick["move"],
                "trajectory": traj,
                "label":      1,
                "prob":       pick["prob"],
            })
            seen_A.add(traj)
            per_ply_A[ply] += 1

    print(f"  [dataA] collected {len(rows_A)} rows", flush=True)

    # ── collect dataB (b_mode non-rank1) independently ───────────────────────
    rows_B    = []
    seen_B    = set()
    per_ply_B = defaultdict(int)

    for mode in b_modes:
        b_lookup = preload_b_lookup(
            os.path.join(args.policy_root, MODE_TO_POLICY_DIR[mode])
        )
        for (ply, prefix), other_rows in sorted(b_lookup.items()):
            if not (args.min_ply <= ply <= args.max_ply):
                continue
            if per_ply_B[ply] >= max_per_ply:
                continue
            if not other_rows or other_rows[0]["total"] < args.min_total_pos:
                continue
            pick = pick_non_rank1(other_rows, args.b_min_rank)
            if pick is None:
                continue
            traj = build_trajectory(prefix, pick["move"])
            if traj in seen_B:
                continue
            rows_B.append({
                "game_id":    f"{anchor_mode}_{mode}_B_{len(rows_B):06d}",
                "ply":        ply,
                "prefix":     prefix,
                "last_move":  pick["move"],
                "trajectory": traj,
                "label":      0,
                "prob":       pick["prob"],
            })
            seen_B.add(traj)
            per_ply_B[ply] += 1

    print(f"  [dataB] collected {len(rows_B)} rows", flush=True)

    # ── match by ply, shuffle, trim to max_pairs ──────────────────────────────
    # Group by ply then pair up
    a_by_ply = defaultdict(list)
    b_by_ply = defaultdict(list)
    for r in rows_A:
        a_by_ply[r["ply"]].append(r)
    for r in rows_B:
        b_by_ply[r["ply"]].append(r)

    pairs = []
    for ply in range(args.min_ply, args.max_ply + 1):
        al = a_by_ply[ply]
        bl = b_by_ply[ply]
        random.shuffle(al)
        random.shuffle(bl)
        n = min(len(al), len(bl))
        for i in range(n):
            pairs.append((al[i], bl[i]))

    random.shuffle(pairs)
    if len(pairs) > max_pairs:
        pairs = pairs[:max_pairs]

    print(f"  [pairs] total={len(pairs)}", flush=True)

    # full pairs
    for i, (rA, rB) in enumerate(pairs):
        write_pair_csv(os.path.join(pair_A, f"{i:06d}.csv"), rA, fields)
        write_pair_csv(os.path.join(pair_B, f"{i:06d}.csv"), rB, fields)

    # 90/10 split
    n_train     = int(len(pairs) * args.train_ratio)
    train_pairs = pairs[:n_train]
    eval_pairs  = pairs[n_train:]

    for i, (rA, rB) in enumerate(train_pairs):
        write_pair_csv(os.path.join(trn_A, f"{i:06d}.csv"), rA, fields)
        write_pair_csv(os.path.join(trn_B, f"{i:06d}.csv"), rB, fields)

    for i, (rA, rB) in enumerate(eval_pairs):
        write_pair_csv(os.path.join(val_A, f"{i:06d}.csv"), rA, fields)
        write_pair_csv(os.path.join(val_B, f"{i:06d}.csv"), rB, fields)

    print(
        f"  [DONE] total={len(pairs)}  train={len(train_pairs)}  eval={len(eval_pairs)}\n"
        f"         pair={args.pair_root}/{subdir}  train={args.train_root}/{subdir}  eval={args.eval_root}/{subdir}"
    )


def main():
    args = parse_args()
    random.seed(args.seed)

    presets = PRESET_ORDER if args.preset == "all" else [args.preset]
    for preset_name in presets:
        print(f"\n{'='*60}")
        print(f"[preset] {preset_name}")
        print(f"{'='*60}")
        build_preset(args, preset_name)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import csv
import os
import random
from collections import defaultdict

import pandas as pd


MODE_TO_POLICY_DIR_CANDIDATES = {
    "beginner": ("begin_policies", "begin_policy", "begin_policy_2"),
    "intermediate": ("inter_policies", "inter_policy", "inter_policy_2"),
    "expert": ("exp_policies", "exp_policy", "exp_policy_2"),
}

# Fixed extraction configuration for mode probing.
FIXED_POLICY_ROOT = "/media/hail/HDD/HDD/game_policies"
FIXED_OUT_ROOT = "/media/hail/HDD/HDD/chess_mode_f1_rank1"
FIXED_RANK_MIN = 1
FIXED_RANK_MAX = 1
FIXED_MIN_PLY = 4
FIXED_MAX_PLY = 13


def iter_policy_files(policy_dir):
    for name in sorted(os.listdir(policy_dir)):
        if name.endswith(".csv"):
            yield os.path.join(policy_dir, name)


def load_policy_rows(path):
    rows_by_key = defaultdict(list)
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                key = (int(row["ply"]), row["prefix"])
                rows_by_key[key].append(
                    {
                        "game_id": row["game_id"],
                        "ply": int(row["ply"]),
                        "prefix": row["prefix"],
                        "move": row["move"],
                        "rank": int(row["rank"]),
                        "prob": float(row["prob"]),
                        "count": int(row["count"]),
                        "total_count": int(row["total_count"]),
                    }
                )
            except (KeyError, ValueError):
                continue

    for key in rows_by_key:
        rows_by_key[key].sort(key=lambda x: x["rank"])
    return rows_by_key


def choose_candidate(rows, strategy, rng):
    if strategy == "best":
        return rows[0]
    if strategy == "random":
        return rng.choice(rows)
    raise ValueError(f"Unsupported strategy: {strategy}")


def write_sample_csv(out_path, row, mode):
    prefix_moves = row["prefix"].split(" ") if row["prefix"] else []
    trajectory = " ".join(prefix_moves + [row["move"]])

    df = pd.DataFrame(
        {
            "game_id": [row["game_id"]],
            "ply": [row["ply"]],
            "prefix": [row["prefix"]],
            "last_move": [row["move"]],
            "trajectory": [trajectory],
            "prob": [row["prob"]],
            "rank": [row["rank"]],
            "count": [row["count"]],
            "total_count": [row["total_count"]],
            "mode": [mode],
        }
    )
    df.to_csv(out_path, index=False)


def resolve_mode_policy_dir(policy_root, mode):
    for rel_dir in MODE_TO_POLICY_DIR_CANDIDATES[mode]:
        candidate = os.path.join(policy_root, rel_dir)
        if os.path.isdir(candidate):
            return candidate, rel_dir
    tried = ", ".join(MODE_TO_POLICY_DIR_CANDIDATES[mode])
    raise RuntimeError(
        f"Missing policy directory for mode={mode}. "
        f"Tried under {policy_root}: {tried}"
    )


def build_mode_samples(
    policy_root,
    out_root,
    rank_min,
    rank_max,
    min_ply,
    max_ply,
    min_total_count,
    max_samples_per_mode,
    per_prefix,
    strategy,
    seed,
):
    if rank_min > rank_max:
        raise ValueError(f"rank-min must be <= rank-max, got {rank_min} > {rank_max}")

    rng = random.Random(seed)
    os.makedirs(out_root, exist_ok=True)

    for mode in MODE_TO_POLICY_DIR_CANDIDATES:
        in_dir, rel_dir = resolve_mode_policy_dir(policy_root, mode)

        mode_out_dir = os.path.join(out_root, mode)
        os.makedirs(mode_out_dir, exist_ok=True)
        meta_rows = []
        made = 0
        total_prefix_seen = 0

        for csv_path in iter_policy_files(in_dir):
            if made >= max_samples_per_mode:
                break

            rows_by_key = load_policy_rows(csv_path)
            total_prefix_seen += len(rows_by_key)
            for (ply, prefix), rows in sorted(rows_by_key.items()):
                if made >= max_samples_per_mode:
                    break
                if ply < min_ply or ply > max_ply:
                    continue
                if not rows:
                    continue
                if rows[0]["total_count"] < min_total_count:
                    continue

                candidates = [r for r in rows if rank_min <= r["rank"] <= rank_max]
                if not candidates:
                    continue

                take_n = min(per_prefix, len(candidates))
                selected = []
                if strategy == "best":
                    selected = candidates[:take_n]
                elif strategy == "random":
                    selected = rng.sample(candidates, take_n)
                else:
                    raise ValueError(f"Unsupported strategy: {strategy}")

                for row in selected:
                    out_path = os.path.join(mode_out_dir, f"{made:06d}.csv")
                    write_sample_csv(out_path, row, mode)
                    meta_rows.append(
                        {
                            "sample_id": f"{mode}_{made:06d}",
                            "mode": mode,
                            "source_csv": os.path.basename(csv_path),
                            "game_id": row["game_id"],
                            "ply": row["ply"],
                            "prefix": row["prefix"],
                            "last_move": row["move"],
                            "rank": row["rank"],
                            "prob": row["prob"],
                            "count": row["count"],
                            "total_count": row["total_count"],
                        }
                    )
                    made += 1
                    if made >= max_samples_per_mode:
                        break

        pd.DataFrame(meta_rows).to_csv(
            os.path.join(out_root, f"{mode}_meta.csv"),
            index=False,
        )
        print(
            f"[DONE] mode={mode} input_dir={rel_dir} made={made} "
            f"prefix_seen={total_prefix_seen} "
            f"rank=[{rank_min},{rank_max}] ply=[{min_ply},{max_ply}] "
            f"strategy={strategy} out={mode_out_dir}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build single-sample mode probing datasets from policy CSV folders."
    )
    parser.add_argument("--min-total-count", type=int, default=50)
    parser.add_argument("--max-samples-per-mode", type=int, default=5000)
    parser.add_argument("--per-prefix", type=int, default=1)
    parser.add_argument("--strategy", choices=["best", "random"], default="best")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    print(
        f"[FIXED] policy_root={FIXED_POLICY_ROOT}, out_root={FIXED_OUT_ROOT}, "
        f"rank=[{FIXED_RANK_MIN},{FIXED_RANK_MAX}], ply=[{FIXED_MIN_PLY},{FIXED_MAX_PLY}]"
    )
    build_mode_samples(
        policy_root=FIXED_POLICY_ROOT,
        out_root=FIXED_OUT_ROOT,
        rank_min=FIXED_RANK_MIN,
        rank_max=FIXED_RANK_MAX,
        min_ply=FIXED_MIN_PLY,
        max_ply=FIXED_MAX_PLY,
        min_total_count=args.min_total_count,
        max_samples_per_mode=args.max_samples_per_mode,
        per_prefix=args.per_prefix,
        strategy=args.strategy,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

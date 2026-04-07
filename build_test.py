#!/usr/bin/env python3
import argparse
import csv
import os
from collections import defaultdict


MODE_TO_POLICY_DIR = {
    "begin": "begin_policies",
    "inter": "inter_policies",
    "exp": "exp_policies",
}

DEFAULT_POLICY_ROOT = "/media/hail/HDD/HDD/game_policies"
DEFAULT_OUT_ROOT = "/home/hail/chess_pairs_test_1"
DEFAULT_EXCLUDE_ROOT = "/home/hail/chess_pairs_diff_2"
PRELOAD_N_FILES = 200000
PRESET_ORDER = ["exp", "inter", "begin"]
RUN_PRESETS = {
    "exp": {
        "anchor_mode": "exp",
        "b_modes": ["inter", "begin"],
        "max_anchor_groups": 100000,
        "out_subdir": "exp_test",
    },
    "inter": {
        "anchor_mode": "inter",
        "b_modes": ["exp", "begin"],
        "max_anchor_groups": 100000,
        "out_subdir": "inter_test",
    },
    "begin": {
        "anchor_mode": "begin",
        "b_modes": ["exp", "inter"],
        "max_anchor_groups": 100000,
        "out_subdir": "begin_test",
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-root", default=DEFAULT_POLICY_ROOT)
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    parser.add_argument("--min-ply", type=int, default=3)
    parser.add_argument("--max-ply", type=int, default=20)
    parser.add_argument("--min-total-pos", type=int, default=20)
    parser.add_argument("--b-min-rank", type=int, default=2)
    parser.add_argument("--exclude-root", default=DEFAULT_EXCLUDE_ROOT)
    return parser.parse_args()


def resolve_mode_dir(policy_root, mode):
    candidate = os.path.join(policy_root, MODE_TO_POLICY_DIR[mode])
    if os.path.isdir(candidate):
        return candidate
    raise RuntimeError(f"Missing policy dir for mode={mode}: {candidate}")


def load_policy_file(path):
    rows_by_key = defaultdict(list)
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                key = (int(row["ply"]), row["prefix"])
                rows_by_key[key].append(
                    {
                        "move": row["move"],
                        "rank": int(row["rank"]),
                        "count": int(row["count"]),
                        "total": int(row["total_count"]),
                        "prob": float(row["prob"]),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    for key in rows_by_key:
        rows_by_key[key].sort(key=lambda x: x["rank"])
    return rows_by_key


def load_excluded_trajectories(exclude_dirs):
    used = set()
    for dir_path in exclude_dirs:
        dataA = os.path.join(dir_path, "dataA")
        if not os.path.isdir(dataA):
            continue
        for fname in sorted(os.listdir(dataA)):
            if not fname.endswith(".csv"):
                continue
            try:
                with open(os.path.join(dataA, fname), "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        traj = row.get("trajectory", "").strip()
                        if traj:
                            used.add(traj)
            except OSError:
                continue
    return used


def preload_b_lookup(mode_dir, n_files=PRELOAD_N_FILES):
    lookup = {}
    all_files = sorted(name for name in os.listdir(mode_dir) if name.endswith(".csv"))
    sample = all_files[:n_files]
    print(f"[INFO] preloading {len(sample)} files from {os.path.basename(mode_dir)}")
    for fname in sample:
        for key, rows in load_policy_file(os.path.join(mode_dir, fname)).items():
            if key not in lookup:
                lookup[key] = rows
    print(f"[INFO] loaded {len(lookup)} unique positions")
    return lookup


def is_target_ply(ply, min_ply, max_ply):
    return min_ply <= ply <= max_ply


def build_trajectory(prefix, move):
    parts = prefix.split(" ") if prefix else []
    return " ".join(parts + [move])


def prepare_csv_dir(dir_path):
    os.makedirs(dir_path, exist_ok=True)
    for name in os.listdir(dir_path):
        if name.endswith(".csv"):
            os.remove(os.path.join(dir_path, name))


def write_single_row_csv(out_path, fieldnames, row):
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)


def pick_rank1(rows):
    for row in rows:
        if row["rank"] == 1:
            return row
    return None


def pick_non_rank1(rows, min_rank, banned_move):
    for row in rows:
        if row["rank"] < min_rank:
            continue
        if row["move"] == banned_move:
            continue
        return row
    return None


def build_rows(args):
    import random
    random.seed(42)
    for preset_name in PRESET_ORDER:
        build_rows_for_preset(args, preset_name)


def build_rows_for_preset(args, preset_name):
    preset = RUN_PRESETS[preset_name]
    anchor_mode = preset["anchor_mode"]
    b_modes = [mode for mode in preset["b_modes"] if mode != anchor_mode]
    max_anchor_groups = preset["max_anchor_groups"]

    out_dir = os.path.join(args.out_root, preset["out_subdir"])
    dataA_dir = os.path.join(out_dir, "dataA")
    dataB_dir = os.path.join(out_dir, "dataB")
    prepare_csv_dir(dataA_dir)
    prepare_csv_dir(dataB_dir)

    anchor_dir = resolve_mode_dir(args.policy_root, anchor_mode)

    # 학습에 사용된 trajectory 로드 (chess_pairs_diff_2/{mode}_vs_merged* 전체)
    exclude_dirs = []
    for name in sorted(os.listdir(args.exclude_root)):
        if name.startswith(f"{anchor_mode}_vs_merged"):
            exclude_dirs.append(os.path.join(args.exclude_root, name))
    excluded_trajectories = load_excluded_trajectories(exclude_dirs)
    print(f"[INFO] preset={preset_name} excluded trajectories: {len(excluded_trajectories)}")

    b_lookups = {}
    for mode in b_modes:
        mode_dir = resolve_mode_dir(args.policy_root, mode)
        b_lookups[mode] = preload_b_lookup(mode_dir)

    pair_fields = ["game_id", "ply", "prefix", "last_move", "trajectory", "label", "prob"]

    all_files = sorted(name for name in os.listdir(anchor_dir) if name.endswith(".csv"))
    print(f"[INFO] preset={preset_name} anchor files: {len(all_files)}")

    import random
    seen_A = set()
    seen_B = set()
    rows_A = []
    rows_B = []

    for fname in all_files:
        if len(rows_A) >= max_anchor_groups:
            break

        anchor_map = load_policy_file(os.path.join(anchor_dir, fname))

        for ply, prefix in sorted(anchor_map.keys()):
            if len(rows_A) >= max_anchor_groups:
                break
            if not is_target_ply(ply, args.min_ply, args.max_ply):
                continue

            anchor_rows = anchor_map[(ply, prefix)]
            if not anchor_rows or anchor_rows[0]["total"] < args.min_total_pos:
                continue

            anchor_pick = pick_rank1(anchor_rows)
            if anchor_pick is None:
                continue

            anchor_trajectory = build_trajectory(prefix, anchor_pick["move"])
            if anchor_trajectory in excluded_trajectories:
                continue
            if anchor_trajectory in seen_A:
                continue

            b_valid = False
            for mode in b_modes:
                other_rows = b_lookups[mode].get((ply, prefix), [])
                if not other_rows or other_rows[0]["total"] < args.min_total_pos:
                    continue
                b_pick = pick_non_rank1(other_rows, args.b_min_rank, anchor_pick["move"])
                if b_pick is None:
                    continue
                b_trajectory = build_trajectory(prefix, b_pick["move"])
                if b_trajectory in seen_B:
                    continue
                rows_B.append({
                    "game_id":    f"{anchor_mode}_{mode}_B",
                    "ply":        ply,
                    "prefix":     prefix,
                    "last_move":  b_pick["move"],
                    "trajectory": b_trajectory,
                    "label":      0,
                    "prob":       b_pick["prob"],
                })
                seen_B.add(b_trajectory)
                b_valid = True

            if not b_valid:
                continue

            rows_A.append({
                "game_id":    f"{anchor_mode}_A",
                "ply":        ply,
                "prefix":     prefix,
                "last_move":  anchor_pick["move"],
                "trajectory": anchor_trajectory,
                "label":      1,
                "prob":       anchor_pick["prob"],
            })
            seen_A.add(anchor_trajectory)

    random.shuffle(rows_A)
    random.shuffle(rows_B)

    for i, row in enumerate(rows_A):
        write_single_row_csv(
            os.path.join(dataA_dir, f"{i:06d}.csv"), pair_fields, row
        )
    for i, row in enumerate(rows_B):
        write_single_row_csv(
            os.path.join(dataB_dir, f"{i:06d}.csv"), pair_fields, row
        )

    print(
        f"[DONE] preset={preset_name} dataA={len(rows_A)} dataB={len(rows_B)} "
        f"dataA_dir={dataA_dir} dataB_dir={dataB_dir}"
    )


def main():
    args = parse_args()
    build_rows(args)


if __name__ == "__main__":
    main()

import csv
import os
from collections import defaultdict

import pandas as pd

POLICY_ROOT = "/media/hail/HDD/HDD/game_policies"
OUT_ROOT = "/media/hail/HDD/HDD/chess_pairs_diff" 

MODE_PAIRS = [
    ("exp", "inter"),   
    ("exp", "begin"),
    ("inter","begin"),
    ("inter","exp"),
    ("begin","exp"),
    ("begin","inter")
]

PREFERRED_RANKS_A = {1}

MIN_TOTAL_POS = 20
MAX_PAIRS = 200000
ONLY_PLY = None  
MIN_PLY = 3   
MAX_PLY = 20

MODE_TO_DIR = {
    "begin": "begin_policies",
    "inter": "inter_policies",
    "exp": "exp_policies",
}


def is_target_ply(ply):
    if ONLY_PLY is not None:
        return ply == ONLY_PLY
    return MIN_PLY <= ply <= MAX_PLY


def load_policy_file(path):
    rows_by_key = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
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
    for key in rows_by_key:
        rows_by_key[key].sort(key=lambda x: x["rank"])
    return rows_by_key


def write_traj_csv(out_path, game_id, ply, prefix_str, prefix_moves, last_move, label, last_prob):
    moves = list(prefix_moves) + [last_move]
    trajectory = " ".join(moves)
    df = pd.DataFrame(
        {
            "game_id": [game_id],
            "ply": [ply],
            "prefix": [prefix_str],
            "last_move": [last_move],
            "trajectory": [trajectory],
            "label": [label],
            "prob": [last_prob],
        }
    )
    df.to_csv(out_path, index=False)


def assert_same_prefix(prefix_a, prefix_b):
    if len(prefix_a) != len(prefix_b):
        raise ValueError("A/B prefix lengths are different")
    if prefix_a != prefix_b:
        raise ValueError("A/B prefix mismatch")


def assert_valid_pair_trajectories(traj_a, traj_b):
    if len(traj_a) != len(traj_b):
        raise ValueError("A/B trajectory lengths are different")
    if len(traj_a) < 1:
        raise ValueError("trajectory is empty")


def build_for_mode_pair(mode_a, mode_b):
    in_a = os.path.join(POLICY_ROOT, MODE_TO_DIR[mode_a])
    in_b = os.path.join(POLICY_ROOT, MODE_TO_DIR[mode_b])
    if not os.path.isdir(in_a) or not os.path.isdir(in_b):
        raise RuntimeError(f"missing input dirs: {in_a} or {in_b}")

    pair_dir = f"{mode_a}_vs_{mode_b}"
    out_dir = os.path.join(OUT_ROOT, pair_dir)
    out1 = os.path.join(out_dir, "dataA")
    out2 = os.path.join(out_dir, "dataB")
    os.makedirs(out1, exist_ok=True)
    os.makedirs(out2, exist_ok=True)

    pair_meta_path = os.path.join(out_dir, "pair_meta.csv")
    move_stats_path = os.path.join(out_dir, "move_stats.csv")
    files = sorted(f for f in os.listdir(in_a) if f.endswith(".csv"))
    made = 0

    with open(pair_meta_path, "w", newline="", encoding="utf-8") as pmf, open(
        move_stats_path, "w", newline="", encoding="utf-8"
    ) as msf:
        pair_meta_writer = csv.writer(pmf)
        pair_meta_writer.writerow(
            [
                "pair_id", "ply", "prefix", 
                "last_move_A", "last_prob_A", 
                "last_move_B", "last_prob_B", 
                "label_A", "label_B", "mode_a", "mode_b",
            ]
        )

        move_stats_writer = csv.writer(msf)
        move_stats_writer.writerow(
            ["pair_id", "ply", "prefix", "move", "count", "total_count", "rank", "prob", "mode"]
        )

        for fname in files:
            if made >= MAX_PAIRS:
                break
            path_a = os.path.join(in_a, fname)
            path_b = os.path.join(in_b, fname)
            
            if not os.path.exists(path_b):
                continue

            map_a = load_policy_file(path_a)
            map_b = load_policy_file(path_b)
            keys = sorted(set(map_a.keys()) & set(map_b.keys()))

            for ply, prefix_str in keys:
                if made >= MAX_PAIRS:
                    break
                if not is_target_ply(ply):
                    continue

                moves_a = map_a[(ply, prefix_str)] 
                moves_b = map_b[(ply, prefix_str)] 
                
                if not moves_a or not moves_b:
                    continue

                total_a = moves_a[0]["total"]
                total_b = moves_b[0]["total"]
                if total_a < MIN_TOTAL_POS or total_b < MIN_TOTAL_POS:
                    continue

                preferred_candidates = [m for m in moves_a if m["rank"] in PREFERRED_RANKS_A]
                if not preferred_candidates:
                    continue

                prefix_moves = prefix_str.split(" ") if prefix_str else []

                for pick_a in preferred_candidates:
                    if made >= MAX_PAIRS:
                        break

                    weaker_candidates = [
                        m for m in moves_b
                        if m["rank"] > pick_a["rank"] and m["move"] != pick_a["move"]
                    ]
                    if not weaker_candidates:
                        continue

                    for pick_b in weaker_candidates:
                        if made >= MAX_PAIRS:
                            break

                        move_A = pick_a["move"]
                        move_B = pick_b["move"]
                        pair_id = f"{mode_a}_{mode_b}_{made:06d}"
                        prob_A = pick_a["prob"]
                        prob_B = pick_b["prob"]

                        traj_a = prefix_moves + [move_A]
                        traj_b = prefix_moves + [move_B]
                        assert_same_prefix(traj_a[:-1], traj_b[:-1])
                        assert_valid_pair_trajectories(traj_a, traj_b)

                        write_traj_csv(
                            os.path.join(out1, f"{made:06d}.csv"),
                            f"{pair_id}_A",
                            ply,
                            prefix_str,
                            prefix_moves,
                            move_A,
                            1,
                            prob_A,
                        )

                        write_traj_csv(
                            os.path.join(out2, f"{made:06d}.csv"),
                            f"{pair_id}_B",
                            ply,
                            prefix_str,
                            prefix_moves,
                            move_B,
                            0,
                            prob_B,
                        )

                        pair_meta_writer.writerow(
                            [
                                pair_id, ply, prefix_str,
                                move_A, prob_A,
                                move_B, prob_B,
                                1, 0, mode_a, mode_b,
                            ]
                        )

                        for m in moves_a:
                            move_stats_writer.writerow(
                                [pair_id, ply, prefix_str, m["move"], m["count"], m["total"], m["rank"], m["prob"], mode_a]
                            )
                        for m in moves_b:
                            move_stats_writer.writerow(
                                [pair_id, ply, prefix_str, m["move"], m["count"], m["total"], m["rank"], m["prob"], mode_b]
                            )

                        made += 1

    print(
        f"[DONE] made={made}, out={out_dir}, mode_a={mode_a}, mode_b={mode_b}, "
        f"only_ply={ONLY_PLY}, ply_range=[{MIN_PLY},{MAX_PLY}]"
    )

def main():
    for mode_a, mode_b in MODE_PAIRS:
        if mode_a not in MODE_TO_DIR or mode_b not in MODE_TO_DIR:
            raise ValueError(f"Invalid mode pair: {(mode_a, mode_b)}")
        print(f"Starting pairs for {mode_a} vs {mode_b}...")
        build_for_mode_pair(mode_a, mode_b)

if __name__ == "__main__":
    main()

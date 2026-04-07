#!/usr/bin/env python3
import os
import argparse

from game_policy_build_csv import build_game_policies_csv, DEFAULT_SPEEDS


# Keep the same default paths as game_policy_build_csv.py
DEFAULT_INPUT_ROOT = "/media/hail/HDD/HDD"
DEFAULT_OUT_ROOT = "/media/hail/HDD/HDD/game_policies"


def main():
    parser = argparse.ArgumentParser(
        description="Run game policy build for expert(exp) mode only."
    )
    parser.add_argument(
        "--input-root",
        type=str,
        default=DEFAULT_INPUT_ROOT,
        help="Root directory that contains the exp folder (default kept from game_policy_build_csv.py).",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default=DEFAULT_OUT_ROOT,
        help="Output root directory.",
    )
    parser.add_argument("--max-ply", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=None)
    args = parser.parse_args()

    input_path = os.path.join(args.input_root, "exp")

    build_game_policies_csv(
        input_csv=input_path,
        out_root=args.out_root,
        mode_filter=["exp"],
        speeds=DEFAULT_SPEEDS,
        col_ply="move_ply",
        max_games=None,
        max_ply=args.max_ply,
        resume=args.resume,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
    )


if __name__ == "__main__":
    main()

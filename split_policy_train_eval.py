import argparse
import shutil
from pathlib import Path


MODE_TO_DIRNAME = {
    "beginner": ("begin_policy", "begin_policies"),
    "intermediate": ("inter_policy", "inter_policies", "intermediate_policy"),
    "expert": ("exp_policy", "exp_policies"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split policy CSV directories into train/eval by file."
    )
    parser.add_argument(
        "--policy-root",
        type=str,
        default="/media/hail/HDD/HDD/game_policies",
        help="Root that contains mode policy directories.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="/home/hail/chess_policy_split",
        help="Root where train/eval directories will be created.",
    )
    parser.add_argument(
        "--eval-ratio",
        type=float,
        default=0.1,
        help="Fraction of files to place in eval split.",
    )
    parser.add_argument(
        "--copy-mode",
        choices=["copy", "symlink"],
        default="copy",
        help="Whether to copy files or create symlinks.",
    )
    parser.add_argument(
        "--modes",
        nargs="*",
        choices=["beginner", "intermediate", "expert"],
        default=["beginner", "intermediate", "expert"],
    )
    return parser.parse_args()


def resolve_mode_dir(policy_root, mode):
    root = Path(policy_root)
    tried = []
    for name in MODE_TO_DIRNAME[mode]:
        candidate = root / name
        tried.append(str(candidate))
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Missing policy dir for mode={mode}. Tried: {tried}")


def reset_dir(path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def list_csv_files(path):
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix == ".csv")


def materialize_file(src, dst, copy_mode):
    if copy_mode == "copy":
        shutil.copy2(src, dst)
    elif copy_mode == "symlink":
        dst.symlink_to(src)
    else:
        raise ValueError(f"Unsupported copy_mode: {copy_mode}")


def split_mode(mode, src_dir, output_root, eval_ratio, copy_mode):
    files = list_csv_files(src_dir)
    total = len(files)
    eval_count = int(total * eval_ratio)
    train_count = total - eval_count

    train_dir = Path(output_root) / "train" / mode
    eval_dir = Path(output_root) / "eval" / mode
    reset_dir(train_dir)
    reset_dir(eval_dir)

    train_files = files[:train_count]
    eval_files = files[train_count:]

    for src in train_files:
        materialize_file(src, train_dir / src.name, copy_mode)
    for src in eval_files:
        materialize_file(src, eval_dir / src.name, copy_mode)

    print(
        f"[{mode}] total={total} train={len(train_files)} eval={len(eval_files)} "
        f"src={src_dir} train_dir={train_dir} eval_dir={eval_dir}"
    )


def main():
    args = parse_args()
    for mode in args.modes:
        src_dir = resolve_mode_dir(args.policy_root, mode)
        split_mode(
            mode=mode,
            src_dir=src_dir,
            output_root=args.output_root,
            eval_ratio=args.eval_ratio,
            copy_mode=args.copy_mode,
        )


if __name__ == "__main__":
    main()

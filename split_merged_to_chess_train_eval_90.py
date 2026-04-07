# split *_vs_merged into 90% chess_train and 10% chess_eval
import shutil
from pathlib import Path


TRAIN_SPLIT_RATIO = 0.9

MODE_CONFIG = {
    "begin": {
        "src_base": Path("/home/hail/chess_pairs_diff_2/begin_vs_merged"),
        "dest_train_base": Path("/home/hail/chess_train/begin_vs_merged"),
        "dest_eval_base": Path("/home/hail/chess_eval/begin_vs_merged"),
    },
    "inter": {
        "src_base": Path("/home/hail/chess_pairs_diff_2/inter_vs_merged"),
        "dest_train_base": Path("/home/hail/chess_train/inter_vs_merged"),
        "dest_eval_base": Path("/home/hail/chess_eval/inter_vs_merged"),
    },
    "exp": {
        "src_base": Path("/home/hail/chess_pairs_diff_2/exp_vs_merged"),
        "dest_train_base": Path("/home/hail/chess_train/exp_vs_merged"),
        "dest_eval_base": Path("/home/hail/chess_eval/exp_vs_merged"),
    },
}


def ensure_dirs(base: Path) -> None:
    (base / "dataA").mkdir(parents=True, exist_ok=True)
    (base / "dataB").mkdir(parents=True, exist_ok=True)


def reset_dirs(base: Path) -> None:
    if base.exists():
        shutil.rmtree(base)
    ensure_dirs(base)


def list_csv_files(data_dir: Path) -> list[str]:
    return sorted(
        path.name for path in data_dir.iterdir()
        if path.is_file() and path.suffix == ".csv"
    )


def copy_files(files: list[str], src_a_dir: Path, src_b_dir: Path, dest_base: Path, desc: str) -> None:
    copied = 0
    skipped = 0

    for filename in files:
        src_a = src_a_dir / filename
        src_b = src_b_dir / filename
        dest_a = dest_base / "dataA" / filename
        dest_b = dest_base / "dataB" / filename

        if src_a.exists() and src_b.exists():
            shutil.copy2(src_a, dest_a)
            shutil.copy2(src_b, dest_b)
            copied += 1
        else:
            print(f"[WARN] 짝이 맞지 않는 파일 발견: {filename}")
            skipped += 1

    print(f"[{desc}] copied={copied}, skipped={skipped}, dest={dest_base}")


def process_mode(mode: str, src_base: Path, dest_train_base: Path, dest_eval_base: Path) -> None:
    print(f"\n=== mode={mode} ===")

    src_data_a_dir = src_base / "dataA"
    src_data_b_dir = src_base / "dataB"

    if not src_data_a_dir.is_dir():
        raise RuntimeError(f"Missing source dir: {src_data_a_dir}")
    if not src_data_b_dir.is_dir():
        raise RuntimeError(f"Missing source dir: {src_data_b_dir}")

    reset_dirs(dest_train_base)
    reset_dirs(dest_eval_base)

    file_list = list_csv_files(src_data_a_dir)
    total_files = len(file_list)
    split_idx = int(total_files * TRAIN_SPLIT_RATIO)

    train_files = file_list[:split_idx]
    eval_files = file_list[split_idx:]

    print(f"총 파일 수: {total_files}")
    print(f"chess_train 90%: {len(train_files)}")
    print(f"chess_eval 10%: {len(eval_files)}")

    copy_files(train_files, src_data_a_dir, src_data_b_dir, dest_train_base, f"{mode} chess_train")
    copy_files(eval_files, src_data_a_dir, src_data_b_dir, dest_eval_base, f"{mode} chess_eval")


def main() -> None:
    for mode, cfg in MODE_CONFIG.items():
        process_mode(
            mode=mode,
            src_base=cfg["src_base"],
            dest_train_base=cfg["dest_train_base"],
            dest_eval_base=cfg["dest_eval_base"],
        )


if __name__ == "__main__":
    main()

# no swap tran+ 10% eval data 
import shutil
from pathlib import Path


SPLIT_RATIO = 0.1

MODE_CONFIG = {
    "begin": {
        "src_base": Path("/media/hail/HDD/HDD/chess_pairs_diff_2/begin_vs_merged"),
        "train_base": Path("/media/hail/HDD/HDD/chess_pairs_same_4/begin_noswap"),
        "dest_aug_base": Path("/media/hail/HDD/HDD/chess_pairs_same_4/begin_noswap_2"),
        "dest_90_base": Path("/media/hail/HDD/HDD/chess_pairs_diff_2/begin_vs_merged_2"),
    },
    "inter": {
        "src_base": Path("/media/hail/HDD/HDD/chess_pairs_diff_2/inter_vs_merged"),
        "train_base": Path("/media/hail/HDD/HDD/chess_pairs_same_4/inter_noswap"),
        "dest_aug_base": Path("/media/hail/HDD/HDD/chess_pairs_same_4/inter_noswap_2"),
        "dest_90_base": Path("/media/hail/HDD/HDD/chess_pairs_diff_2/inter_vs_merged_2"),
    },
    "exp": {
        "src_base": Path("/media/hail/HDD/HDD/chess_pairs_diff_2/exp_vs_merged"),
        "train_base": Path("/media/hail/HDD/HDD/chess_pairs_same_4/exp_noswap"),
        "dest_aug_base": Path("/media/hail/HDD/HDD/chess_pairs_same_4/exp_noswap_2"),
        "dest_90_base": Path("/media/hail/HDD/HDD/chess_pairs_diff_2/exp_vs_merged_2"),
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
        f.name for f in data_dir.iterdir()
        if f.is_file() and f.suffix == ".csv"
    )


def next_output_index(dest_base: Path) -> int:
    data_a_dir = dest_base / "dataA"
    existing = []
    for path in data_a_dir.iterdir():
        if not path.is_file() or path.suffix != ".csv":
            continue
        try:
            existing.append(int(path.stem))
        except ValueError:
            continue
    if not existing:
        return 0
    return max(existing) + 1


def append_files(files: list[str], src_a_dir: Path, src_b_dir: Path, dest_base: Path, desc: str) -> None:
    copied = 0
    skipped = 0
    out_index = next_output_index(dest_base)

    for filename in files:
        src_a = src_a_dir / filename
        src_b = src_b_dir / filename
        out_name = f"{out_index:06d}.csv"
        dest_a = dest_base / "dataA" / out_name
        dest_b = dest_base / "dataB" / out_name

        if src_a.exists() and src_b.exists():
            shutil.copy2(src_a, dest_a)
            shutil.copy2(src_b, dest_b)
            copied += 1
            out_index += 1
        else:
            print(f"[WARN] 짝이 맞지 않는 파일 발견: {filename}")
            skipped += 1

    print(f"[{desc}] appended={copied}, skipped={skipped}, dest={dest_base}")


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


def clone_train_base(train_base: Path, dest_aug_base: Path, desc: str) -> None:
    src_data_a_dir = train_base / "dataA"
    src_data_b_dir = train_base / "dataB"

    if not src_data_a_dir.is_dir():
        raise RuntimeError(f"Missing train dir: {src_data_a_dir}")
    if not src_data_b_dir.is_dir():
        raise RuntimeError(f"Missing train dir: {src_data_b_dir}")

    reset_dirs(dest_aug_base)
    train_files = list_csv_files(src_data_a_dir)
    copy_files(train_files, src_data_a_dir, src_data_b_dir, dest_aug_base, desc)


def process_mode(mode: str, src_base: Path, train_base: Path, dest_aug_base: Path, dest_90_base: Path) -> None:
    print(f"\n=== mode={mode} ===")

    src_data_a_dir = src_base / "dataA"
    src_data_b_dir = src_base / "dataB"

    if not src_data_a_dir.is_dir():
        raise RuntimeError(f"Missing source dir: {src_data_a_dir}")
    if not src_data_b_dir.is_dir():
        raise RuntimeError(f"Missing source dir: {src_data_b_dir}")

    clone_train_base(train_base, dest_aug_base, f"{mode} train clone")
    reset_dirs(dest_90_base)

    file_list = list_csv_files(src_data_a_dir)
    total_files = len(file_list)
    split_idx = int(total_files * SPLIT_RATIO)

    files_10_percent = file_list[:split_idx]
    files_90_percent = file_list[split_idx:]

    print(f"총 파일 수: {total_files}")
    print(f"앞 10% 추출: {len(files_10_percent)}")
    print(f"나머지 90%: {len(files_90_percent)}")

    append_files(files_10_percent, src_data_a_dir, src_data_b_dir, dest_aug_base, f"{mode} 10%")
    copy_files(files_90_percent, src_data_a_dir, src_data_b_dir, dest_90_base, f"{mode} 90%")


def main() -> None:
    for mode, cfg in MODE_CONFIG.items():
        process_mode(
            mode=mode,
            src_base=cfg["src_base"],
            train_base=cfg["train_base"],
            dest_aug_base=cfg["dest_aug_base"],
            dest_90_base=cfg["dest_90_base"],
        )


if __name__ == "__main__":
    main()

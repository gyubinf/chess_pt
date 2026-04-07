#!/usr/bin/env python3
import argparse
import csv
import os
import tempfile


MODE_TO_ELO_SET = {
    "begin": "400,1000,1200",
    "intermediate": "1400,1600,1800",
    "exp": "2000,2200,2500",
}

MODE_TO_ELO = {
    "begin": 1000,
    "intermediate": 1600,
    "exp": 2200,
}


def detect_mode_from_path(path):
    parts = path.replace("\\", "/").split("/")
    for p in parts:
        if p == "begin_policy":
            return "begin"
        if p == "intermediate_policy":
            return "intermediate"
        if p == "exp_policy":
            return "exp"
    return None


def backfill_csv(path, mode, dry_run=False):
    with open(path, "r", encoding="utf-8", newline="") as rf:
        reader = csv.DictReader(rf)
        if not reader.fieldnames:
            return False, "empty_header"

        has_mode = "mode" in reader.fieldnames
        has_elo_set = "elo_set" in reader.fieldnames
        has_elo_rating = "elo_rating" in reader.fieldnames
        if has_mode and has_elo_set and has_elo_rating:
            return False, "already"

        new_fields = list(reader.fieldnames)
        if not has_mode:
            new_fields.append("mode")
        if not has_elo_set:
            new_fields.append("elo_set")
        if not has_elo_rating:
            new_fields.append("elo_rating")

        if dry_run:
            return True, "would_update"

        dname = os.path.dirname(path) or "."
        fd, tmp_path = tempfile.mkstemp(prefix=".tmp_policy_", suffix=".csv", dir=dname)
        os.close(fd)
        try:
            with open(tmp_path, "w", encoding="utf-8", newline="") as wf:
                writer = csv.DictWriter(wf, fieldnames=new_fields)
                writer.writeheader()
                for row in reader:
                    row["mode"] = mode
                    row["elo_set"] = MODE_TO_ELO_SET[mode]
                    row["elo_rating"] = MODE_TO_ELO[mode]
                    writer.writerow(row)
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
    return True, "updated"


def iter_policy_csvs(policy_root):
    for mode_dir in ("begin_policy", "intermediate_policy", "exp_policy"):
        abs_dir = os.path.join(policy_root, mode_dir)
        if not os.path.isdir(abs_dir):
            continue
        for name in os.listdir(abs_dir):
            if name.endswith(".csv"):
                yield os.path.join(abs_dir, name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy-root",
        type=str,
        default="/media/hail/HDD/HDD/game_policies",
        help="Root that contains begin_policy/intermediate_policy/exp_policy",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    total = 0
    updated = 0
    skipped = 0
    for path in iter_policy_csvs(args.policy_root):
        total += 1
        mode = detect_mode_from_path(path)
        if mode is None:
            skipped += 1
            continue
        changed, status = backfill_csv(path, mode, dry_run=args.dry_run)
        if changed:
            updated += 1
        elif status in ("already", "empty_header"):
            skipped += 1

    print(
        f"[DONE] total={total}, updated={updated}, skipped={skipped}, "
        f"dry_run={args.dry_run}, root={args.policy_root}"
    )


if __name__ == "__main__":
    main()


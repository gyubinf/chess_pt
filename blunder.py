import csv
import os

input_dir = "/mnt/HDD/HDD/for_blunder"   # CSV 모여있는 폴더

files = sorted([f for f in os.listdir(input_dir) if f.endswith(".csv")])
valid_files = []   # blunder 존재하는 파일만 저장

for filename in files:
    file_path = os.path.join(input_dir, filename)

    with open(file_path, newline='', encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # blunder 존재 여부 확인
    blunder_index = None
    for idx, row in enumerate(rows):
        if row.get("is_blunder_cp", "").strip().lower() == "true":
            blunder_index = idx
            break

    # True가 없는 경우 → 파일 삭제
    if blunder_index is None:
        print(f"[DELETE] {filename}  → 블런더 없음 → 삭제")
        os.remove(file_path)
        continue

    # blunder까지 남기고 덮어쓰기
    new_rows = rows[: blunder_index + 1]  # blunder 위치 포함

    with open(file_path, "w", newline='', encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=new_rows[0].keys())
        writer.writeheader()
        writer.writerows(new_rows)

    valid_files.append(filename)
    print(f"[TRIMMED] {filename} → {len(new_rows)} rows 남음 (blunder 포함)")

print(f"\n[STEP 1 DONE] blunder 있는 게임 수: {len(valid_files)}")

# ------------------------------
# 파일명 새로 정렬 0.csv ~ N.csv
# ------------------------------
final_files = sorted([f for f in os.listdir(input_dir) if f.endswith(".csv")])

for new_idx, filename in enumerate(final_files):
    old_path = os.path.join(input_dir, filename)
    new_path = os.path.join(input_dir, f"{new_idx}.csv")
    os.rename(old_path, new_path)
    print(f"[RENAME] {filename} → {new_idx}.csv")

print("\n=== WORK COMPLETED ===")

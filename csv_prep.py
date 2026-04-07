import csv
from tqdm import tqdm

files = [
    "/home/hail/Downloads/lichess_db_standard_rated_2019-01.csv",
    "/home/hail/Downloads/lichess_db_standard_rated_2019-02.csv",
    "/home/hail/Downloads/lichess_db_standard_rated_2019-03.csv",
    "/home/hail/Downloads/lichess_db_standard_rated_2019-04.csv",
    "/home/hail/Downloads/lichess_db_standard_rated_2019-10.csv",
    "/home/hail/Downloads/lichess_db_standard_rated_2019-11.csv",
    "/home/hail/Downloads/lichess_db_standard_rated_2019-12.csv",
    "/mnt/HDD/HDD/trn.csv",
    "/mnt/HDD/lichess_db_standard_rated_2019-07.csv"

]

output = "/mnt/HDD/HDD/tune.csv"

with open(files[0], "r", encoding="utf-8") as f_in, \
     open(output, "w", encoding="utf-8", newline="") as f_out:

    header = f_in.readline()
    f_out.write(header)

    total_lines = sum(1 for _ in f_in)
    f_in.seek(0)
    next(f_in)
    for line in tqdm(f_in, total=total_lines, desc=f"Merging {files[0]}"):
        f_out.write(line)

for file in files[1:]:
    with open(file, "r", encoding="utf-8") as f_in:
        total_lines = sum(1 for _ in f_in) - 1

    with open(file, "r", encoding="utf-8") as f_in, \
         open(output, "a", encoding="utf-8", newline="") as f_out:
        next(f_in)

        for line in tqdm(f_in, total=total_lines, desc=f"Merging {file}"):
            f_out.write(line)

import os
import random
import shutil

base_dir = "/mnt/HDD/HDD/"
expert_dir = os.path.join(base_dir, "exp")
intermediate_dir = os.path.join(base_dir, "inter")
beginner_dir = os.path.join(base_dir, "begin")

mixed_dir = os.path.join(base_dir, "mixed_")
mix_pairs = {
    "exp_int_": [expert_dir, intermediate_dir],
    "int_beg_": [intermediate_dir, beginner_dir],
    "exp_beg_": [expert_dir, beginner_dir]
}

os.makedirs(mixed_dir, exist_ok=True)
for name in mix_pairs.keys():
    os.makedirs(os.path.join(mixed_dir, name), exist_ok=True)


def mix_and_copy(pair_dirs, save_dir):
    files = []
    for d in pair_dirs:
        files += [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".csv")]

    random.shuffle(files)

    for i, src in enumerate(files):
        dst = os.path.join(save_dir, f"{i}.csv")
        shutil.copy2(src, dst)

for name, dirs in mix_pairs.items():
    print(f"Processing {name}...")
    save_path = os.path.join(mixed_dir, name)
    mix_and_copy(dirs, save_path)

print("done")

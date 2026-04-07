import csv
import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import wandb

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, os.path.dirname(__file__))

import chess
from JaxPref.chess_convert import (
    get_board_features,
    get_lc0_input_planes,
    stack_observations,
)
from JaxPref.jax_utils import batch_to_jax
from JaxPref.utils import set_random_seed


WANDB_PROJECT = "pf_test"
WANDB_ENTITY  = "hails"
BATCH_SIZE    = 64
MAX_COUNT     = 0
LEN_QUERY     = 4
SEED          = 5

BASE = "/home/hail/Desktop/chess_pt/JaxPref/reward_model/chess/PrefTransformer"
DATA = "/home/hail/chess_pairs_test_1"

EVAL_CONFIGS = [
   {
       "model_path": f"{BASE}/beginner_eval_nopair/s5/best_model.pkl",
       "dataA_dir":  f"{DATA}/begin_test/dataA",
       "dataB_dir":  f"{DATA}/begin_test/dataB",
       "run_name":   "begin_s5",
   },
#   {
#       "model_path": f"{BASE}/intermediate_eval_nopair/s5/best_model.pkl",
#       "dataA_dir":  f"{DATA}/inter_test/dataA",
#       "dataB_dir":  f"{DATA}/inter_test/dataB",
#       "run_name":   "inter_s5",
#   },
#    {
#         "model_path": f"{BASE}//expert_eval_nopair/s5/best_model.pkl",
#         "dataA_dir":  f"{DATA}/exp_test/dataA",
#         "dataB_dir":  f"{DATA}/exp_test/dataB",
#         "run_name":   "exp_s5",
#     },
]

SPECIAL_ACTION_ID = 0


def uci_move_to_index(move):
    return 64 * move.from_square + move.to_square + 1


def encode_action(actions, num_classes=4672):
    actions = np.asarray(actions, dtype=np.int32)
    one_hot = np.zeros((len(actions), num_classes), dtype=np.float32)
    valid_mask = actions > 0
    valid_idx = actions[valid_mask] - 1
    one_hot[np.where(valid_mask)[0], valid_idx] = 1.0
    return one_hot


def encode_trajectory(trajectory_str):
    moves = [chess.Move.from_uci(m) for m in trajectory_str.strip().split()]
    board = chess.Board()
    states, obs_list, act_list = [], [], []

    for t, move in enumerate(moves):
        states.append(get_board_features(board))
        obs_list.append(get_lc0_input_planes(
            stack_observations(states[: t + 1], history_size=8)
        ))
        act_list.append(uci_move_to_index(move))
        board.push(move)

    obs_array = np.array(obs_list, dtype=np.float32)
    act_array = np.array(act_list, dtype=np.int32)
    original_length = len(moves)

    if original_length > LEN_QUERY:
        obs_array = obs_array[-LEN_QUERY:]
        act_array = act_array[-LEN_QUERY:]
        timesteps = np.arange(LEN_QUERY, dtype=np.int32)
        attn_mask = np.ones(LEN_QUERY, dtype=np.float32)
    elif original_length < LEN_QUERY:
        pad = LEN_QUERY - original_length
        obs_shape = obs_array.shape[1:]
        obs_array = np.concatenate([np.zeros((pad, *obs_shape), dtype=np.float32), obs_array], axis=0)
        act_array = np.concatenate([np.full((pad,), SPECIAL_ACTION_ID, dtype=np.int32), act_array], axis=0)
        timesteps = np.concatenate([np.zeros(pad, dtype=np.int32), np.arange(original_length, dtype=np.int32)], axis=0)
        attn_mask = np.concatenate([np.zeros(pad, dtype=np.float32), np.ones(original_length, dtype=np.float32)], axis=0)
    else:
        timesteps = np.arange(LEN_QUERY, dtype=np.int32)
        attn_mask = np.ones(LEN_QUERY, dtype=np.float32)

    obs_array = obs_array.transpose(0, 2, 3, 1)  # (T, C, H, W) → (T, H, W, C)
    return obs_array, act_array, timesteps, attn_mask


def make_single_batch(traj_list):
    obs_list, act_list, ts_list, mask_list = [], [], [], []
    for traj in traj_list:
        o, a, t, m = encode_trajectory(traj)
        obs_list.append(o); act_list.append(a); ts_list.append(t); mask_list.append(m)
    act_arr = np.stack(act_list, axis=0)
    return {
        "observations": np.stack(obs_list, axis=0),
        "actions":      encode_action(act_arr.reshape(-1)).reshape(len(traj_list), LEN_QUERY, 4672),
        "timestep":     np.stack(ts_list, axis=0).astype(np.int32),
        "attn_mask":    np.stack(mask_list, axis=0).astype(np.float32),
    }


def compute_rewards(reward_model, batch_jax):
    pair_batch = {
        "observations":   batch_jax["observations"],
        "actions":        batch_jax["actions"],
        "timestep_1":     batch_jax["timestep"],
        "attn_mask":      batch_jax["attn_mask"],
        "observations_2": batch_jax["observations"],
        "actions_2":      batch_jax["actions"],
        "timestep_2":     batch_jax["timestep"],
        "attn_mask_2":    batch_jax["attn_mask"],
    }
    out = reward_model.predict_pair_rewards(pair_batch)
    r = np.array(out["r1"]).flatten()
    return r.tolist()


def load_trajectories(dir_paths, max_count, subdir="dataA"):
    if isinstance(dir_paths, str):
        dir_paths = [dir_paths]
    rows = []
    for dir_path in dir_paths:
        actual = os.path.join(dir_path, subdir) if subdir else dir_path
        if not os.path.isdir(actual):
            raise FileNotFoundError(f"Directory not found: {actual}")
        for fname in sorted(os.listdir(actual)):
            if not fname.endswith(".csv"):
                continue
            with open(os.path.join(actual, fname), encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    rows.append(row)
            if max_count and len(rows) >= max_count:
                break
    if max_count:
        rows = rows[:max_count]
    return rows


def eval_trajectories(reward_model, rows, label):
    trajs = [r["trajectory"] for r in rows]
    all_rewards = []
    for start in range(0, len(trajs), BATCH_SIZE):
        batch_trajs = trajs[start: start + BATCH_SIZE]
        try:
            batch = make_single_batch(batch_trajs)
            rewards = compute_rewards(reward_model, batch_to_jax(batch))
            all_rewards.extend(rewards)
        except Exception as e:
            print(f"  [WARN] {label} batch {start} failed: {e}")
    print(f"  {label}: n={len(all_rewards)} mean={np.mean(all_rewards):.4f}")
    return all_rewards


def run_eval(cfg):
    import pandas as pd
    model_path = cfg["model_path"]
    dataA_dir  = cfg["dataA_dir"]
    dataB_dir  = cfg["dataB_dir"]
    run_name   = cfg["run_name"]

    with open(model_path, "rb") as f:
        data = pickle.load(f)
    reward_model = data["reward_model"]
    print(f"[load] {model_path}")

    rows_A = load_trajectories(dataA_dir, MAX_COUNT, subdir=None)
    rows_B = load_trajectories(dataB_dir, MAX_COUNT, subdir=None)
    print(f"[eval] dataA={len(rows_A)}  dataB={len(rows_B)}")

    run = wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        config={
            "model_path": model_path,
            "dataA_dir":  dataA_dir,
            "dataB_dir":  dataB_dir,
            "batch_size": BATCH_SIZE,
            "len_query":  LEN_QUERY,
        },
        name=run_name,
    )

    r_dataA = eval_trajectories(reward_model, rows_A, "dataA")
    r_dataB = eval_trajectories(reward_model, rows_B, "dataB")

    r_A = np.array(r_dataA)
    r_B = np.array(r_dataB)

    metrics = {
        "mean_r_dataA": float(r_A.mean()),
        "mean_r_dataB": float(r_B.mean()),
        "std_r_dataA":  float(r_A.std()),
        "std_r_dataB":  float(r_B.std()),
        "n_dataA":      len(r_A),
        "n_dataB":      len(r_B),
    }

    n_A = min(2000, len(r_A))
    n_B = min(2000, len(r_B))
    idx_A = np.random.choice(len(r_A), n_A, replace=False)
    idx_B = np.random.choice(len(r_B), n_B, replace=False)

    # box plot
    fig, ax = plt.subplots(figsize=(5, 5))
    bplot = ax.boxplot(
        [r_A[idx_A], r_B[idx_B]],
        labels=["dataA (chosen)", "dataB (non-chosen)"],
        patch_artist=True,
        medianprops=dict(color="black", linewidth=2),
    )
    for patch, color in zip(bplot["boxes"], ["steelblue", "tomato"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("reward")
    ax.set_title(f"{run_name}: reward boxplot")
    fig.tight_layout()
    boxplot_path = f"/tmp/{run_name}_boxplot.png"
    fig.savefig(boxplot_path, dpi=100)
    plt.close(fig)

    run.log({
        **metrics,
        "hist_r_dataA":   wandb.Histogram(r_A.tolist()),
        "hist_r_dataB":   wandb.Histogram(r_B.tolist()),
        "reward_boxplot": wandb.Image(boxplot_path),
    })

    df_A = pd.DataFrame([{"trajectory": r["trajectory"], "mode": r.get("mode", ""), "reward": v} for r, v in zip(rows_A, r_dataA)])
    df_B = pd.DataFrame([{"trajectory": r["trajectory"], "mode": r.get("mode", ""), "reward": v} for r, v in zip(rows_B, r_dataB)])
    csv_A = f"/tmp/{run_name}_dataA_rewards.csv"
    csv_B = f"/tmp/{run_name}_dataB_rewards.csv"
    df_A.to_csv(csv_A, index=False)
    df_B.to_csv(csv_B, index=False)
    print(f"  saved: {csv_A}")
    print(f"  saved: {csv_B}")

    table_A = wandb.Table(dataframe=df_A)
    table_B = wandb.Table(dataframe=df_B)
    run.log({"dataA_rewards": table_A, "dataB_rewards": table_B})

    run.finish()
    print(f"\nmean_r_dataA={metrics['mean_r_dataA']:.4f}  mean_r_dataB={metrics['mean_r_dataB']:.4f}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=[c["run_name"] for c in EVAL_CONFIGS],
                        help="Which model to evaluate. If omitted, runs all.")
    args = parser.parse_args()

    set_random_seed(SEED)
    for cfg in EVAL_CONFIGS:
        if args.run and cfg["run_name"] != args.run:
            continue
        print(f"\n{'='*60}")
        print(f"[run] {cfg['run_name']}")
        print(f"{'='*60}")
        run_eval(cfg)
    print("[DONE]")


if __name__ == "__main__":
    main()

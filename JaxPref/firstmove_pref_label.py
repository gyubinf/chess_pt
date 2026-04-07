import os
import pickle

import numpy as np
import pandas as pd
import chess

from JaxPref.jax_utils import batch_to_jax, init_rng
from JaxPref.PrefTransformer import PrefTransformer
from flaxmodels.flaxmodels.gpt2.trajectory_gpt2 import TransRewardModel
import transformers

# Reuse helpers
from JaxPref.new_preference import uci_move_to_index, encode_action
from JaxPref.chess_convert import get_board_features, stack_observations, get_lc0_input_planes

# === Fill these paths/constants ===
MODEL_PATH = "/home/hail/Desktop/chess_pt/JaxPref/reward_model/chess/PrefTransformer/intermediate/s98/best_model.pkl"  # e.g. "/path/to/best_model.pkl"
TRAIN1_DIR = "/home/hail/Desktop/chess_pt/JaxPref/data/firstmove_pairs/train1"  # e.g. "/path/to/train1"
TRAIN2_DIR = "/home/hail/Desktop/chess_pt/JaxPref/data/firstmove_pairs/train2"  # e.g. "/path/to/train2"
LEN_QUERY = 8
OUT_CSV = "/home/hail/Desktop/chess_pt/JaxPref/data/firstmove_pref_labels_intermediate.csv"


def softmax2(logits):
    logits = np.asarray(logits, dtype=np.float32)
    logits = logits - np.max(logits)
    exp = np.exp(logits)
    return exp / np.sum(exp)


def build_single_move_seq(move_uci, len_query):
    board = chess.Board()
    states = []

    move = chess.Move.from_uci(move_uci)
    states.append(get_board_features(board))
    obs = get_lc0_input_planes(
        stack_observations(states[:1], history_size=8)
    )  # (112, 8, 8)
    obs = np.moveaxis(obs, 0, -1)  # (8, 8, 112)

    obs_seq = np.expand_dims(obs, axis=0)  # (1, 8, 8, 112)
    act_seq = np.array([uci_move_to_index(move)], dtype=np.int32)
    time_seq = np.array([0], dtype=np.int32)

    pad = len_query - 1
    if pad > 0:
        obs_seq = np.pad(obs_seq, ((0, pad), (0, 0), (0, 0), (0, 0)), mode="constant")
        act_seq = np.pad(act_seq, (0, pad), mode="constant")
        time_seq = np.pad(time_seq, (0, pad), mode="constant")

    return obs_seq, act_seq, time_seq


def build_batch(move1, move2, len_query):
    obs1, act1, t1 = build_single_move_seq(move1, len_query)
    obs2, act2, t2 = build_single_move_seq(move2, len_query)

    batch = {
        "observations": obs1[None, ...],  # (1, T, 8, 8, 21)
        "observations_2": obs2[None, ...],
        "actions": encode_action(act1, 4672)[None, ...],  # (1, T, 4672)
        "actions_2": encode_action(act2, 4672)[None, ...],
        "timestep_1": t1[None, ...],
        "timestep_2": t2[None, ...],
        "labels": np.array([[0.5, 0.5]], dtype=np.float32),
    }
    return batch


def load_reward_model(model_path, obs_dim=1344, act_dim=4672):
    with open(model_path, "rb") as f:
        data = pickle.load(f)
    if "reward_model" in data:
        return data["reward_model"]

    # fallback: build model from config if only weights saved differently
    config = transformers.GPT2Config()
    trans = TransRewardModel(config=config, observation_dim=obs_dim, action_dim=act_dim)
    reward_model = PrefTransformer(config, trans)
    reward_model._train_states = data
    return reward_model


def read_first_move(csv_path):
    df = pd.read_csv(csv_path)
    if "move" in df.columns:
        return str(df["move"].iloc[0])
    # fallback: use move_0 for pad8 format
    return str(df["move_0"].iloc[0])


def main():
    init_rng(0)
    files1 = sorted([os.path.join(TRAIN1_DIR, f) for f in os.listdir(TRAIN1_DIR) if f.endswith(".csv")])
    files2 = sorted([os.path.join(TRAIN2_DIR, f) for f in os.listdir(TRAIN2_DIR) if f.endswith(".csv")])

    if len(files1) != len(files2):
        raise ValueError("train1/train2 파일 개수가 다릅니다.")

    reward_model = load_reward_model(MODEL_PATH)

    rows = []
    for f1, f2 in zip(files1, files2):
        move1 = read_first_move(f1)
        move2 = read_first_move(f2)

        batch = build_batch(move1, move2, LEN_QUERY)
        logits = reward_model.evaluation(batch_to_jax(batch))
        probs = softmax2(logits[0])
        prob_pref_1 = float(probs[0])

        rows.append({
            "file1": os.path.basename(f1),
            "file2": os.path.basename(f2),
            "move1": move1,
            "move2": move2,
            "prob_pref_move1": prob_pref_1,
            "label": 1 if prob_pref_1 >= 0.5 else 0,
        })

    out_df = pd.DataFrame(rows)
    out_df = out_df.sort_values("prob_pref_move1", ascending=False)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"[OK] wrote {len(out_df)} rows -> {OUT_CSV}")


if __name__ == "__main__":
    main()

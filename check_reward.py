import os, sys, csv, pickle
import numpy as np
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.path.insert(0, '/home/hail/Desktop/chess_pt')

from JaxPref.utils import set_random_seed
set_random_seed(42)

import chess
from JaxPref.chess_convert import get_board_features, get_lc0_input_planes, stack_observations
from JaxPref.jax_utils import batch_to_jax

LEN_QUERY = 4
SPECIAL_ACTION_ID = 0

def uci_move_to_index(move): return 64 * move.from_square + move.to_square + 1

def encode_action(actions, num_classes=4672):
    actions = np.asarray(actions, dtype=np.int32)
    one_hot = np.zeros((len(actions), num_classes), dtype=np.float32)
    valid_mask = actions > 0
    one_hot[np.where(valid_mask)[0], actions[valid_mask] - 1] = 1.0
    return one_hot

def encode_trajectory(trajectory_str):
    moves = [chess.Move.from_uci(m) for m in trajectory_str.strip().split()]
    board = chess.Board()
    states, obs_list, act_list = [], [], []
    for t, move in enumerate(moves):
        states.append(get_board_features(board))
        obs_list.append(get_lc0_input_planes(stack_observations(states[:t+1], history_size=8)))
        act_list.append(uci_move_to_index(move))
        board.push(move)
    obs_array = np.array(obs_list, dtype=np.float32)
    act_array = np.array(act_list, dtype=np.int32)
    n = len(moves)
    if n > LEN_QUERY:
        obs_array = obs_array[-LEN_QUERY:]; act_array = act_array[-LEN_QUERY:]
        ts = np.arange(LEN_QUERY, dtype=np.int32); mask = np.ones(LEN_QUERY, dtype=np.float32)
    elif n < LEN_QUERY:
        pad = LEN_QUERY - n
        obs_array = np.concatenate([np.zeros((pad,)+obs_array.shape[1:], dtype=np.float32), obs_array])
        act_array = np.concatenate([np.full((pad,), SPECIAL_ACTION_ID, dtype=np.int32), act_array])
        ts = np.concatenate([np.zeros(pad, dtype=np.int32), np.arange(n, dtype=np.int32)])
        mask = np.concatenate([np.zeros(pad, dtype=np.float32), np.ones(n, dtype=np.float32)])
    else:
        ts = np.arange(LEN_QUERY, dtype=np.int32); mask = np.ones(LEN_QUERY, dtype=np.float32)
    obs_array = obs_array.transpose(0, 2, 3, 1)  # (T, C, H, W) → (T, H, W, C)
    return obs_array, act_array, ts, mask

def make_batch(trajs):
    obs_l, act_l, ts_l, mask_l = [], [], [], []
    for t in trajs:
        o, a, ts, m = encode_trajectory(t)
        obs_l.append(o); act_l.append(a); ts_l.append(ts); mask_l.append(m)
    act_arr = np.stack(act_l)
    return {
        "observations": np.stack(obs_l),
        "actions": encode_action(act_arr.reshape(-1)).reshape(len(trajs), LEN_QUERY, 4672),
        "timestep": np.stack(ts_l).astype(np.int32),
        "attn_mask": np.stack(mask_l).astype(np.float32),
    }

def get_rewards(rm, batch_jax):
    pb = {
        "observations": batch_jax["observations"], "actions": batch_jax["actions"],
        "timestep_1": batch_jax["timestep"], "attn_mask": batch_jax["attn_mask"],
        "observations_2": batch_jax["observations"], "actions_2": batch_jax["actions"],
        "timestep_2": batch_jax["timestep"], "attn_mask_2": batch_jax["attn_mask"],
    }
    return np.array(rm.predict_pair_rewards(pb)["r1"]).flatten()

with open('JaxPref/reward_model/chess/PrefTransformer/expert_0325_seed5/s5/best_model.pkl', 'rb') as f:
    rm = pickle.load(f)["reward_model"]

def load_n(dirpath, n=200):
    rows = []
    for fname in sorted(os.listdir(dirpath)):
        if not fname.endswith('.csv'):
            continue
        with open(os.path.join(dirpath, fname)) as f:
            for row in csv.DictReader(f):
                rows.append(row)
        if len(rows) >= n:
            break
    return rows[:n]

print("=== expert best_model: train_eval vs test ===")
for name, dirpath in [
    ('train_eval_A', '/home/hail/chess_eval/exp_vs_merged/dataA'),
    ('train_eval_B', '/home/hail/chess_eval/exp_vs_merged/dataB'),
    ('test_A',       '/home/hail/chess_pairs_test_1/exp_test/dataA'),
    ('test_B',       '/home/hail/chess_pairs_test_1/exp_test/dataB'),
]:
    rows = load_n(dirpath)
    r = get_rewards(rm, batch_to_jax(make_batch([x['trajectory'] for x in rows])))
    probs = [float(x['prob']) for x in rows]
    print(f'  {name:15s}: mean={np.mean(r):8.3f}  neg={100*np.mean(r<0):.0f}%  prob={np.mean(probs):.3f}')

import pickle
import jax
import jax.numpy as jnp
import wandb
import os
import re
import chess.pgn
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from JaxPref.chess_convert import *
from torch.utils.data import DataLoader, SubsetRandomSampler
import pandas as pd
import torch


def batch_to_jax(batch):
    return {k: jnp.array(v) for k, v in batch.items()}

DEFAULT_WHITE_ELO = 1100

def collect(df, len_query, default_elo=None):
    observations, new_observations, actions, labels, timesteps = [], [], [], [], []
    moves = []
    states = []

    if "white_elo" in df.columns and not df["white_elo"].dropna().empty:
        labels.append(int(df["white_elo"].values[0]))
    else:
        labels.append(DEFAULT_WHITE_ELO if default_elo is None else int(default_elo))

    for _, move in enumerate(df['move']):
        moves.append(chess.Move.from_uci(move))

    board = chess.Board()

    observations_grp, actions_grp, timesteps_grp = [], [], []

    for timestep, move in enumerate(moves):
        states.append(get_board_features(board))
        observations_grp.append(get_lc0_input_planes(
            stack_observations(states[: timestep + 1], history_size=8)
        ))
        board.push(move)
        actions_grp.append(uci_move_to_index(move))
        timesteps_grp.append(timestep)

    observation_ = np.array(observations_grp[:-1])
    observation_new_ = np.array(observations_grp[1:])
    actions_ = np.array(actions_grp)
    timesteps_ = np.array(timesteps_grp)

    pad_width = len_query - len(observation_)
    if pad_width > 0:
        observation_ = np.pad(observation_, ((0, pad_width), (0, 0), (0, 0), (0, 0)), mode='constant')
        observation_new_ = np.pad(observation_new_, ((0, pad_width), (0, 0), (0, 0), (0, 0)), mode='constant')
        actions_ = np.pad(actions_, (0, pad_width), mode='constant')
        timesteps_ = np.pad(timesteps_, (0, pad_width), mode='constant')

    max_idx = max(0, len(observation_) - len_query)
    idxx = np.random.randint(0, max_idx + 1) if max_idx > 0 else 0

    observations.append(observation_[idxx:idxx + len_query])
    new_observations.append(observation_new_[idxx:idxx + len_query])
    actions.append(actions_[idxx:idxx + len_query])
    timesteps.append(timesteps_[idxx:idxx + len_query])

    return {
        "observations": np.array(observations, dtype=float),
        "next_observations": np.array(new_observations, dtype=float),
        "actions": np.array(actions),
        "labels": np.array(labels),
        "timestep_1": np.array(timesteps)
    }

def uci_move_to_index(move):
    from_square = move.from_square
    to_square = move.to_square
    move_index = 64 * from_square + to_square
    return move_index

def labeler(l, mode):
    if mode == 'expert':
        if not l >= 1739:
            l = 0
        else:
            l = 1
    elif mode == 'intermediate':
        if l <= 1367 or l >= 1739:
            l = 0
        else:
            l = 1
    elif mode == 'beginner':
        if l <= 1367:
            l = 1
        else:
            l = 0
    return l

def combine(prep_batch1, prep_batch2, mode):
    batch = {}

    l1 = prep_batch1['labels']
    l2 = prep_batch2['labels']

    labels_1 = np.array([labeler(l1, mode)])
    labels_2 = np.array([labeler(l2, mode)])

    combined_labels = np.stack([
        np.where(labels_1 > labels_2, 1, np.where(labels_1 < labels_2, 0, 0.5)),
        np.where(labels_1 > labels_2, 0, np.where(labels_1 < labels_2, 1, 0.5))
    ], axis=1)

    batch['observations'] = prep_batch1['observations'].squeeze(0)
    batch['observations'] = np.transpose(batch['observations'], (0, 2, 3, 1))
    batch['next_observations'] = prep_batch1['next_observations'].squeeze(0)
    batch['next_observations'] = np.transpose(batch['next_observations'], (0, 2, 3, 1))
    batch['actions'] = encode_action(prep_batch1['actions'], 4672)
    batch['actions'] = batch['actions'].reshape(8, 4672)
    batch['observations_2'] = prep_batch2['observations'].squeeze(0)
    batch['observations_2'] = np.transpose(batch['observations_2'], (0, 2, 3, 1))
    batch['next_observations_2'] = prep_batch2['next_observations'].squeeze(0)
    batch['next_observations_2'] = np.transpose(batch['next_observations_2'], (0, 2, 3, 1))
    batch['actions_2'] = encode_action(prep_batch2['actions'], 4672)
    batch['actions_2'] = batch['actions_2'].reshape(8, 4672)
    batch['timestep_1'] = prep_batch1['timestep_1']
    batch['timestep_1'] = batch['timestep_1'].squeeze(0)
    batch['timestep_2'] = prep_batch2['timestep_1']
    batch['timestep_2'] = batch['timestep_2'].squeeze(0)
    batch['labels'] = combined_labels
    batch['labels'] = batch['labels'].squeeze(0)
    batch['script_labels'] = combined_labels
    batch['script_labels'] = batch['script_labels'].squeeze(0)

    return batch

def get_chess_dataloader(data_dir, env, batch_size, len_query, shuffle=True):
    dataset = ChessDataset(data_dir, env, len_query, batch_size)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    return dataloader

def encode_action(action, num_classes=4672):
    action = action - 1
    one_hot_action = np.eye(num_classes)[action]
    return one_hot_action

def tensor_to_numpy(batch):
    return {key: value.cpu().numpy() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}

_UCI_MOVE_RE = re.compile(r"\b[a-h][1-8][a-h][1-8][qrbn]?\b")

def _extract_uci_games_from_text(text, max_games=None):
    games = []
    moves = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            if moves:
                games.append(moves)
                if max_games is not None and len(games) >= max_games:
                    return games
                moves = []
            continue
        if line.startswith('['):
            continue
        tokens = _UCI_MOVE_RE.findall(line)
        if tokens:
            moves.extend(tokens)
    if moves and (max_games is None or len(games) < max_games):
        games.append(moves)
    return games

def _load_pgn_games_from_file(pgn_path, max_games=None):
    games = []
    with open(pgn_path, 'r', encoding='utf-8', errors='ignore') as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            moves = [m.uci() for m in game.mainline_moves()]
            if moves:
                games.append(moves)
            if max_games is not None and len(games) >= max_games:
                return games

    if not games:
        with open(pgn_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        games = _extract_uci_games_from_text(text, max_games=max_games)
    return games

def _load_pgn_games_from_path(path, max_games=None):
    if os.path.isfile(path) and path.endswith('.pgn'):
        pgn_files = [path]
    elif os.path.isdir(path):
        pgn_files = sorted([os.path.join(path, f) for f in os.listdir(path) if f.endswith('.pgn')])
    else:
        return None

    if not pgn_files:
        return None

    games = []
    for pgn_path in pgn_files:
        remaining = None if max_games is None else max_games - len(games)
        if remaining is not None and remaining <= 0:
            break
        games.extend(_load_pgn_games_from_file(pgn_path, remaining))
    return games

class ChessDataset(Dataset):
    def __init__(self, data_dir1, data_dir2, len_query=5, batch_size=64, elo1=1400, elo2=1100):
        self.data_dir1 = data_dir1
        self.data_dir2 = data_dir2
        self.len_query = len_query
        self.batch_size = batch_size
        self.elo1 = int(elo1)
        self.elo2 = int(elo2)
        self.use_pgn = False

        games1 = _load_pgn_games_from_path(data_dir1)
        games2 = _load_pgn_games_from_path(data_dir2)

        if games1 is not None or games2 is not None:
            if games1 is None or games2 is None:
                raise ValueError('data_dir1 and data_dir2 must both be PGN paths or CSV dirs')
            self.use_pgn = True
            n = min(len(games1), len(games2))
            games1 = games1[:n]
            games2 = games2[:n]
            self.games1 = [g for pair in zip(games1, games2) for g in pair]
            self.games2 = [g for pair in zip(games2, games1) for g in pair]
        else:
            list1 = sorted([os.path.join(data_dir1, f) for f in os.listdir(data_dir1) if f.endswith(".csv")])
            list2 = sorted([os.path.join(data_dir2, f) for f in os.listdir(data_dir2) if f.endswith(".csv")])
            n = min(len(list1), len(list2))
            list1 = list1[:n]
            list2 = list2[:n]
            self.file_list1 = [f for pair in zip(list1, list2) for f in pair]
            self.file_list2 = [f for pair in zip(list2, list1) for f in pair]

    def __len__(self):
        if self.use_pgn:
            return min(len(self.games1), len(self.games2))
        return min(len(self.file_list1), len(self.file_list2))

    def __getitem__(self, idx):
        if self.use_pgn:
            if idx >= len(self.games1) or idx >= len(self.games2):
                raise IndexError(
                    f"Index {idx} out of range: len(games1)={len(self.games1)}, len(games2)={len(self.games2)}"
                )
            moves1 = self.games1[idx]
            moves2 = self.games2[idx]
        else:
            if idx >= len(self.file_list1) or idx >= len(self.file_list2):
                raise IndexError(
                    f"Index {idx} out of range: len(file_list1)={len(self.file_list1)}, len(file_list2)={len(self.file_list2)}"
                )
            sigma1 = self.file_list1[idx]
            sigma2 = self.file_list2[idx]
            moves1 = pd.read_csv(sigma1)['move'].tolist()
            moves2 = pd.read_csv(sigma2)['move'].tolist()

        if idx % 2 == 0:
            elo1, elo2 = self.elo1, self.elo2
        else:
            elo1, elo2 = self.elo2, self.elo1

        df1 = pd.DataFrame({'move': moves1})
        df2 = pd.DataFrame({'move': moves2})

        prep_batch1 = collect(df1, self.len_query, default_elo=elo1)
        prep_batch2 = collect(df2, self.len_query, default_elo=elo2)

        return combine(prep_batch1, prep_batch2, 'intermediate')

def evaluate_f1_score(reward_model, batch):
    logits = reward_model._eval_pref_step(reward_model.train_states, jax.random.PRNGKey(0), batch)
    prob = jax.nn.sigmoid(logits[:, 0])
    threshold = 0.5
    pred_labels = (prob >= threshold).astype(int)
    true_label = batch['labels'][:,0]
    f1 = f1_score(true_label, pred_labels)
    return f1

def evaluate_f1_score_binary(reward_model, batch, threshold=0.5):
    logits = reward_model._eval_pref_step(
        reward_model.train_states,
        jax.random.PRNGKey(0),
        batch
    )

    if logits.ndim == 1:
        prob = jax.nn.sigmoid(logits)
    elif logits.shape[1] == 2:  # 2-class logits
        prob = jax.nn.softmax(logits, axis=1)[:, 0]
    else:
        raise ValueError(f"Unexpected logits shape: {logits.shape}")

    # ----- 2) ?? ? ?? ???(0/1) -----
    pred_labels = (prob >= threshold).astype(int)   # 0 or 1

    # ----- 3) True Label ?? -----
    labels = batch['labels']   # shape (N,2)
    true_labels = np.where(labels[:, 0] > labels[:, 1], 1, 0)

    # ----- 4) F1-score ?? -----
    f1 = f1_score(true_labels, pred_labels)

    return f1



if __name__ == "__main__":

    f1_scores = []
    num_eval_queries = 500
    query_len = 8

    # data_dir1 = "/home/hail/pt_lc0_expert/logs/pgn/games/selfplay_maia-1100.pb.games.pgn"
    # data_dir2 = "/home/hail/pt_lc0_expert/logs/pgn/games/selfplay_maia-2200.pb.games.pgn"
    # TODO: after this run finishes, switch to intermediate Elo PGNs (1400~1700).
    # Example:
    # data_dir1 = "/home/hail/pt_lc0_expert/logs/pgn/games/selfplay_maia-1400.pb.games.pgn"
    # data_dir2 = "/home/hail/pt_lc0_expert/logs/pgn/games/selfplay_maia-2200.pb.games.pgn"
    # TODO: intermediate (mid vs low) test.
    data_dir1 = "/home/hail/pt_lc0_expert/logs/pgn/games/selfplay_maia-1400.pb.games.pgn"
    data_dir2 = "/home/hail/pt_lc0_expert/logs/pgn/games/selfplay_maia-1100.pb.games.pgn"

    # shuffled_idx = [i for i in range(500)]
    # dataset = ChessDataset(data_dir1, data_dir2, 8, 500)
    # batch_indices = shuffled_idx[:]
    # sampler = SubsetRandomSampler(batch_indices)
    # dataloader = DataLoader(dataset, 500, sampler=sampler)
    # for b in dataloader:
    #     a = tensor_to_numpy(b)
    # batch = batch_to_jax(a)

    model_path = "/home/hail/Desktop/chess_pt/JaxPref/reward_model/chess/PrefTransformer/intermediate/s98/model.pkl"
    with open(model_path, "rb") as f:
        data = pickle.load(f)
    reward_model = data['reward_model']

    num_trials = 100

    for trial in range(num_trials):
        dataset = ChessDataset(data_dir1, data_dir2, query_len, num_eval_queries, elo1=1400, elo2=2200)
        # If using the mid vs low PGNs above:
        # dataset = ChessDataset(data_dir1, data_dir2, query_len, num_eval_queries, elo1=1400, elo2=1100)
        dataset_len = len(dataset)
        eval_n = min(num_eval_queries, dataset_len)
        shuffled_idx = np.random.permutation(dataset_len).tolist()
        sampler = SubsetRandomSampler(shuffled_idx[:eval_n])
        dataloader = DataLoader(dataset, eval_n, sampler=sampler)

        for b in dataloader:
            a = tensor_to_numpy(b)
        batch = batch_to_jax(a)

        f1_value = evaluate_f1_score_binary(reward_model, batch)
        f1_scores.append(f1_value)
        print(f"Trial {trial + 1}/{num_trials} - F1: {f1_value:.4f}")


    mean_f1 = np.mean(f1_scores)
    std_f1 = np.std(f1_scores)

    print("\n==============================")
    print(f"Average F1-score over {num_trials} trials: {mean_f1:.4f}")
    print(f"Standard deviation: {std_f1:.4f}")
    print("==============================")
    print('done')

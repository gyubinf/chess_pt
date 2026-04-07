
#tran : pair data(best data), eval: pair data 
from collections import defaultdict
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import transformers
import torch
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, SequentialSampler
import absl.app
import absl.flags
from flax.training.early_stopping import EarlyStopping
from flaxmodels.flaxmodels.gpt2.trajectory_gpt2 import TransRewardModel
from JaxPref.jax_utils import batch_to_jax
from viskit.logging import logger, setup_logger
from JaxPref.MR import MR
from JaxPref.PrefTransformer import PrefTransformer
from JaxPref.utils import (
    Timer,
    define_flags_with_default,
    set_random_seed,
    get_user_flags,
    prefix_metrics,
    WandBLogger,
    save_pickle,
)
import chess
import chess.svg
from chess_convert import *

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

SPECIAL_ACTION_ID = 0

FLAGS_DEF = define_flags_with_default(
    env='chess',
    model_type='PrefTransformer',
    max_traj_length=1000,
    seed=5,
    data_seed=5,
    save_model=True,
    batch_size=256,
    early_stop=True,
    min_delta=1e-2,
    patience=10,
    obs_dim=7618,
    act_dim=4672,
    data_size=100000,
    eval_data_size=10000,
    reward_scale=1.0,
    reward_bias=0.0,
    clip_action=0.999,
    reward_arch='256-256',
    orthogonal_init=False,
    activations='relu',
    activation_final='none',
    training=True,
    n_epochs=1000,
    eval_period=1,
    data_dir='/home/hail/PreferenceTransformer/human_label/',
    num_query=100000,
    len_query=4,
    query_len=4,
    skip_flag=0,
    balance=False,
    topk=10,
    window=2,
    use_human_label=True,
    feedback_random=False,
    feedback_uniform=False,
    enable_bootstrap=False,
    merge_fraction=0.1,
    comment='beginner_0327_seed5',
    reward=MR.get_default_config(),
    # pf12 experiment: let the reward model consume prob_a/prob_b as inputs.
    transformer=PrefTransformer.get_default_config(),
    logging=WandBLogger.get_default_config(),
)


def uci_move_to_index(move):
    from_square = move.from_square
    to_square = move.to_square
    move_index = 64 * from_square + to_square + 1
    return move_index


def encode_action(action, num_classes=4672):
    action = np.asarray(action, dtype=np.int32)
    one_hot_action = np.zeros((len(action), num_classes), dtype=np.float32)
    valid_mask = action > 0
    valid_idx = action[valid_mask] - 1
    one_hot_action[np.where(valid_mask)[0], valid_idx] = 1.0
    return one_hot_action


def get_pair_label(prob_a, prob_b):
    if prob_a > prob_b:
        return np.array([1.0, 0.0], dtype=np.float32)
    elif prob_a < prob_b:
        return np.array([0.0, 1.0], dtype=np.float32)
    else:
        return np.array([0.5, 0.5], dtype=np.float32)


def get_prob_from_df(df, prob_col='prob'):
    if prob_col not in df.columns:
        raise KeyError(f"'{prob_col}' column not found in csv columns: {list(df.columns)}")
    vals = df[prob_col].dropna().values
    if len(vals) == 0:
        raise ValueError(f"'{prob_col}' column exists but contains no valid value.")
    return float(vals[-1])


def infer_required_csv_columns(columns, prob_col='prob'):
    available = set(columns)
    required = {prob_col}

    if "move" in available:
        required.add("move")
    elif "trajectory" in available:
        required.add("trajectory")
    elif {"prefix", "last_move"}.issubset(available):
        required.update(["prefix", "last_move"])
    elif "last_move" in available:
        required.add("last_move")
    else:
        raise KeyError(
            "No usable move column found. Expected one of: "
            "'move', 'trajectory', or ('prefix' + 'last_move'). "
            f"Available columns: {list(columns)}"
        )

    return [col for col in columns if col in required]


def tensor_to_numpy(batch):
    return {
        key: value.cpu().numpy() if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def to_jax_batch(batch):
    filtered = {}
    for key, value in batch.items():
        if isinstance(value, (str, bytes)):
            continue
        if isinstance(value, np.ndarray) and value.dtype.kind in ("U", "S", "O"):
            continue
        if isinstance(value, (list, tuple)) and len(value) > 0 and isinstance(value[0], str):
            continue
        filtered[key] = value
    return batch_to_jax(filtered)


def _parse_move_tokens(text):
    if text is None:
        return []
    text = str(text).strip().replace(",", " ")
    return [tok for tok in text.split() if tok]


def _extract_moves_from_df(df):
    if "move" in df.columns:
        raw_moves = [str(m).strip() for m in df["move"].dropna().tolist()]
    elif "trajectory" in df.columns and len(df["trajectory"].dropna()) > 0:
        raw_moves = _parse_move_tokens(df["trajectory"].dropna().iloc[-1])
    elif {"prefix", "last_move"}.issubset(df.columns):
        last_row = df.iloc[-1]
        prefix_moves = _parse_move_tokens(last_row.get("prefix", ""))
        last_move = _parse_move_tokens(last_row.get("last_move", ""))
        raw_moves = prefix_moves + last_move
    elif "last_move" in df.columns and len(df["last_move"].dropna()) > 0:
        raw_moves = _parse_move_tokens(df["last_move"].dropna().iloc[-1])
    else:
        raise KeyError(
            "No usable move column found. Expected one of: "
            "'move', 'trajectory', or ('prefix' + 'last_move'). "
            f"Available columns: {list(df.columns)}"
        )

    if len(raw_moves) == 0:
        raise ValueError("No move tokens found in dataframe.")

    try:
        return [chess.Move.from_uci(m) for m in raw_moves]
    except ValueError as e:
        raise ValueError(
            f"Failed to parse UCI move from tokens: {raw_moves[:10]}"
        ) from e


def collect(df, len_query):
    observations, new_observations, actions, timesteps = [], [], [], []
    moves = _extract_moves_from_df(df)
    states = []

    board = chess.Board()
    observations_grp, actions_grp, timesteps_grp = [], [], []

    for timestep, move in enumerate(moves):
        states.append(get_board_features(board))
        observations_grp.append(
            get_lc0_input_planes(
                stack_observations(states[: timestep + 1], history_size=8)
            )
        )
        board.push(move)
        actions_grp.append(uci_move_to_index(move))
        timesteps_grp.append(timestep)

    if len(observations_grp) == 0:
        raise ValueError("No move found in dataframe.")

    observation_ = np.array(observations_grp, dtype=np.float32)
    observation_new_ = np.array(observations_grp, dtype=np.float32)
    actions_ = np.array(actions_grp, dtype=np.int32)
    timesteps_ = np.array(timesteps_grp, dtype=np.int32)

    original_length = len(observation_)
    was_truncated = 1.0 if original_length > len_query else 0.0
    prefix_length = float(max(0, original_length - len_query))

    if original_length > len_query:
        observation_ = observation_[-len_query:]
        observation_new_ = observation_new_[-len_query:]
        actions_ = actions_[-len_query:]
        timesteps_ = timesteps_[-len_query:]
        attn_mask = np.ones((len_query,), dtype=np.float32)

    elif original_length < len_query:
        pad_width = len_query - original_length
        obs_shape = observation_.shape[1:]

        obs_pad = np.zeros((pad_width, *obs_shape), dtype=np.float32)
        next_obs_pad = np.zeros((pad_width, *obs_shape), dtype=np.float32)
        act_pad = np.full((pad_width,), SPECIAL_ACTION_ID, dtype=np.int32)
        time_pad = np.zeros((pad_width,), dtype=np.int32)
        attn_mask = np.concatenate(
            [
                np.zeros((pad_width,), dtype=np.float32),
                np.ones((original_length,), dtype=np.float32),
            ],
            axis=0,
        )

        observation_ = np.concatenate([obs_pad, observation_], axis=0)
        observation_new_ = np.concatenate([next_obs_pad, observation_new_], axis=0)
        actions_ = np.concatenate([act_pad, actions_], axis=0)
        timesteps_ = np.concatenate([time_pad, timesteps_], axis=0)
    else:
        attn_mask = np.ones((len_query,), dtype=np.float32)

    observations.append(observation_)
    new_observations.append(observation_new_)
    actions.append(actions_)
    timesteps.append(timesteps_)

    return {
        "observations": np.array(observations, dtype=np.float32),
        "next_observations": np.array(new_observations, dtype=np.float32),
        "actions": np.array(actions, dtype=np.int32),
        "timestep_1": np.array(timesteps, dtype=np.int32),
        "attn_mask": np.array([attn_mask], dtype=np.float32),
        "was_truncated": np.array([was_truncated], dtype=np.float32),
        "prefix_length": np.array([prefix_length], dtype=np.float32),
    }


def combine(prep_batch1, prep_batch2, label_vec, len_query):
    batch = {}

    batch['observations'] = prep_batch1['observations'].squeeze(0)
    batch['observations'] = np.transpose(batch['observations'], (0, 2, 3, 1))

    batch['next_observations'] = prep_batch1['next_observations'].squeeze(0)
    batch['next_observations'] = np.transpose(batch['next_observations'], (0, 2, 3, 1))

    batch['actions'] = encode_action(prep_batch1['actions'].squeeze(0), 4672)
    batch['actions'] = batch['actions'].reshape(len_query, 4672)

    batch['observations_2'] = prep_batch2['observations'].squeeze(0)
    batch['observations_2'] = np.transpose(batch['observations_2'], (0, 2, 3, 1))

    batch['next_observations_2'] = prep_batch2['next_observations'].squeeze(0)
    batch['next_observations_2'] = np.transpose(batch['next_observations_2'], (0, 2, 3, 1))

    batch['actions_2'] = encode_action(prep_batch2['actions'].squeeze(0), 4672)
    batch['actions_2'] = batch['actions_2'].reshape(len_query, 4672)

    batch['timestep_1'] = prep_batch1['timestep_1'].squeeze(0)
    batch['timestep_2'] = prep_batch2['timestep_1'].squeeze(0)
    batch['attn_mask'] = prep_batch1['attn_mask'].squeeze(0)
    batch['attn_mask_2'] = prep_batch2['attn_mask'].squeeze(0)

    batch['was_truncated_1'] = prep_batch1['was_truncated'].squeeze(0)
    batch['prefix_length_1'] = prep_batch1['prefix_length'].squeeze(0)
    batch['was_truncated_2'] = prep_batch2['was_truncated'].squeeze(0)
    batch['prefix_length_2'] = prep_batch2['prefix_length'].squeeze(0)

    batch['labels'] = label_vec.astype(np.float32)
    batch['script_labels'] = label_vec.astype(np.float32)

    return batch


def compute_pairwise_accuracy(r1, r2, labels):
    return compute_pairwise_metrics(r1, r2, labels)["accuracy"]


def compute_pairwise_metrics(r1, r2, labels):
    r1 = np.asarray(r1).reshape(-1)
    r2 = np.asarray(r2).reshape(-1)
    labels = np.asarray(labels)

    # 이 부분에서 체크를 해봐야 할건데 label를 지금 그 해당 A가 label=1이 된 경우를 의미하는 거임 
    target = np.argmax(labels, axis=1)
    valid_mask = ~np.isclose(labels[:, 0], labels[:, 1])
    if np.sum(valid_mask) == 0:
        return {
            "accuracy": np.nan,
            "f1_score": np.nan,
        }
        
    pred = np.where(r1 > r2, 0, 1)
       
    target_valid = target[valid_mask]
    pred_valid = pred[valid_mask]
    return {
        "accuracy": float(np.mean(pred_valid == target_valid)),
        "f1_score": float(f1_score(target_valid, pred_valid, average="macro", zero_division=0)),
    }


def extract_pair_rewards_for_eval(reward_model, batch_jax):
    if not hasattr(reward_model, "predict_pair_rewards"):
        raise RuntimeError(
            "PrefTransformer-compatible reward_model must implement predict_pair_rewards(batch)."
        )
    
    # eval에서는 그 해당 pair로 계산을 하는 게 아니라 
    # out=reward_model.get_rewards(batch_jax)로 계산을 해야 하는 거임  
    
    out = reward_model.predict_pair_rewards(batch_jax)
    if not isinstance(out, dict) or "r1" not in out or "r2" not in out:
        raise RuntimeError(
            "predict_pair_rewards(batch) must return a dict containing 'r1' and 'r2'."
        )

    r1 = np.asarray(out["r1"]).reshape(-1)
    r2 = np.asarray(out["r2"]).reshape(-1)
    # r1 = np.tanh(r1)
    # r2 = np.tanh(r2)
    return r1, r2


def evaluate_pairwise_accuracy(reward_model, dataset, batch_size=256):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_r1, all_r2, all_labels = [], [], []

    for b in loader:
        batch_np = tensor_to_numpy(b)
        batch_jax = to_jax_batch(batch_np)

        r1, r2 = extract_pair_rewards_for_eval(reward_model, batch_jax)

        all_r1.append(r1)
        all_r2.append(r2)
        all_labels.append(np.asarray(batch_np["labels"]))

    all_r1 = np.concatenate(all_r1, axis=0)
    all_r2 = np.concatenate(all_r2, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    metrics = compute_pairwise_metrics(all_r1, all_r2, all_labels)
    metrics["r1"] = all_r1
    metrics["r2"] = all_r2
    return metrics


def collect_reward_snapshot(reward_model, dataset, batch_size=256, max_batches=None):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_r1, all_r2 = [], []
    for batch_index, b in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch_np = tensor_to_numpy(b)
        batch_jax = to_jax_batch(batch_np)
        r1, r2 = extract_pair_rewards_for_eval(reward_model, batch_jax)
        all_r1.append(r1)
        all_r2.append(r2)

    if not all_r1:
        return None

    r1 = np.concatenate(all_r1, axis=0)
    r2 = np.concatenate(all_r2, axis=0)
    gap = r1 - r2
    return {
        "r1": r1,
        "r2": r2,
        "gap": gap,
        "r1_mean": float(np.mean(r1)),
        "r1_std": float(np.std(r1)),
        "r1_min": float(np.min(r1)),
        "r1_max": float(np.max(r1)),
        "r2_mean": float(np.mean(r2)),
        "r2_std": float(np.std(r2)),
        "r2_min": float(np.min(r2)),
        "r2_max": float(np.max(r2)),
        "gap_mean": float(np.mean(gap)),
        "gap_std": float(np.std(gap)),
        "gap_min": float(np.min(gap)),
        "gap_max": float(np.max(gap)),
    }


def save_reward_histogram_image(r1, r2, epoch, save_dir, split_name):
    image_dir = os.path.join(save_dir, "reward_histograms")
    os.makedirs(image_dir, exist_ok=True)
    image_path = os.path.join(image_dir, f"{split_name}_reward_epoch_{epoch:04d}.png")

    n_sample = min(2000, len(r1), len(r2))
    idx1 = np.random.choice(len(r1), n_sample, replace=False)
    idx2 = np.random.choice(len(r2), n_sample, replace=False)

    fig, ax = plt.subplots(figsize=(6, 6))
    x1 = np.zeros(n_sample) + np.random.uniform(-0.15, 0.15, n_sample)
    x2 = np.ones(n_sample)  + np.random.uniform(-0.15, 0.15, n_sample)
    ax.scatter(x1, r1[idx1], alpha=0.4, s=8, color="steelblue", label="r1 / A")
    ax.scatter(x2, r2[idx2], alpha=0.4, s=8, color="tomato",    label="r2 / B")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["r1 (A)", "r2 (B)"])
    ax.set_ylabel("reward")
    ax.set_title(f"{split_name} reward distribution (epoch {epoch})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(image_path, dpi=150)
    plt.close(fig)
    return image_path


def save_reward_boxplot_image(r1, r2, epoch, save_dir, split_name, label_a="A (mode)", label_b="B (non-mode)"):
    image_dir = os.path.join(save_dir, "reward_boxplots")
    os.makedirs(image_dir, exist_ok=True)
    image_path = os.path.join(image_dir, f"{split_name}_boxplot_epoch_{epoch:04d}.png")

    r1 = np.asarray(r1).reshape(-1)
    r2 = np.asarray(r2).reshape(-1)

    fig, ax = plt.subplots(figsize=(5, 5))
    bplot = ax.boxplot([r1, r2], labels=[label_a, label_b], patch_artist=True,
                       medianprops=dict(color="black", linewidth=2))
    for patch, color in zip(bplot['boxes'], ["steelblue", "tomato"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("reward")
    ax.set_title(f"{split_name} reward boxplot (epoch {epoch})")
    fig.tight_layout()
    fig.savefig(image_path, dpi=150)
    plt.close(fig)
    return image_path


class ChessDataset(Dataset):
    def __init__(self, data_dir_1, data_dir_2, len_query=4, prob_col='prob', strict_name_match=False):
        self.data_dir_1 = data_dir_1
        self.data_dir_2 = data_dir_2
        self.len_query = len_query
        self.prob_col = prob_col
        self.strict_name_match = strict_name_match
        self._csv_columns_cache = {}
        self._csv_usecols_cache = {}

        self.file_list_1 = sorted([
            os.path.join(data_dir_1, f)
            for f in os.listdir(data_dir_1)
            if f.endswith(".csv")
        ])
        self.file_list_2 = sorted([
            os.path.join(data_dir_2, f)
            for f in os.listdir(data_dir_2)
            if f.endswith(".csv")
        ])

        if len(self.file_list_1) == 0 or len(self.file_list_2) == 0:
            raise ValueError("Both data_dir_1 and data_dir_2 must contain csv files.")

        if len(self.file_list_1) != len(self.file_list_2):
            raise ValueError(
                f"dir1 and dir2 must have same number of files, "
                f"got {len(self.file_list_1)} vs {len(self.file_list_2)}"
            )

        self.file_list_1, self.file_list_2 = self._filter_valid_pairs(
            self.file_list_1, self.file_list_2
        )
        if len(self.file_list_1) == 0:
            raise ValueError("No readable csv pairs remain after filtering bad files.")

    def __len__(self):
        return len(self.file_list_1)

    def _read_csv(self, csv_path, **kwargs):
        try:
            return pd.read_csv(csv_path, **kwargs)
        except pd.errors.ParserError:
            print(f"[WARN] ParserError with C engine, retrying with python engine: {csv_path}")
            return pd.read_csv(csv_path, engine="python", **kwargs)

    def _get_csv_columns(self, csv_path):
        columns = self._csv_columns_cache.get(csv_path)
        if columns is None:
            columns = list(self._read_csv(csv_path, nrows=0).columns)
            self._csv_columns_cache[csv_path] = columns
        return columns

    def _read_required_csv(self, csv_path):
        usecols = self._csv_usecols_cache.get(csv_path)
        if usecols is None:
            columns = self._get_csv_columns(csv_path)
            usecols = infer_required_csv_columns(columns, self.prob_col)
            self._csv_usecols_cache[csv_path] = usecols
        return self._read_csv(csv_path, usecols=usecols)

    def _pair_is_valid(self, csv_path_1, csv_path_2):
        try:
            self._get_csv_columns(csv_path_1)
            self._get_csv_columns(csv_path_2)
            return True
        except Exception as exc:
            print(f"[WARN] skipping unreadable pair: {csv_path_1} | {csv_path_2} | {exc}")
            return False

    def _filter_valid_pairs(self, file_list_1, file_list_2):
        valid_1 = []
        valid_2 = []
        skipped = 0
        for csv_path_1, csv_path_2 in zip(file_list_1, file_list_2):
            if self._pair_is_valid(csv_path_1, csv_path_2):
                valid_1.append(csv_path_1)
                valid_2.append(csv_path_2)
            else:
                skipped += 1
        if skipped > 0:
            print(f"[WARN] skipped {skipped} unreadable csv pairs from training/eval dataset")
        return valid_1, valid_2

    def __getitem__(self, idx):
        sigma1 = self.file_list_1[idx]
        sigma2 = self.file_list_2[idx]

        if self.strict_name_match:
            name1 = os.path.basename(sigma1)
            name2 = os.path.basename(sigma2)
            if name1 != name2:
                raise ValueError(f"Pair mismatch: {name1} vs {name2}")

        try:
            df1 = self._read_required_csv(sigma1)
        except Exception:
            print(f"[ERROR] failed reading file_a: {sigma1}")
            raise

        try:
            df2 = self._read_required_csv(sigma2)
        except Exception:
            print(f"[ERROR] failed reading file_b: {sigma2}")
            raise

        prep_batch1 = collect(df1, self.len_query)
        prep_batch2 = collect(df2, self.len_query)

        prob1 = get_prob_from_df(df1, self.prob_col)
        prob2 = get_prob_from_df(df2, self.prob_col)

        label_vec = get_pair_label(prob1, prob2)

        batch = combine(prep_batch1, prep_batch2, label_vec, self.len_query)

        batch["file_a"] = sigma1
        batch["file_b"] = sigma2

        return batch


def get_chess_dataloader(data_dir_1, data_dir_2, batch_size, len_query, shuffle=True, prob_col='prob', strict_name_match=False):
    dataset = ChessDataset(
        data_dir_1=data_dir_1,
        data_dir_2=data_dir_2,
        len_query=len_query,
        prob_col=prob_col,
        strict_name_match=strict_name_match,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return dataloader


def main(_):
    FLAGS = absl.flags.FLAGS
    variant = get_user_flags(FLAGS, FLAGS_DEF)

    save_dir = FLAGS.logging.output_dir + '/' + FLAGS.env
    save_dir += '/' + str(FLAGS.model_type) + '/'
    FLAGS.logging.group = f"{FLAGS.env}_{FLAGS.model_type}"
    assert FLAGS.comment, "You must leave your comment for logging experiment."
    FLAGS.logging.group += f"_{FLAGS.comment}"
    FLAGS.logging.experiment_id = FLAGS.logging.group + f"_s{FLAGS.seed}"
    save_dir += f"{FLAGS.comment}" + "/"
    save_dir += 's' + str(FLAGS.seed)

    setup_logger(
        variant=variant,
        seed=FLAGS.seed,
        base_log_dir=save_dir,
        include_exp_prefix_sub_dir=False
    )

    FLAGS.logging.output_dir = save_dir
    wb_logger = WandBLogger(FLAGS.logging, variant=variant)

    set_random_seed(FLAGS.seed)

    observation_dim = FLAGS.obs_dim
    action_dim = FLAGS.act_dim
    data_size = FLAGS.data_size
    interval = int(data_size / FLAGS.batch_size) + 1
    # early_stop = EarlyStopping(min_delta=FLAGS.min_delta, patience=FLAGS.patience)
    total_epochs = FLAGS.n_epochs
    config = transformers.GPT2Config(
        **FLAGS.transformer
    )


    trn_data_dir_1 = "/home/hail/chess_train/begin_vs_merged_2/dataA"
    trn_data_dir_2 = "/home/hail/chess_train/begin_vs_merged_2/dataB"

    eval_data_dir_1 = "/home/hail/chess_eval/begin_vs_merged_2/dataA"
    eval_data_dir_2 = "/home/hail/chess_eval/begin_vs_merged_2/dataB"

    dataset = ChessDataset(
        data_dir_1=trn_data_dir_1,
        data_dir_2=trn_data_dir_2,
        len_query=FLAGS.len_query,
        prob_col='prob',
        strict_name_match=False,
    )
    interval = int(len(dataset) / FLAGS.batch_size) + 1

    dataset_eval = ChessDataset(
        data_dir_1=eval_data_dir_1,
        data_dir_2=eval_data_dir_2,
        len_query=FLAGS.len_query,
        prob_col='prob',
        strict_name_match=False,
    )

    early_stop = EarlyStopping(min_delta=FLAGS.min_delta, patience=FLAGS.patience)


    config.warmup_steps = int(total_epochs * 0.1 * interval)
    config.total_steps = total_epochs * interval

    trans = TransRewardModel(
        config=config,
        observation_dim=observation_dim,
        action_dim=action_dim,
        activation=FLAGS.activations,
        activation_final=FLAGS.activation_final
    )

    reward_model = PrefTransformer(config, trans)
    train_loss = "reward/trans_loss"

    for epoch in range(FLAGS.n_epochs + 1):
        metrics = defaultdict(list)
        metrics['epoch'] = epoch

        if epoch > 0:
            train_loader = DataLoader(dataset, batch_size=FLAGS.batch_size, shuffle=True)
            for b in train_loader:
                with Timer() as train_timer:
                    pref = tensor_to_numpy(b)
                    batch = to_jax_batch(pref)
                    train_out = reward_model.train(batch)

                    for key, val in prefix_metrics(train_out, 'reward').items():
                        metrics[key].append(val)

                metrics['train_time'].append(train_timer())
        else:
            metrics[train_loss] = [float(FLAGS.query_len)]

        if epoch % FLAGS.eval_period == 0:
            train_reward_snapshot = None
            if epoch > 0:
                train_reward_snapshot = collect_reward_snapshot(
                    reward_model=reward_model,
                    dataset=dataset,
                    batch_size=FLAGS.batch_size,
                    max_batches=10,
                )
                if train_reward_snapshot is not None:
                    metrics["train/r1_mean"] = train_reward_snapshot["r1_mean"]
                    metrics["train/r2_mean"] = train_reward_snapshot["r2_mean"]
                    metrics["train/gap_mean"] = train_reward_snapshot["gap_mean"]
                    metrics["train/r1_std"] = train_reward_snapshot["r1_std"]
                    metrics["train/r2_std"] = train_reward_snapshot["r2_std"]
                    metrics["train/gap_std"] = train_reward_snapshot["gap_std"]
                    train_reward_image = save_reward_histogram_image(
                        train_reward_snapshot["r1"],
                        train_reward_snapshot["r2"],
                        epoch,
                        save_dir,
                        "train",
                    )
                    metrics["train/reward_hist_path"] = train_reward_image

            eval_loader = DataLoader(dataset_eval, batch_size=FLAGS.batch_size, shuffle=False)
            for b in eval_loader:
                eval_batch = tensor_to_numpy(b)
                batch_ = to_jax_batch(eval_batch)
                eval_out = reward_model.evaluation(batch_)

                for key, val in prefix_metrics(eval_out, 'reward').items():
                    metrics[key].append(val)

            pairwise_eval = evaluate_pairwise_accuracy(
                reward_model=reward_model,
                dataset=dataset_eval,
                batch_size=FLAGS.batch_size
            )
            pairwise_f1 = pairwise_eval["f1_score"]
            metrics["eval/f1_score"] = pairwise_f1
            metrics["eval/r1_mean"] = float(np.mean(pairwise_eval["r1"]))
            metrics["eval/r2_mean"] = float(np.mean(pairwise_eval["r2"]))
            metrics["eval/gap_mean"] = float(np.mean(pairwise_eval["r1"] - pairwise_eval["r2"]))
            metrics["eval/r1_std"] = float(np.std(pairwise_eval["r1"]))
            metrics["eval/r2_std"] = float(np.std(pairwise_eval["r2"]))
            metrics["eval/gap_std"] = float(np.std(pairwise_eval["r1"] - pairwise_eval["r2"]))
            eval_reward_image = save_reward_histogram_image(
                pairwise_eval["r1"],
                pairwise_eval["r2"],
                epoch,
                save_dir,
                "eval",
            )
            metrics["eval/reward_hist_path"] = eval_reward_image
            eval_boxplot_image = save_reward_boxplot_image(
                pairwise_eval["r1"],
                pairwise_eval["r2"],
                epoch,
                save_dir,
                "eval",
            )
            metrics["eval/reward_boxplot_path"] = eval_boxplot_image
            print("\n[Pairwise Eval]")
            print("f1_score:", pairwise_f1)
            if train_reward_snapshot is not None:
                print(
                    "train_reward_stats:",
                    train_reward_snapshot["r1_mean"],
                    train_reward_snapshot["r2_mean"],
                    train_reward_snapshot["gap_mean"],
                )
            print(
                "eval_reward_stats:",
                metrics["eval/r1_mean"],
                metrics["eval/r2_mean"],
                metrics["eval/gap_mean"],
            )

            criteria = -pairwise_f1 if not np.isnan(pairwise_f1) else np.inf
            early_stop = early_stop.update(criteria)
            has_improved = early_stop.has_improved

            if early_stop.should_stop and FLAGS.early_stop:
                for key, val in metrics.items():
                    if isinstance(val, list) and len(val) > 0:
                        metrics[key] = np.mean(val)
                logger.record_dict(metrics)
                logger.dump_tabular(with_prefix=False, with_timestamp=False)
                wb_logger.log(metrics)
                print('Met early stopping criteria, breaking...')
                break

            elif epoch > 0 and has_improved:
                metrics["best_epoch"] = epoch
                save_data = {
                    "reward_model": reward_model,
                    "variant": variant,
                    "epoch": epoch
                }
                save_pickle(save_data, "best_model.pkl", save_dir)

        for key, val in metrics.items():
            if isinstance(val, list) and len(val) > 0:
                metrics[key] = np.mean(val)

        logger.record_dict(metrics)
        logger.dump_tabular(with_prefix=False, with_timestamp=False)
        wb_logger.log(metrics)

    if FLAGS.save_model:
        save_data = {
            'reward_model': reward_model,
            'variant': variant,
            'epoch': epoch
        }
        save_pickle(save_data, 'model.pkl', save_dir)


if __name__ == '__main__':
    absl.app.run(main)

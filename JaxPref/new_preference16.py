#  trn: pair data, eval: no pair data 
from collections import defaultdict
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
import transformers
import torch
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, SequentialSampler
import absl.app
import absl.flags
from flax.training.early_stopping import EarlyStopping
from flaxmodels.flaxmodels.gpt2.trajectory_gpt2 import TransRewardModel
from JaxPref.jax_utils import batch_to_jax
from JaxPref import utils as jaxpref_utils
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
from JaxPref.chess_convert import *

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

SPECIAL_ACTION_ID = 0

FLAGS_DEF = define_flags_with_default(
    env='chess',
    model_type='PrefTransformer',
    max_traj_length=1000,
    seed=98,
    data_seed=98,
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
    comment='intermediate_0407',
    reward=MR.get_default_config(),
    # pf16 experiment: let the reward model consume prob_a/prob_b as inputs.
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


# def get_fixed_a_pair_label():
#     return np.array([1.0, 0.0], dtype=np.float32)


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


class EvalSingleDataset(Dataset):
    def __init__(self, data_dir, len_query=4):
        self.data_dir = data_dir
        self.len_query = len_query
        self.file_list = sorted([
            os.path.join(data_dir, f)
            for f in os.listdir(data_dir)
            if f.endswith(".csv")
        ])
        if len(self.file_list) == 0:
            raise ValueError(f"No csv files found in {data_dir}")

    def __len__(self):
        return len(self.file_list)

    def _read_csv(self, csv_path):
        try:
            return pd.read_csv(csv_path)
        except pd.errors.ParserError:
            return pd.read_csv(csv_path, engine="python")

    def __getitem__(self, idx):
        csv_path = self.file_list[idx]
        df = self._read_csv(csv_path)
        prep = collect(df, self.len_query)
        obs = prep['observations'].squeeze(0)
        obs = np.transpose(obs, (0, 2, 3, 1))
        act = encode_action(prep['actions'].squeeze(0), 4672)
        timestep = prep['timestep_1'].squeeze(0)
        attn_mask = prep['attn_mask'].squeeze(0)
        return {
            'observations': obs.astype(np.float32),
            'actions': act.astype(np.float32),
            'timestep': timestep.astype(np.int32),
            'attn_mask': attn_mask.astype(np.float32),
        }


def compute_pairwise_accuracy(r1, r2, labels):
    return compute_pairwise_metrics(r1, r2, labels)["accuracy"]


def compute_pairwise_metrics(r1, r2, labels):
    r1 = np.asarray(r1).reshape(-1)
    r2 = np.asarray(r2).reshape(-1)
    labels = np.asarray(labels)

    target = np.argmax(labels, axis=1)
    valid_mask = ~np.isclose(labels[:, 0], labels[:, 1])
    if np.sum(valid_mask) == 0:
        return {
            "accuracy": np.nan,
            "f1_score": np.nan,
            "confusion_matrix": np.full((2, 2), np.nan, dtype=np.float32),
        }

    pred = np.where(r1 > r2, 0, 1)
    target_valid = target[valid_mask]
    pred_valid = pred[valid_mask]
    cm = confusion_matrix(target_valid, pred_valid, labels=[0, 1])
    return {
        "accuracy": float(np.mean(pred_valid == target_valid)),
        "f1_score": float(f1_score(target_valid, pred_valid, average="macro", zero_division=0)),
        "confusion_matrix": cm.astype(np.int32),
    }


def extract_pair_rewards_for_eval(reward_model, batch_jax):
    if not hasattr(reward_model, "predict_pair_rewards"):
        raise RuntimeError(
            "PrefTransformer-compatible reward_model must implement predict_pair_rewards(batch)."
        )

    out = reward_model.predict_pair_rewards(batch_jax)
    if not isinstance(out, dict) or "r1" not in out or "r2" not in out:
        raise RuntimeError(
            "predict_pair_rewards(batch) must return a dict containing 'r1' and 'r2'."
        )

    r1 = np.asarray(out["r1"]).reshape(-1)
    r2 = np.asarray(out["r2"]).reshape(-1)
    return r1, r2


def extract_train_rewards_for_scatter(reward_model, batch_jax):
    if not hasattr(reward_model, "predict_pair_rewards"):
        raise RuntimeError(
            "PrefTransformer-compatible reward_model must implement predict_pair_rewards(batch)."
        )

    out = reward_model.predict_pair_rewards(batch_jax)
    if not isinstance(out, dict) or "r1" not in out or "r2" not in out:
        raise RuntimeError(
            "predict_pair_rewards(batch) must return a dict containing 'r1' and 'r2'."
        )

    r1 = np.asarray(out["r1"]).reshape(-1)
    r2 = np.asarray(out["r2"]).reshape(-1)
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
        r1, r2 = extract_train_rewards_for_scatter(reward_model, batch_jax)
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

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(r1, bins=40, alpha=0.6, label="r1 / A")
    ax.hist(r2, bins=40, alpha=0.6, label="r2 / B")
    ax.set_title(f"{split_name} reward distribution (epoch {epoch})")
    ax.set_xlabel("reward")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(image_path, dpi=150)
    plt.close(fig)
    return image_path


def save_confusion_matrix_image(cm, epoch, save_dir):
    if np.isnan(cm).any():
        return None

    image_dir = os.path.join(save_dir, "confusion_matrices")
    os.makedirs(image_dir, exist_ok=True)
    image_path = os.path.join(image_dir, f"confusion_matrix_epoch_{epoch:04d}.png")

    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred_A", "pred_B"])
    ax.set_yticklabels(["true_A", "true_B"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Pairwise Confusion Matrix (epoch {epoch})")

    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(int(cm[row, col])), ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(image_path, dpi=150)
    plt.close(fig)
    return image_path




def save_reward_boxplot_image(r1, r2, epoch, save_dir, split_name, label_a="mode", label_b="non-mode"):
    image_dir = os.path.join(save_dir, "reward_boxplots")
    os.makedirs(image_dir, exist_ok=True)
    image_path = os.path.join(image_dir, f"{split_name}_boxplot_epoch_{epoch:04d}.png")

    r1 = np.asarray(r1).reshape(-1)
    r2 = np.asarray(r2).reshape(-1)

    fig, ax = plt.subplots(figsize=(5, 5))
    bplot = ax.boxplot([r1, r2], labels=[label_a, label_b], patch_artist=True,
                       medianprops=dict(color="black", linewidth=2))
    for patch, color in zip(bplot['boxes'], ["#1f77b4", "#ff7f0e"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("reward")
    ax.set_title(f"{split_name} reward boxplot (epoch {epoch})")
    fig.tight_layout()
    fig.savefig(image_path, dpi=150)
    plt.close(fig)
    return image_path


def save_reward_kde_image(r1, r2, epoch, save_dir, split_name, label_a="mode", label_b="non-mode"):
    from scipy.stats import gaussian_kde

    image_dir = os.path.join(save_dir, "reward_kdes")
    os.makedirs(image_dir, exist_ok=True)
    image_path = os.path.join(image_dir, f"{split_name}_kde_epoch_{epoch:04d}.png")

    r1 = np.asarray(r1).reshape(-1)
    r2 = np.asarray(r2).reshape(-1)

    x_min = min(r1.min(), r2.min())
    x_max = max(r1.max(), r2.max())
    margin = (x_max - x_min) * 0.1 if x_max > x_min else 1.0
    x = np.linspace(x_min - margin, x_max + margin, 300)

    fig, ax = plt.subplots(figsize=(6, 4))
    try:
        y1 = gaussian_kde(r1)(x)
        y2 = gaussian_kde(r2)(x)
        ax.plot(x, y1, color="#1f77b4", linewidth=2, label=label_a)
        ax.fill_between(x, y1, alpha=0.3, color="#1f77b4")
        ax.plot(x, y2, color="#ff7f0e", linewidth=2, label=label_b)
        ax.fill_between(x, y2, alpha=0.3, color="#ff7f0e")
        overlap = np.minimum(y1, y2)
        ax.fill_between(x, overlap, alpha=0.4, color="gray", label="overlap")
    except np.linalg.LinAlgError:
        ax.text(0.5, 0.5, "KDE failed (singular)", transform=ax.transAxes, ha="center")

    ax.set_xlabel("reward")
    ax.set_ylabel("density")
    ax.set_title(f"{split_name} reward KDE (epoch {epoch})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(image_path, dpi=150)
    plt.close(fig)
    return image_path



def build_wandb_image_payload(image_path_by_key):
    payload = {}
    for key, image_path in image_path_by_key.items():
        if image_path and os.path.exists(image_path):
            payload[key] = jaxpref_utils.wandb.Image(image_path)
    return payload


def _compute_all_rewards(reward_model, data_dir, len_query, batch_size):
    """
    dir 안의 모든 CSV에 대해 predict_pair_rewards self-pair로 scalar reward를 계산해 반환.
    """
    dataset = EvalSingleDataset(data_dir, len_query)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_r = []
    for b in loader:
        b_np = tensor_to_numpy(b)
        obs  = b_np['observations']
        act  = b_np['actions']
        ts   = b_np['timestep']
        attn = b_np['attn_mask']
        pair_batch = batch_to_jax({
            'observations':   obs,
            'actions':        act,
            'timestep_1':     ts,
            'attn_mask':      attn,
            'observations_2': obs,
            'actions_2':      act,
            'timestep_2':     ts,
            'attn_mask_2':    attn,
        })
        out = reward_model.predict_pair_rewards(pair_batch)
        r = np.asarray(out['r1']).reshape(-1)
        all_r.append(r)
    return np.concatenate(all_r, axis=0)


def evaluate_single_reward(reward_model, eval_dir_a, eval_dir_b, len_query, batch_size=256):
    """
    dir_a (모드 수), dir_b (비모드 수) 각각 독립적으로 reward 계산 후 random pairing으로 F1 산출.
    파일 수가 달라도 동작함.
    """
    all_ra = _compute_all_rewards(reward_model, eval_dir_a, len_query, batch_size)
    all_rb = _compute_all_rewards(reward_model, eval_dir_b, len_query, batch_size)

    n = min(len(all_ra), len(all_rb))
    idx_a = np.random.choice(len(all_ra), n, replace=False)
    idx_b = np.random.choice(len(all_rb), n, replace=False)
    ra = all_ra[idx_a]
    rb = all_rb[idx_b]

    pred = (ra > rb).astype(int)
    true = np.ones(n, dtype=int)

    eval_f1 = float(f1_score(true, pred, average='macro', zero_division=0))
    acc = float(np.mean(pred == true))
    logits_pair = np.stack([ra, rb], axis=1)
    exp_logits = np.exp(logits_pair - logits_pair.max(axis=1, keepdims=True))
    prob_A = exp_logits[:, 0] / exp_logits.sum(axis=1)

    return {
        'f1_score': eval_f1,
        'accuracy': acc,
        'ra': ra,
        'rb': rb,
        'prob_A': float(np.mean(prob_A)),
        'ra_mean': float(np.mean(all_ra)),
        'rb_mean': float(np.mean(all_rb)),
        'gap_mean': float(np.mean(ra - rb)),
        'ra_std': float(np.std(all_ra)),
        'rb_std': float(np.std(all_rb)),
        'gap_std': float(np.std(ra - rb)),
    }


class ChessDataset(Dataset):
    def __init__(
        self,
        data_dir_1,
        data_dir_2,
        len_query=4,
        prob_col='prob',
        strict_name_match=False,
        label_mode='prob',
        enforce_prob_order=False,
    ):
        self.data_dir_1 = data_dir_1
        self.data_dir_2 = data_dir_2
        self.len_query = len_query
        self.prob_col = prob_col
        self.strict_name_match = strict_name_match
        self.label_mode = label_mode
        self.enforce_prob_order = enforce_prob_order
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
            if self.enforce_prob_order:
                df1 = self._read_required_csv(csv_path_1)
                df2 = self._read_required_csv(csv_path_2)
                prob1 = get_prob_from_df(df1, self.prob_col)
                prob2 = get_prob_from_df(df2, self.prob_col)
                if prob1 <= prob2:
                    print(
                        f"[WARN] skipping invalid ordered pair: {csv_path_1} | {csv_path_2} | "
                        f"expected prob_a > prob_b but got {prob1} <= {prob2}"
                    )
                    return False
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

        # if self.enforce_prob_order and prob1 <= prob2:
        #     raise ValueError(
        #         f"Expected prob_a > prob_b for ordered pair, got {prob1} <= {prob2}: "
        #         f"{sigma1} | {sigma2}"
        #     )

        # if self.label_mode == "fixed_a":
        #     label_vec = get_fixed_a_pair_label()
        # else:
        #     label_vec = get_pair_label(prob1, prob2)

        batch = combine(prep_batch1, prep_batch2, label_vec, self.len_query)

        batch["file_a"] = sigma1
        batch["file_b"] = sigma2

        return batch


def get_chess_dataloader(
    data_dir_1,
    data_dir_2,
    batch_size,
    len_query,
    shuffle=True,
    prob_col='prob',
    strict_name_match=False,
    label_mode='prob',
    enforce_prob_order=False,
):
    dataset = ChessDataset(
        data_dir_1=data_dir_1,
        data_dir_2=data_dir_2,
        len_query=len_query,
        prob_col=prob_col,
        strict_name_match=strict_name_match,
        label_mode=label_mode,
        enforce_prob_order=enforce_prob_order,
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

    print("=" * 80)
    print("WandB group      :", FLAGS.logging.group)
    print("WandB experiment :", FLAGS.logging.experiment_id)
    print("Local save_dir   :", save_dir)
    print("=" * 80)

    set_random_seed(FLAGS.seed)

    observation_dim = FLAGS.obs_dim
    action_dim = FLAGS.act_dim
    total_epochs = FLAGS.n_epochs

    trn_data_dir_1 = "/home/hail/chess_pairs_final/inter/dataA"
    trn_data_dir_2 = "/home/hail/chess_pairs_final/inter/dataB"

    eval_data_dir_1 = "/home/hail/chess_pairs_test_1/inter_test/dataA"
    eval_data_dir_2 = "/home/hail/chess_pairs_test_1/inter_test/dataB"

    dataset = ChessDataset(
        data_dir_1=trn_data_dir_1,
        data_dir_2=trn_data_dir_2,
        len_query=FLAGS.len_query,
        prob_col='prob',
        strict_name_match=False,
        label_mode='prob',
        enforce_prob_order=False,
    )

    eval_dir_a = eval_data_dir_1
    eval_dir_b = eval_data_dir_2

    interval = int(len(dataset) / FLAGS.batch_size) + 1
    early_stop = EarlyStopping(min_delta=FLAGS.min_delta, patience=FLAGS.patience)

    config = transformers.GPT2Config(**FLAGS.transformer)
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
        wandb_media = {}
        metrics['epoch'] = epoch

        if epoch > 0:
            train_loader = DataLoader(dataset, batch_size=FLAGS.batch_size, shuffle=True)
            for b in train_loader:
                with Timer() as train_timer:
                    pref = tensor_to_numpy(b)
                    batch = to_jax_batch(pref)
                    train_out = reward_model.train(batch)

                    for key, val in prefix_metrics(train_out, 'reward').items():
                        if key == 'reward/prob_A':
                            metrics['trn/prob_A'].append(val)
                        else:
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
                    train_boxplot_image = save_reward_boxplot_image(
                        train_reward_snapshot["r1"],
                        train_reward_snapshot["r2"],
                        epoch,
                        save_dir,
                        "train",
                    )
                    metrics["train/reward_boxplot_path"] = train_boxplot_image
                    wandb_media.update(
                        build_wandb_image_payload({
                            "train/reward_boxplot": train_boxplot_image,
                        })
                    )
                    train_kde_image = save_reward_kde_image(
                        train_reward_snapshot["r1"],
                        train_reward_snapshot["r2"],
                        epoch,
                        save_dir,
                        "train",
                    )
                    wandb_media.update(
                        build_wandb_image_payload({
                            "train/reward_kde": train_kde_image,
                        })
                    )

            single_eval = evaluate_single_reward(
                reward_model=reward_model,
                eval_dir_a=eval_dir_a,
                eval_dir_b=eval_dir_b,
                len_query=FLAGS.len_query,
                batch_size=FLAGS.batch_size,
            )
            acc = single_eval["accuracy"]
            metrics["eval/accuracy"] = acc
            metrics["eval/prob_A"] = single_eval["prob_A"]
            metrics["eval/r1_mean"] = single_eval["ra_mean"]
            metrics["eval/r2_mean"] = single_eval["rb_mean"]
            metrics["eval/gap_mean"] = single_eval["gap_mean"]
            metrics["eval/r1_std"] = single_eval["ra_std"]
            metrics["eval/r2_std"] = single_eval["rb_std"]
            metrics["eval/gap_std"] = single_eval["gap_std"]
            eval_boxplot_image = save_reward_boxplot_image(
                single_eval["ra"],
                single_eval["rb"],
                epoch,
                save_dir,
                "eval",
            )
            metrics["eval/reward_boxplot_path"] = eval_boxplot_image
            wandb_media.update(
                build_wandb_image_payload({
                    "eval/reward_boxplot": eval_boxplot_image,
                })
            )
            eval_kde_image = save_reward_kde_image(
                single_eval["ra"],
                single_eval["rb"],
                epoch,
                save_dir,
                "eval",
            )
            wandb_media.update(
                build_wandb_image_payload({
                    "eval/reward_kde": eval_kde_image,
                })
            )
            print("\n[Single-Reward Eval]")
            print("accuracy (r_A > r_B):", acc)
            print("ra_mean:", single_eval["ra_mean"], "rb_mean:", single_eval["rb_mean"])
            print("gap_mean:", single_eval["gap_mean"])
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

            criteria = -acc if not np.isnan(acc) else np.inf
            early_stop = early_stop.update(criteria)
            has_improved = early_stop.has_improved

            if early_stop.should_stop and FLAGS.early_stop:
                for key, val in metrics.items():
                    if isinstance(val, list) and len(val) > 0:
                        metrics[key] = np.mean(val)
                wandb_payload = dict(metrics)
                wandb_payload.update(wandb_media)
                logger.record_dict(metrics)
                logger.dump_tabular(with_prefix=False, with_timestamp=False)
                wb_logger.log(wandb_payload, step=epoch, commit=True)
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

        wandb_payload = dict(metrics)
        wandb_payload.update(wandb_media)
        logger.record_dict(metrics)
        logger.dump_tabular(with_prefix=False, with_timestamp=False)
        wb_logger.log(wandb_payload, step=epoch, commit=True)

    if FLAGS.save_model:
        save_data = {
            'reward_model': reward_model,
            'variant': variant,
            'epoch': epoch
        }
        save_pickle(save_data, 'model.pkl', save_dir)


if __name__ == '__main__':
    absl.app.run(main)

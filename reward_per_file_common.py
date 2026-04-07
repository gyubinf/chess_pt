import argparse
import os
import pickle
from pathlib import Path

import chess
import matplotlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from JaxPref.chess_convert import get_board_features, get_lc0_input_planes, stack_observations
from JaxPref.jax_utils import batch_to_jax


matplotlib.use("Agg")
import matplotlib.pyplot as plt


SPECIAL_ACTION_ID = 0


def uci_move_to_index(move):
    return 64 * move.from_square + move.to_square + 1


def encode_action(action, num_classes=4672):
    action = np.asarray(action, dtype=np.int32).reshape(-1)
    one_hot_action = np.zeros((len(action), num_classes), dtype=np.float32)
    valid_mask = action > 0
    valid_idx = action[valid_mask] - 1
    one_hot_action[np.where(valid_mask)[0], valid_idx] = 1.0
    return one_hot_action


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


def parse_move_tokens(text):
    if text is None:
        return []
    text = str(text).strip().replace(",", " ")
    return [token for token in text.split() if token]


def extract_moves_from_df(df):
    if "move" in df.columns:
        raw_moves = [str(m).strip() for m in df["move"].dropna().tolist()]
    elif "trajectory" in df.columns and len(df["trajectory"].dropna()) > 0:
        raw_moves = parse_move_tokens(df["trajectory"].dropna().iloc[-1])
    elif {"prefix", "last_move"}.issubset(df.columns):
        last_row = df.iloc[-1]
        raw_moves = parse_move_tokens(last_row.get("prefix", "")) + parse_move_tokens(
            last_row.get("last_move", "")
        )
    elif "last_move" in df.columns and len(df["last_move"].dropna()) > 0:
        raw_moves = parse_move_tokens(df["last_move"].dropna().iloc[-1])
    else:
        raise KeyError(
            "No usable move column found. Expected one of: "
            "'move', 'trajectory', or ('prefix' + 'last_move'). "
            f"Available columns: {list(df.columns)}"
        )

    if len(raw_moves) == 0:
        raise ValueError("No move tokens found in dataframe.")

    return [chess.Move.from_uci(move) for move in raw_moves]


def collect_single(df, len_query):
    moves = extract_moves_from_df(df)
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

    if len(observations_grp) >= 2:
        observations = np.array(observations_grp[:-1], dtype=np.float32)
        actions = np.array(actions_grp[:-1], dtype=np.int32)
        timesteps = np.array(timesteps_grp[:-1], dtype=np.int32)
    elif len(observations_grp) == 1:
        observations = np.array(observations_grp, dtype=np.float32)
        actions = np.array(actions_grp, dtype=np.int32)
        timesteps = np.array(timesteps_grp, dtype=np.int32)
    else:
        raise ValueError("No move found in dataframe.")

    attn_mask = np.ones((len(observations),), dtype=np.int32)
    if len(observations) > len_query:
        observations = observations[-len_query:]
        actions = actions[-len_query:]
        timesteps = timesteps[-len_query:]
        attn_mask = attn_mask[-len_query:]
    elif len(observations) < len_query:
        pad_width = len_query - len(observations)
        obs_shape = observations.shape[1:]
        observations = np.concatenate(
            [np.zeros((pad_width, *obs_shape), dtype=np.float32), observations], axis=0
        )
        actions = np.concatenate(
            [np.full((pad_width,), SPECIAL_ACTION_ID, dtype=np.int32), actions], axis=0
        )
        timesteps = np.concatenate(
            [np.full((pad_width,), -1, dtype=np.int32), timesteps], axis=0
        )
        attn_mask = np.concatenate(
            [np.zeros((pad_width,), dtype=np.int32), attn_mask], axis=0
        )

    return {
        "observations": np.transpose(observations, (0, 2, 3, 1)),
        "actions": encode_action(actions, 4672).reshape(len_query, 4672),
        "timestep": timesteps,
        "attn_mask": attn_mask,
    }


class SingleChessDataset(Dataset):
    def __init__(self, data_dir, mode, len_query):
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.len_query = len_query
        self.file_list = sorted(path for path in self.data_dir.iterdir() if path.suffix == ".csv")
        if len(self.file_list) == 0:
            raise ValueError(f"No csv files found in {data_dir}")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path = self.file_list[idx]
        df = pd.read_csv(path)
        batch = collect_single(df, self.len_query)
        batch["mode"] = self.mode
        batch["file_path"] = str(path)
        if "rank" in df.columns and len(df["rank"].dropna()) > 0:
            batch["rank"] = np.array(float(df["rank"].dropna().iloc[-1]), dtype=np.float32)
        if "prob" in df.columns and len(df["prob"].dropna()) > 0:
            batch["prob"] = np.array(float(df["prob"].dropna().iloc[-1]), dtype=np.float32)
        return batch


def resolve_model_path(model_path):
    path = Path(model_path)
    if path.is_file():
        return path

    if path.is_dir():
        best_model_path = path / "best_model.pkl"
        if best_model_path.is_file():
            return best_model_path
        fallback_model_path = path / "model.pkl"
        if fallback_model_path.is_file():
            return fallback_model_path

    raise FileNotFoundError(
        f"Could not resolve model path from {model_path}. "
        "Pass a .pkl file or a directory containing best_model.pkl."
    )


def load_reward_model(model_path):
    with open(model_path, "rb") as handle:
        data = pickle.load(handle)
    return data["reward_model"]


def reduce_sequence_rewards(seq_rewards, attn_mask, reduction):
    seq_rewards = np.asarray(seq_rewards)
    if seq_rewards.ndim == 1:
        seq_rewards = seq_rewards[:, None]
    if seq_rewards.ndim == 3 and seq_rewards.shape[-1] == 1:
        seq_rewards = seq_rewards[..., 0]
    if seq_rewards.ndim != 2:
        seq_rewards = seq_rewards.reshape(seq_rewards.shape[0], -1)

    attn_mask = np.asarray(attn_mask).astype(bool)
    reduced = []
    for rewards, mask in zip(seq_rewards, attn_mask):
        valid = rewards[mask]
        if len(valid) == 0:
            reduced.append(np.nan)
        elif reduction == "mean":
            reduced.append(float(np.mean(valid)))
        elif reduction == "sum":
            reduced.append(float(np.sum(valid)))
        elif reduction == "last":
            reduced.append(float(valid[-1]))
        else:
            raise ValueError(f"Unsupported reduction: {reduction}")
    return np.asarray(reduced, dtype=np.float32)


def get_single_rewards(reward_model, batch_np, reduction):
    batch_jax = to_jax_batch(batch_np)
    out = reward_model.get_reward(batch_jax)
    seq_rewards = out[0] if isinstance(out, tuple) else out
    return reduce_sequence_rewards(seq_rewards, batch_np["attn_mask"], reduction)


def evaluate_mode_dataset(reward_model, dataset, batch_size, reduction):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    scores, ranks, probs, file_paths = [], [], [], []

    for batch in loader:
        batch_np = tensor_to_numpy(batch)
        batch_scores = get_single_rewards(reward_model, batch_np, reduction)
        scores.append(batch_scores)
        if "rank" in batch_np:
            ranks.append(np.asarray(batch_np["rank"]).reshape(-1))
        if "prob" in batch_np:
            probs.append(np.asarray(batch_np["prob"]).reshape(-1))
        if "file_path" in batch_np:
            file_paths.extend([str(path) for path in batch_np["file_path"]])

    score_values = np.concatenate(scores, axis=0) if scores else np.array([], dtype=np.float32)
    result = {
        "count": int(len(score_values)),
        "mean_score": float(np.nanmean(score_values)) if len(score_values) > 0 else np.nan,
        "std_score": float(np.nanstd(score_values)) if len(score_values) > 0 else np.nan,
        "scores": score_values,
        "file_paths": file_paths,
    }
    if ranks:
        result["ranks"] = np.concatenate(ranks, axis=0)
    if probs:
        result["probs"] = np.concatenate(probs, axis=0)
    return result


def build_per_file_frame(metrics, mode):
    scores = np.asarray(metrics["scores"], dtype=np.float32).reshape(-1)
    df = pd.DataFrame({"score": scores})
    if df.empty:
        return df

    df["mode"] = mode
    if len(metrics.get("file_paths", [])) == len(df):
        df["file_path"] = metrics["file_paths"]
        df["file_name"] = [os.path.basename(path) for path in metrics["file_paths"]]
    if "ranks" in metrics and len(metrics["ranks"]) == len(df):
        df["rank"] = metrics["ranks"]
    if "probs" in metrics and len(metrics["probs"]) == len(df):
        df["prob"] = metrics["probs"]

    df = df.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
    df["file_index_sorted"] = np.arange(1, len(df) + 1)
    return df


def build_extremes_frame(score_df, top_k):
    if score_df.empty:
        return score_df.copy()

    k = max(1, min(int(top_k), len(score_df)))
    top_df = score_df.head(k).copy()
    top_df["bucket"] = "top"

    bottom_df = score_df.tail(k).copy()
    bottom_df = bottom_df.sort_values("score", ascending=True, na_position="last").reset_index(drop=True)
    bottom_df["bucket"] = "bottom"
    return pd.concat([top_df, bottom_df], ignore_index=True)


def plot_sorted_reward_curve(score_df, output_path, mode, reduction):
    valid_df = score_df.dropna(subset=["score"]).copy().reset_index(drop=True)
    if valid_df.empty:
        raise ValueError("No valid reward values available for curve plot.")

    x = np.arange(1, len(valid_df) + 1)
    y = valid_df["score"].to_numpy(dtype=np.float32)
    mean_score = float(np.mean(y))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, y, color="#1f77b4", linewidth=1.2)
    ax.scatter(x, y, color="#1f77b4", s=12, alpha=0.55)
    ax.axhline(mean_score, color="#d62728", linestyle="--", linewidth=1.5, label=f"mean={mean_score:.3f}")
    ax.set_title(f"{mode} per-file reward ({reduction})")
    ax.set_xlabel("File index sorted by reward (high to low)")
    ax.set_ylabel("Reward")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_reward_histogram(score_df, output_path, mode, reduction):
    valid_scores = score_df["score"].dropna().to_numpy(dtype=np.float32)
    if len(valid_scores) == 0:
        raise ValueError("No valid reward values available for histogram plot.")

    bins = min(40, max(10, int(np.sqrt(len(valid_scores)))))
    mean_score = float(np.mean(valid_scores))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(valid_scores, bins=bins, color="#4c72b0", alpha=0.75, edgecolor="white")
    ax.axvline(mean_score, color="#d62728", linestyle="--", linewidth=1.5, label=f"mean={mean_score:.3f}")
    ax.set_title(f"{mode} reward histogram ({reduction})")
    ax.set_xlabel("Reward")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_outputs(mode, score_df, output_dir, reduction, top_k):
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    scores_csv_path = output_root / "per_file_reward_scores.csv"
    curve_png_path = output_root / "per_file_reward_curve.png"
    hist_png_path = output_root / "per_file_reward_hist.png"
    extremes_csv_path = output_root / "per_file_reward_extremes.csv"

    score_df.to_csv(scores_csv_path, index=False)
    plot_sorted_reward_curve(score_df, curve_png_path, mode, reduction)
    plot_reward_histogram(score_df, hist_png_path, mode, reduction)
    build_extremes_frame(score_df, top_k).to_csv(extremes_csv_path, index=False)

    return {
        "scores_csv_path": str(scores_csv_path),
        "curve_png_path": str(curve_png_path),
        "hist_png_path": str(hist_png_path),
        "extremes_csv_path": str(extremes_csv_path),
    }


def print_summary(mode, model_path, data_dir, metrics, artifact_paths, score_df, top_k):
    print(
        f"[DONE] mode={mode} count={metrics['count']} "
        f"mean_score={metrics['mean_score']:.4f} std_score={metrics['std_score']:.4f}"
    )
    print(f"model_path={model_path}")
    print(f"data_dir={data_dir}")
    print(f"scores_csv={artifact_paths['scores_csv_path']}")
    print(f"curve_png={artifact_paths['curve_png_path']}")
    print(f"hist_png={artifact_paths['hist_png_path']}")
    print(f"extremes_csv={artifact_paths['extremes_csv_path']}")

    k = max(1, min(int(top_k), len(score_df)))
    print(f"[TOP {k}]")
    for _, row in score_df.head(k).iterrows():
        parts = [f"score={row['score']:.4f}"]
        if "rank" in row and pd.notna(row["rank"]):
            parts.append(f"rank={int(row['rank'])}")
        if "prob" in row and pd.notna(row["prob"]):
            parts.append(f"prob={row['prob']:.4f}")
        if "file_name" in row and pd.notna(row["file_name"]):
            parts.append(f"file={row['file_name']}")
        print("  " + ", ".join(parts))

    print(f"[BOTTOM {k}]")
    for _, row in score_df.tail(k).sort_values("score", ascending=True, na_position="last").iterrows():
        parts = [f"score={row['score']:.4f}"]
        if "rank" in row and pd.notna(row["rank"]):
            parts.append(f"rank={int(row['rank'])}")
        if "prob" in row and pd.notna(row["prob"]):
            parts.append(f"prob={row['prob']:.4f}")
        if "file_name" in row and pd.notna(row["file_name"]):
            parts.append(f"file={row['file_name']}")
        print("  " + ", ".join(parts))


def build_arg_parser(mode, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing csv files.")
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to best_model.pkl, model.pkl, or a directory containing best_model.pkl.",
    )
    parser.add_argument("--len-query", type=int, default=5, help="Sequence length used for get_reward input.")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for reward evaluation.")
    parser.add_argument("--reduction", choices=["mean", "sum", "last"], default="mean")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=f"output_data/per_file_reward/{mode}",
        help="Directory where csv and plots will be saved.",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Number of top / bottom files to print.")
    return parser


def run_single_mode(mode, description):
    parser = build_arg_parser(mode, description)
    args = parser.parse_args()

    resolved_model_path = resolve_model_path(args.model_path)
    dataset = SingleChessDataset(args.data_dir, mode=mode, len_query=args.len_query)
    reward_model = load_reward_model(resolved_model_path)
    metrics = evaluate_mode_dataset(
        reward_model=reward_model,
        dataset=dataset,
        batch_size=args.batch_size,
        reduction=args.reduction,
    )
    score_df = build_per_file_frame(metrics, mode)
    artifact_paths = save_outputs(
        mode=mode,
        score_df=score_df,
        output_dir=args.output_dir,
        reduction=args.reduction,
        top_k=args.top_k,
    )
    print_summary(
        mode=mode,
        model_path=str(resolved_model_path),
        data_dir=args.data_dir,
        metrics=metrics,
        artifact_paths=artifact_paths,
        score_df=score_df,
        top_k=args.top_k,
    )

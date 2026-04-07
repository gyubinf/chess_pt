import os
from collections import defaultdict
import numpy as np
import pandas as pd
import transformers
import torch
from torch.utils.data import Dataset
import absl.app
import absl.flags
from flax.training.early_stopping import EarlyStopping
from flaxmodels.flaxmodels.gpt2.trajectory_gpt2 import TransRewardModel
from JaxPref.jax_utils import batch_to_jax
from viskit.logging import logger, setup_logger
from JaxPref.MR import MR
from JaxPref.PrefTransformer import PrefTransformer
from JaxPref.utils import Timer, define_flags_with_default, set_random_seed, get_user_flags, prefix_metrics, \
    WandBLogger, save_pickle
import chess
import chess.svg
from torch.utils.data import DataLoader, SubsetRandomSampler, SequentialSampler
from chess_convert import *

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ['CUDA_VISIBLE_DEVICES'] = "0"

FLAGS_DEF = define_flags_with_default(
    env='chess',
    model_type='PrefTransformer',
    max_traj_length=1000,
    seed=98,
    data_seed=5,
    save_model=True,
    batch_size=256,
    early_stop=True,
    min_delta=1e-2,
    patience=10,
    obs_dim=7618,
    act_dim= 4672,
    data_size =100000,
    eval_data_size = 10000,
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
    max_traj_len=4,
    train_mode='intermediate',
    eval_mode='inter_minus_beginner',
    skip_flag=0,
    balance=False,
    topk=10,
    window=2,
    use_human_label=True,
    feedback_random=False,
    feedback_uniform=False,
    enable_bootstrap=False,
    comment='intermediate',
    reward=MR.get_default_config(),
    transformer=PrefTransformer.get_default_config(),
    logging=WandBLogger.get_default_config(),
)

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
    moves = _extract_moves_from_df(df)
    board = chess.Board()
    states = []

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

    observations_ = np.array(observations_grp, dtype=np.float32)
    actions_ = np.array(actions_grp, dtype=np.int32)
    timesteps_ = np.array(timesteps_grp, dtype=np.int32)

    prob_intermediate = 0.0
    prob_beginner = 0.0
    prob_expert = 0.0
    prob = 0.0

    if 'prob_intermediate' in df.columns:
        val = df['prob_intermediate'].dropna()
        if len(val) > 0:
            prob_intermediate = float(val.iloc[-1])

    if 'prob_beginner' in df.columns:
        val = df['prob_beginner'].dropna()
        if len(val) > 0:
            prob_beginner = float(val.iloc[-1])

    if 'prob_expert' in df.columns:
        val = df['prob_expert'].dropna()
        if len(val) > 0:
            prob_expert = float(val.iloc[-1])

    if 'prob' in df.columns:
        val = df['prob'].dropna()
        if len(val) > 0:
            prob = float(val.iloc[-1])

    seq_len = len(observations_)

    if seq_len > len_query:
        observations_ = observations_[:len_query]
        actions_ = actions_[:len_query]
        timesteps_ = timesteps_[:len_query]
        seq_len = len_query

    if seq_len == 0:
        raise ValueError("Sequence is empty. Each csv must contain at least one move.")

    pad_width = len_query - seq_len
    obs_shape = observations_.shape[1:]

    if pad_width > 0:
        pad_obs = np.full((pad_width, *obs_shape), -1.0, dtype=np.float32)
        pad_actions = np.zeros((pad_width,), dtype=np.int32)
        pad_timesteps = np.full((pad_width,), -1, dtype=np.int32)
        observations_ = np.concatenate([observations_, pad_obs], axis=0)
        actions_ = np.concatenate([actions_, pad_actions], axis=0)
        timesteps_ = np.concatenate([timesteps_, pad_timesteps], axis=0)

    # 0~2 ply are always special tokens when using the 0~3 window.
    prefix_special = min(3, len_query)
    if prefix_special > 0:
        observations_[:prefix_special] = -1.0
        actions_[:prefix_special] = 0
        timesteps_[:prefix_special] = -1

    special_mask = np.zeros((len_query,), dtype=np.float32)
    special_mask[:prefix_special] = 1.0
    if pad_width > 0:
        special_mask[seq_len:] = 1.0

    valid_mask = 1.0 - special_mask

    return {
        "observations": np.array([observations_], dtype=np.float32),
        "next_observations": np.array([observations_], dtype=np.float32),
        "actions": np.array([actions_]),
        "timestep_1": np.array([timesteps_]),
        "valid_mask": np.array([valid_mask], dtype=np.float32),
        "special_mask": np.array([special_mask], dtype=np.float32),
        "prob": np.array([prob], dtype=np.float32),
        "prob_intermediate": np.array([prob_intermediate], dtype=np.float32),
        "prob_beginner": np.array([prob_beginner], dtype=np.float32),
        "prob_expert": np.array([prob_expert], dtype=np.float32),
    }

def uci_move_to_index(move):
    from_square = move.from_square
    to_square = move.to_square
    move_index = 64 * from_square + to_square
    return move_index

def make_pair_label(score1, score2, eps=1e-8):
    if score1 > score2 + eps:
        return np.array([[1.0, 0.0]], dtype=np.float32)
    if score2 > score1 + eps:
        return np.array([[0.0, 1.0]], dtype=np.float32)
    return np.array([[0.5, 0.5]], dtype=np.float32)


def labeler(sample, mode='intermediate'):
    prob_i = float(sample['prob_intermediate'].squeeze())
    prob_b = float(sample['prob_beginner'].squeeze())
    prob_e = float(sample['prob_expert'].squeeze())
    prob_raw = float(sample['prob'].squeeze())

    if mode == 'beginner':
        return prob_b
    if mode == 'intermediate':
        return prob_i if prob_i > 0.0 else prob_raw
    if mode == 'expert':
        return prob_e
    if mode == 'inter_minus_beginner':
        base = prob_i if prob_i > 0.0 else prob_raw
        return base - prob_b

    raise ValueError(f"Unknown mode: {mode}")

def combine(prep_batch1, prep_batch2, mode='intermediate'):
    batch = {}

    score1 = labeler(prep_batch1, mode=mode)
    score2 = labeler(prep_batch2, mode=mode)
    combined_labels = make_pair_label(score1, score2)

    batch['observations'] = prep_batch1['observations'].squeeze(0)
    batch['observations'] = np.transpose(batch['observations'], (0, 2, 3, 1))
    batch['next_observations'] = prep_batch1['next_observations'].squeeze(0)
    batch['next_observations'] = np.transpose(batch['next_observations'], (0, 2, 3, 1))
    seq_len = prep_batch1['actions'].shape[1]
    batch['actions'] = encode_action(prep_batch1['actions'], 4672)
    batch['actions'] = batch['actions'].reshape(seq_len, 4672)
    batch['observations_2'] = prep_batch2['observations'].squeeze(0)
    batch['observations_2'] = np.transpose(batch['observations_2'], (0, 2, 3, 1))
    batch['next_observations_2'] = prep_batch2['next_observations'].squeeze(0)
    batch['next_observations_2'] = np.transpose(batch['next_observations_2'], (0, 2, 3, 1))
    batch['actions_2'] = encode_action(prep_batch2['actions'], 4672)
    batch['actions_2'] = batch['actions_2'].reshape(seq_len, 4672)
    batch['timestep_1'] = prep_batch1['timestep_1']
    batch['timestep_1'] = batch['timestep_1'].squeeze(0)
    batch['timestep_2'] = prep_batch2['timestep_1']
    batch['timestep_2'] = batch['timestep_2'].squeeze(0)
    batch['valid_mask_1'] = prep_batch1['valid_mask'].squeeze(0)
    batch['valid_mask_2'] = prep_batch2['valid_mask'].squeeze(0)
    batch['special_mask_1'] = prep_batch1['special_mask'].squeeze(0)
    batch['special_mask_2'] = prep_batch2['special_mask'].squeeze(0)
    batch['labels'] = combined_labels
    batch['labels'] = batch['labels'].squeeze(0)
    batch['script_labels'] = combined_labels
    batch['script_labels'] = batch['script_labels'].squeeze(0)
    batch['score_1'] = np.array(score1, dtype=np.float32)
    batch['score_2'] = np.array(score2, dtype=np.float32)
    batch['prob_1'] = prep_batch1['prob']
    batch['prob_2'] = prep_batch2['prob']
    batch['prob_intermediate_1'] = prep_batch1['prob_intermediate']
    batch['prob_intermediate_2'] = prep_batch2['prob_intermediate']
    batch['prob_beginner_1'] = prep_batch1['prob_beginner']
    batch['prob_beginner_2'] = prep_batch2['prob_beginner']

    return batch

def get_chess_dataloader(data_dir1, data_dir2, batch_size, len_query, mode='intermediate', shuffle=True):
    dataset = ChessDataset(data_dir1, data_dir2, len_query=len_query, mode=mode)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    return dataloader

def encode_action(action, num_classes=4672):
    action = np.array(action)
    action = action - 1
    action = np.clip(action, 0, num_classes - 1)
    one_hot_action = np.eye(num_classes)[action]
    return one_hot_action

def tensor_to_numpy(batch):
    return {key: value.cpu().numpy() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}

class ChessDataset(Dataset):
    def __init__(self, data_dir1, data_dir2, len_query=4, mode='intermediate'):
        self.data_dir1 = data_dir1
        self.data_dir2 = data_dir2
        self.len_query = len_query
        self.mode = mode

        self.file_list1 = sorted([os.path.join(data_dir1, f) for f in os.listdir(data_dir1) if f.endswith(".csv")])
        self.file_list2 = sorted([os.path.join(data_dir2, f) for f in os.listdir(data_dir2) if f.endswith(".csv")])

        if len(self.file_list1) != len(self.file_list2):
            raise ValueError(
                f"Mismatch: len(file_list1)={len(self.file_list1)} vs len(file_list2)={len(self.file_list2)}"
            )

    def __len__(self):
        return len(self.file_list1)

    def __getitem__(self, idx):
        sigma1 = self.file_list1[idx]
        sigma2 = self.file_list2[idx]

        df1 = pd.read_csv(sigma1)
        df2 = pd.read_csv(sigma2)

        prep_batch1 = collect(df1, self.len_query)
        prep_batch2 = collect(df2, self.len_query)

        return combine(prep_batch1, prep_batch2, mode=self.mode)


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
    criteria_key = None

    early_stop = EarlyStopping(min_delta=FLAGS.min_delta, patience=FLAGS.patience)

    total_epochs = FLAGS.n_epochs
    config = transformers.GPT2Config(
        **FLAGS.transformer
    )

    # trn_data_dir1 = "/mnt/HDD/HDD/inter_swap_A_"
    # trn_data_dir2 = "/mnt/HDD/HDD/inter_swap_B_"

    # eval_data_dir1 = "/mnt/HDD/HDD/inter_swap_Ae"
    # eval_data_dir2 = "/mnt/HDD/HDD/inter_swap_Be"

    dataset = ChessDataset(
        trn_data_dir1,
        trn_data_dir2,
        len_query=FLAGS.max_traj_len,
        mode=FLAGS.train_mode
    )
    dataset_ = ChessDataset(
        eval_data_dir1,
        eval_data_dir2,
        len_query=FLAGS.max_traj_len,
        mode=FLAGS.eval_mode
    )

    interval = int(len(dataset) / FLAGS.batch_size) + 1
    eval_interval = int(len(dataset_) / FLAGS.batch_size) + 1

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
        if epoch:
            shuffled_idx = np.random.permutation(len(dataset))
            for i in range(interval):
                start_pt = i * FLAGS.batch_size
                end_pt = min((i + 1) * FLAGS.batch_size, len(dataset))
                if start_pt >= end_pt:
                    continue
                with Timer() as train_timer:
                    batch_indices = shuffled_idx[start_pt:end_pt]
                    sampler = SubsetRandomSampler(batch_indices)
                    dataloader = DataLoader(dataset,batch_size=FLAGS.batch_size, sampler=sampler)
                    for b in dataloader:
                        pref = tensor_to_numpy(b)
                    batch = batch_to_jax(pref)
                    for key, val in prefix_metrics(reward_model.train(batch), 'reward').items():
                        metrics[key].append(val)
            metrics['train_time'] = train_timer()
        else:
            metrics[train_loss] = [float(FLAGS.max_traj_len)]

        if epoch % FLAGS.eval_period == 0:
            for j in range(eval_interval):
                eval_start_pt = j * FLAGS.batch_size
                eval_end_pt = min((j + 1) * FLAGS.batch_size, len(dataset_))
                if eval_start_pt >= eval_end_pt:
                    continue
                batch_idx = range(eval_start_pt, eval_end_pt)
                sampler = SequentialSampler(batch_idx)
                dataloader = DataLoader(dataset_, batch_size=FLAGS.batch_size, sampler=sampler)
                for b in dataloader:
                    eval = tensor_to_numpy(b)
                batch_ = batch_to_jax(eval)

                for key, val in prefix_metrics(reward_model.evaluation(batch_), 'reward').items():
                    metrics[key].append(val)
            if not criteria_key:
                    criteria_key = key
            criteria = np.mean(metrics[criteria_key])
            early_stop = early_stop.update(criteria)
            has_improved = early_stop.has_improved

            if early_stop.should_stop and FLAGS.early_stop:
                for key, val in metrics.items():
                    if isinstance(val, list):
                        metrics[key] = np.mean(val)
                logger.record_dict(metrics)
                logger.dump_tabular(with_prefix=False, with_timestamp=False)
                wb_logger.log(metrics)
                print('Met early stopping criteria, breaking...')
                break
            elif epoch > 0 and has_improved:
                metrics["best_epoch"] = epoch
                metrics[f"{criteria_key}_best"] = criteria
                save_data = {"reward_model": reward_model, "variant": variant, "epoch": epoch}
                save_pickle(save_data, "best_model.pkl", save_dir)

        for key, val in metrics.items():
            if isinstance(val, list):
                metrics[key] = np.mean(val)
        logger.record_dict(metrics)
        logger.dump_tabular(with_prefix=False, with_timestamp=False)
        wb_logger.log(metrics)

    if FLAGS.save_model:
        save_data = {'reward_model': reward_model, 'variant': variant, 'epoch': epoch}
        save_pickle(save_data, 'model.pkl', save_dir)

if __name__ == '__main__':

    absl.app.run(main)

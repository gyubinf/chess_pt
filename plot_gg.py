import os
import pandas as pd
from pandas.errors import EmptyDataError

try:
    from plotnine import (
        ggplot,
        aes,
        geom_boxplot,
        geom_jitter,
        geom_histogram,
        geom_density,
        labs,
        theme_bw,
        theme,
        element_text,
        scale_y_continuous,
        ggsave,
    )
except ImportError as e:
    raise ImportError(
        "plotnine is required. Install with: pip install plotnine"
    ) from e


MODE_TO_POLICY_PATH = {
    "begin": "/media/hail/HDD/HDD/game_policies/begin_policy",
    "inter": "/media/hail/HDD/HDD/game_policies/inter_policies",
    "exp": "/media/hail/HDD/HDD/game_policies/exp_policies",
}
TOPK = 5
OUTPUT_DIR = "policy_plot"
POINTS_MAX_PER_RANK = 800


def iter_policy_csvs(policy_path):
    if os.path.isdir(policy_path):
        for name in sorted(os.listdir(policy_path)):
            if name.endswith(".csv"):
                yield os.path.join(policy_path, name)
    elif os.path.isfile(policy_path) and policy_path.endswith(".csv"):
        yield policy_path
    else:
        raise ValueError(f"Invalid policy path: {policy_path}")


def load_topk_probs(policy_path, topk=5, chunksize=300_000):
    rows = []
    for csv_path in iter_policy_csvs(policy_path):
        try:
            reader = pd.read_csv(csv_path, usecols=["rank", "prob"], chunksize=chunksize)
            for chunk in reader:
                chunk = chunk.dropna(subset=["rank", "prob"])
                chunk["rank"] = chunk["rank"].astype(int)
                chunk = chunk[(chunk["rank"] >= 1) & (chunk["rank"] <= topk)]
                if not chunk.empty:
                    rows.append(chunk[["rank", "prob"]])
        except (EmptyDataError, ValueError):
            continue
    if not rows:
        raise ValueError(f"No usable rows found in: {policy_path}")
    out = pd.concat(rows, ignore_index=True)
    out["best_rank"] = out["rank"].astype(int).map(lambda x: f"best{x}")
    return out


def load_policy_probs(policy_path, chunksize=300_000):
    rows = []
    for csv_path in iter_policy_csvs(policy_path):
        try:
            reader = pd.read_csv(csv_path, usecols=["prob"], chunksize=chunksize)
            for chunk in reader:
                chunk = chunk.dropna(subset=["prob"])
                chunk = chunk[(chunk["prob"] >= 0.0) & (chunk["prob"] <= 1.0)]
                if not chunk.empty:
                    rows.append(chunk[["prob"]])
        except (EmptyDataError, ValueError):
            continue
    if not rows:
        raise ValueError(f"No usable prob rows found in: {policy_path}")
    return pd.concat(rows, ignore_index=True)


def load_topk_probs_multi(policy_paths, topk=5, chunksize=300_000):
    rows = []
    for path in policy_paths:
        rows.append(load_topk_probs(path, topk=topk, chunksize=chunksize))
    if not rows:
        raise ValueError("No usable rows found in input paths")
    return pd.concat(rows, ignore_index=True)


def sample_points(df, topk, max_points_per_rank):
    order = [f"best{i}" for i in range(1, topk + 1)]
    sampled = []
    for label in order:
        sub = df[df["best_rank"] == label]
        if len(sub) > max_points_per_rank:
            sub = sub.sample(max_points_per_rank, random_state=42)
        sampled.append(sub)
    return pd.concat(sampled, ignore_index=True)


def make_ggplot(df_all, df_points, topk):
    order = [f"best{i}" for i in range(1, topk + 1)]
    df_all = df_all.copy()
    df_points = df_points.copy()
    df_all["best_rank"] = pd.Categorical(df_all["best_rank"], categories=order, ordered=True)
    df_points["best_rank"] = pd.Categorical(df_points["best_rank"], categories=order, ordered=True)

    return (
        ggplot(df_all, aes(x="best_rank", y="prob"))
        + geom_boxplot(outlier_alpha=0.0, width=0.5, fill="white", color="black")
        + geom_jitter(
            data=df_points,
            mapping=aes(x="best_rank", y="prob"),
            width=0.18,
            height=0.0,
            alpha=0.25,
            size=1.1,
            color="#2c7fb8",
        )
        + scale_y_continuous(limits=(0.0, 1.0))
        + labs(
            title=f"Top-{topk} Policy Distribution (geom_boxplot + geom_jitter)",
            x="Best Action Rank",
            y="policy",
        )
        + theme_bw()
        + theme(
            figure_size=(10, 6),
            plot_title=element_text(size=12),
            axis_title=element_text(size=11),
            axis_text=element_text(size=10),
        )
    )


def save_plot(df, topk, output_png, max_points_per_rank):
    points = sample_points(df, topk=topk, max_points_per_rank=max_points_per_rank)
    p = make_ggplot(df, points, topk=topk)
    ggsave(plot=p, filename=output_png, dpi=300, verbose=False)

def load_topk_probs_with_mode(mode, policy_path, topk=5, chunksize=300_000):
    df = load_topk_probs(policy_path=policy_path, topk=topk, chunksize=chunksize)
    out = df.copy()
    out["mode"] = mode
    return out


def make_compare_plot(df, topk, title):
    order = [f"best{i}" for i in range(1, topk + 1)]
    plot_df = df.copy()
    plot_df["best_rank"] = pd.Categorical(plot_df["best_rank"], categories=order, ordered=True)
    plot_df["mode"] = pd.Categorical(plot_df["mode"], categories=["inter", "exp"], ordered=True)

    return (
        ggplot(plot_df, aes(x="best_rank", y="prob", color="mode"))
        + geom_boxplot(
            aes(fill="mode"),
            outlier_alpha=0.0,
            width=0.55,
            position="dodge",
            alpha=0.25,
        )
        + geom_jitter(
            width=0.15,
            height=0.0,
            alpha=0.18,
            size=0.9,
        )
        + scale_y_continuous(limits=(0.0, 1.0))
        + labs(
            title=title,
            x="Best Action Rank",
            y="policy",
        )
        + theme_bw()
        + theme(
            figure_size=(10, 6),
            plot_title=element_text(size=12),
            axis_title=element_text(size=11),
            axis_text=element_text(size=10),
        )
    )


def save_compare_plot(df, topk, output_png, title):
    p = make_compare_plot(df=df, topk=topk, title=title)
    ggsave(plot=p, filename=output_png, dpi=300, verbose=False)


def make_policy_dist_plot(df, title):
    return (
        ggplot(df, aes(x="prob"))
        + geom_histogram(aes(y="..density.."), bins=50, fill="#9ecae1", color="#2c7fb8", alpha=0.55)
        + geom_density(color="#08519c", size=1.0)
        + scale_y_continuous(limits=(0.0, None))
        + labs(
            title=title,
            x="policy",
            y="density",
        )
        + theme_bw()
        + theme(
            figure_size=(10, 6),
            plot_title=element_text(size=12),
            axis_title=element_text(size=11),
            axis_text=element_text(size=10),
        )
    )


def save_policy_dist_plot(df, output_png, title):
    p = make_policy_dist_plot(df=df, title=title)
    ggsave(plot=p, filename=output_png, dpi=300, verbose=False)


def get_best1_df(df):
    out = df[df["rank"] == 1].copy()
    out["best_rank"] = "best1"
    return out


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for mode, mode_path in MODE_TO_POLICY_PATH.items():
        if not os.path.exists(mode_path):
            continue
        mode_output = os.path.join(OUTPUT_DIR, f"{mode}_top5_geom.png")
        mode_df = load_topk_probs(mode_path, topk=TOPK)
        save_plot(mode_df, topk=TOPK, output_png=mode_output, max_points_per_rank=POINTS_MAX_PER_RANK)
        mode_best1_output = os.path.join(OUTPUT_DIR, f"{mode}_best1_geom.png")
        mode_best1_df = get_best1_df(mode_df)
        save_plot(mode_best1_df, topk=1, output_png=mode_best1_output, max_points_per_rank=POINTS_MAX_PER_RANK)
        mode_policy_dist_output = os.path.join(OUTPUT_DIR, f"{mode}_policy_dist_geom.png")
        mode_policy_df = load_policy_probs(mode_path)
        save_policy_dist_plot(
            df=mode_policy_df,
            output_png=mode_policy_dist_output,
            title=f"{mode.capitalize()} Policy Distribution",
        )

    all_output = os.path.join(OUTPUT_DIR, "all_top5_geom.png")
    all_paths = [p for p in MODE_TO_POLICY_PATH.values() if os.path.exists(p)]
    all_df = load_topk_probs_multi(all_paths, topk=TOPK)
    save_plot(all_df, topk=TOPK, output_png=all_output, max_points_per_rank=POINTS_MAX_PER_RANK)
    all_best1_output = os.path.join(OUTPUT_DIR, "all_best1_geom.png")
    all_best1_df = get_best1_df(all_df)
    save_plot(all_best1_df, topk=1, output_png=all_best1_output, max_points_per_rank=POINTS_MAX_PER_RANK)
    all_policy_dist_output = os.path.join(OUTPUT_DIR, "all_policy_dist_geom.png")
    all_policy_rows = []
    for p in all_paths:
        all_policy_rows.append(load_policy_probs(p))
    all_policy_df = pd.concat(all_policy_rows, ignore_index=True)
    save_policy_dist_plot(
        df=all_policy_df,
        output_png=all_policy_dist_output,
        title="All Policy Distribution",
    )

    inter_path = MODE_TO_POLICY_PATH["inter"]
    exp_path = MODE_TO_POLICY_PATH["exp"]
    if os.path.exists(inter_path) and os.path.exists(exp_path):
        inter_df = load_topk_probs_with_mode("inter", inter_path, topk=TOPK)
        exp_df = load_topk_probs_with_mode("exp", exp_path, topk=TOPK)
        compare_df = pd.concat([inter_df, exp_df], ignore_index=True)
        compare_top5_output = os.path.join(OUTPUT_DIR, "inter_vs_exp_top5_geom.png")
        save_compare_plot(
            df=compare_df,
            topk=TOPK,
            output_png=compare_top5_output,
            title=f"Inter vs Exp Policy Distribution (Top-{TOPK})",
        )

        compare_best1_df = get_best1_df(compare_df)
        compare_best1_output = os.path.join(OUTPUT_DIR, "inter_vs_exp_best1_geom.png")
        save_compare_plot(
            df=compare_best1_df,
            topk=1,
            output_png=compare_best1_output,
            title="Inter vs Exp Policy Distribution (best1)",
        )

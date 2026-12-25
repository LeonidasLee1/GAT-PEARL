"""3×3 面板：9 个代表性 test task 的训练曲线（seed 均值 ± 标准差）。

样式 / 配色对齐 overall 图。数据用当前仓库 results/。

方法与数据：
  GAT-PEARL (Ours)                         results/fewshot/meta  1000 ep
  Single task hierarchical SAC Few-Shot Learning  results/hsac/.../single-task hsac  1000 ep
  Multi task hierarchical SAC Few-Shot Learning   results/hsac/.../multi-task hsac  1000 ep
  Hierarchical SAC                         results/hsac/.../hsac  2000 ep
  Centralized SAC                          results/csac  2000 ep
  LIO-BC                                   results/lio seed{0,1,2}  2000 ep
  Rule-based Greedy                        match_q=30 / charge_q=15 / reloc=0

纵轴：运营收益 / 1000。阴影带是 3 个 seed 的 ±1σ。

用法（仓库根目录）：
  python Draw_paper_figs/Results_and_analysis/Draw_individual_3x3.py
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG_SUBDIR = os.path.basename(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "paper_figs", FIG_SUBDIR)
SEEDS = (0, 1, 2)
GREEDY_MATCH_Q = 30
GREEDY_CHARGE_Q = 15.0
GREEDY_RELOC = 0.0
SMOOTH_WINDOW = 10
SELECTED_TASKS = (91, 112, 138, 201, 238, 276, 375, 389, 401)

STYLES = {
    "GAT-PEARL (Ours)": dict(
        line="#C87F00", fill="#E8973A", fill_alpha=0.25,
        ls="-", lw=1.6,
    ),
    "Single task hierarchical SAC Few-Shot Learning": dict(
        line="#6A2380", fill="#9B4FBF", fill_alpha=0.15,
        ls="-.", lw=1.6,
    ),
    "Multi task hierarchical SAC Few-Shot Learning": dict(
        line="#8B4C1B", fill="#D4A574", fill_alpha=0.22,
        ls=(0, (4, 1.5, 1, 1.5)), lw=1.6,
    ),
    "LIO-BC": dict(
        line="#FF1493", fill="#FF69B4", fill_alpha=0.20,
        ls=(0, (8, 2.5, 2, 2.5, 2, 2.5)), lw=1.6,
    ),
    "Hierarchical SAC": dict(
        line="#2C82BE", fill="#4A9BD4", fill_alpha=0.25,
        ls=(0, (1, 1)), lw=1.6,
    ),
    "Centralized SAC": dict(
        line="#226C31", fill="#4CAF6E", fill_alpha=0.20,
        ls="--", lw=1.6,
    ),
    "Rule-based Greedy": dict(
        line="#999999", fill="#D9D9D9", fill_alpha=0.25,
        ls=(9, (1, 5)), lw=1.6,
    ),
}
PLOT_ORDER = (
    "GAT-PEARL (Ours)",
    "Single task hierarchical SAC Few-Shot Learning",
    "Multi task hierarchical SAC Few-Shot Learning",
    "LIO-BC",
    "Hierarchical SAC",
    "Centralized SAC",
    "Rule-based Greedy",
)


def load_series(path, xcol, ycol):
    df = pd.read_csv(path)
    if len(df) == 0:
        raise ValueError(f"{path} 为空")
    s = df.set_index(xcol)[ycol].astype(float).sort_index()
    s.index = s.index.astype(int)
    if s.index.has_duplicates:
        raise ValueError(f"{path} 的 {xcol} 有重复")
    return s


def series_on_grid(s, grid):
    missing = [int(x) for x in grid if x not in s.index]
    if missing:
        raise KeyError(f"缺 epoch {missing[0]}.. 共 {len(missing)} 个")
    return s.loc[grid].to_numpy(dtype=float)


def common_grid(series_list, max_epoch):
    idx = None
    for s in series_list:
        cur = set(int(x) for x in s.index if x <= max_epoch)
        idx = cur if idx is None else idx.intersection(cur)
    grid = np.array(sorted(idx), dtype=int)
    if len(grid) < 2:
        raise ValueError(f"公共 epoch 不足两点: {grid.tolist()}")
    return grid


def smooth(arr, window=SMOOTH_WINDOW):
    if len(arr) < window:
        raise ValueError(f"曲线长度 {len(arr)} 小于平滑窗口 {window}")
    kernel = np.ones(window) / window
    pad = window // 2
    arr_pad = np.pad(arr, pad_width=pad, mode="edge")
    out = np.convolve(arr_pad, kernel, mode="valid")
    return out[: len(arr)]


def greedy_value(tid):
    hits = []
    pattern = os.path.join(ROOT, "results", "greedy", f"task{tid}", "seed0", "*", "summary.json")
    for sj in sorted(glob.glob(pattern)):
        meta = json.load(open(sj))
        if meta["match_q"] != GREEDY_MATCH_Q:
            continue
        if float(meta["reloc"]) != GREEDY_RELOC:
            continue
        if "charge_q" not in meta:
            continue
        if meta["charge_q"] is None:
            continue
        if abs(float(meta["charge_q"]) - GREEDY_CHARGE_Q) > 1e-9:
            continue
        hits.append(float(meta["windows"][0]["R"]))
    if len(hits) != 1:
        raise ValueError(f"task{tid} greedy 应恰好 1 条 match=30/charge=15/reloc=0，实际 {len(hits)}")
    return hits[0]


def require_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def load_seed_matrix(paths, xcol, ycol, max_epoch):
    series = [load_series(require_file(p), xcol, ycol) for p in paths]
    grid = common_grid(series, max_epoch)
    rows = [series_on_grid(s, grid) for s in series]
    return grid, np.stack(rows, axis=0) / 1000.0


def plot_mean_std(ax, x, matrix, style):
    mean = smooth(matrix.mean(axis=0))
    ax.plot(
        x, mean,
        color=style["line"], linewidth=style["lw"], linestyle=style["ls"],
        dash_capstyle="butt",
    )
    if matrix.shape[0] > 1:
        std = smooth(matrix.std(axis=0, ddof=1))
        ax.fill_between(
            x, mean - std, mean + std,
            color=style["fill"], alpha=style["fill_alpha"], linewidth=0,
        )


def plot_3x3():
    os.chdir(ROOT)
    rcParams["font.family"] = ["TeX Gyre Termes", "DejaVu Serif"]
    rcParams["mathtext.fontset"] = "stix"
    rcParams["axes.unicode_minus"] = False
    plt.style.use("seaborn-v0_8-white")

    fig, axes = plt.subplots(3, 3, figsize=(15, 13))

    for idx, tid in enumerate(SELECTED_TASKS):
        row, col = divmod(idx, 3)
        ax = axes[row][col]
        print(f"task {tid}")

        fewshot_paths = [
            os.path.join(ROOT, "results", "fewshot", "meta", f"task{tid}", f"seed{s}", "eval.csv")
            for s in SEEDS
        ]
        warm_paths = [
            os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{s}", "single-task hsac", "eval.csv")
            for s in SEEDS
        ]
        mt369_paths = [
            os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{s}", "multi-task hsac", "eval.csv")
            for s in SEEDS
        ]
        hsac_paths = [
            os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{s}", "hsac", "eval.csv")
            for s in SEEDS
        ]
        csac_paths = [
            os.path.join(ROOT, "results", "csac", f"task{tid}", f"seed{s}", "eval.csv")
            for s in SEEDS
        ]
        lio_paths = [
            os.path.join(ROOT, "results", "lio", f"task{tid}", f"seed{s}", "eval.csv")
            for s in SEEDS
        ]

        x_ours, m_ours = load_seed_matrix(fewshot_paths, "epoch", "return", 1000)
        x_warm, m_warm = load_seed_matrix(warm_paths, "epoch", "return", 1000)
        x_mt369, m_mt369 = load_seed_matrix(mt369_paths, "epoch", "return", 1000)
        x_hsac, m_hsac = load_seed_matrix(hsac_paths, "epoch", "return", 2000)
        x_csac, m_csac = load_seed_matrix(csac_paths, "epoch", "return", 2000)
        x_lio, m_lio = load_seed_matrix(lio_paths, "episode", "R_global", 2000)
        g = greedy_value(tid) / 1000.0

        series = {
            "GAT-PEARL (Ours)": (x_ours, m_ours),
            "Single task hierarchical SAC Few-Shot Learning": (x_warm, m_warm),
            "Multi task hierarchical SAC Few-Shot Learning": (x_mt369, m_mt369),
            "LIO-BC": (x_lio, m_lio),
            "Hierarchical SAC": (x_hsac, m_hsac),
            "Centralized SAC": (x_csac, m_csac),
        }
        for name in PLOT_ORDER:
            if name == "Rule-based Greedy":
                st = STYLES[name]
                ax.plot(
                    x_hsac, np.full_like(x_hsac, g, dtype=float),
                    color=st["line"], linewidth=st["lw"], linestyle=st["ls"],
                    dash_capstyle="butt",
                )
                continue
            x, mat = series[name]
            plot_mean_std(ax, x, mat, STYLES[name])

        ax.set_title(f"Task {tid}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Training Epoch", fontsize=11)
        ax.set_ylabel("Reward (×10³)", fontsize=11)
        ax.tick_params(labelsize=9)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
        ax.set_xlim(int(x_hsac[0]), int(x_hsac[-1]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        print(f"  ours {x_ours[-1]}  warm {x_warm[-1]}  mt369 {x_mt369[-1]}  hsac {x_hsac[-1]}")

    handles, labels = [], []
    for name in PLOT_ORDER:
        st = STYLES[name]
        h, = plt.plot([], [], color=st["line"], linestyle=st["ls"],
                      linewidth=3.5, label=name)
        handles.append(h)
        labels.append(name)
    dummy, = plt.fill([], color="#888888", alpha=0.3, linewidth=0,
                      label="shaded: mean ± 1 std")
    handles.append(dummy)
    labels.append("shaded: mean ± 1 std")
    fig.legend(
        handles, labels, loc="upper center", ncol=2, fontsize=12,
        frameon=True, bbox_to_anchor=(0.5, 0.055),
        handlelength=6.0, handletextpad=0.6, columnspacing=2.5,
        labelspacing=0.5,
    )
    fig.suptitle(
        "Training Performance on 9 Representative Test Tasks",
        fontsize=24, fontweight="bold", y=1.0,
    )
    fig.tight_layout(rect=[0.02, 0.06, 0.98, 0.99])

    os.makedirs(OUT_DIR, exist_ok=True)
    png = os.path.join(OUT_DIR, "individual_3x3.png")
    pdf = os.path.join(OUT_DIR, "individual_3x3.pdf")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(pdf, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {png}")
    print(f"-> {pdf}")


if __name__ == "__main__":
    plot_3x3()

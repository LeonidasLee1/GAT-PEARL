"""
从 Chengdu_data/task_split_5stations.csv 采样训练任务。
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime

TASK_SPLIT_CSV = (
    os.environ["TASK_SPLIT_CSV"]
    if "TASK_SPLIT_CSV" in os.environ
    else "Chengdu_data/task_split_5stations.csv"
)
REFRESH_EVERY = 5
TRAIN_K = 10
EVAL_K = int(os.environ["EVAL_K"]) if "EVAL_K" in os.environ else 5
TASK_STATION_COUNT = int(os.environ["TASK_STATION_COUNT"]) if "TASK_STATION_COUNT" in os.environ else 5
BASE_SEED = 2025
_seen_counts = {}
_last_refresh_iter = -1
_current_train_tasks = None
_eval_tasks_fixed = None


def sample_train_tasks(df_split, k=10, epoch=0, base_seed=2025, seen_counts=None):
    rng = np.random.default_rng(base_seed + epoch)
    train_pool = df_split[
        (df_split["split"] == "train") & (df_split["num_stations"] == TASK_STATION_COUNT)
    ]["task_id"].tolist()
    if len(train_pool) == 0:
        raise ValueError(
            f"训练集中没有 num_stations={TASK_STATION_COUNT} 的任务，请检查 {TASK_SPLIT_CSV}。"
        )

    pool_sorted = sorted(train_pool, key=lambda t: seen_counts.get(t, 0))
    top = pool_sorted[:max(k * 5, k)]
    selected = rng.choice(top, size=min(k, len(top)), replace=False).tolist()

    if seen_counts is not None:
        for t in selected:
            seen_counts[t] = seen_counts.get(t, 0) + 1

    return selected


def select_fixed_eval_tasks(df_split, k=5, seed=2025):
    rng = np.random.default_rng(seed)
    eval_pool = df_split[
        (df_split["split"] == "eval") & (df_split["num_stations"] == TASK_STATION_COUNT)
    ]["task_id"].tolist()
    if len(eval_pool) < k:
        raise ValueError(f"验证集中任务不足：需要 {k} 个，仅有 {len(eval_pool)} 个。")
    eval_tasks = rng.choice(eval_pool, size=k, replace=False).tolist()
    print(f"[Eval Tasks Fixed] num_stations={TASK_STATION_COUNT} -> {eval_tasks}")
    return eval_tasks


def sample_train_eval_test_tasks(par_cd=None, iteration=0, save_dir=None, *, seed):
    global _last_refresh_iter, _current_train_tasks, _seen_counts, _eval_tasks_fixed

    if not os.path.exists(TASK_SPLIT_CSV):
        raise FileNotFoundError(f"未找到 {TASK_SPLIT_CSV}")

    df_split = pd.read_csv(TASK_SPLIT_CSV)

    if _eval_tasks_fixed is None:
        _eval_tasks_fixed = select_fixed_eval_tasks(df_split, k=EVAL_K, seed=BASE_SEED + seed)

    test_tasks = df_split[df_split["split"] == "test"]["task_id"].tolist()

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        log_path = os.path.join(save_dir, "train_task_log.csv")
    else:
        os.makedirs("task_split", exist_ok=True)
        log_path = os.path.join("task_split", "train_task_log.csv")

    if (iteration - _last_refresh_iter) >= REFRESH_EVERY or _current_train_tasks is None or iteration == 0:
        epoch_idx = iteration // REFRESH_EVERY
        new_train_tasks = sample_train_tasks(
            df_split=df_split,
            k=TRAIN_K,
            epoch=epoch_idx,
            base_seed=BASE_SEED + seed,
            seen_counts=_seen_counts
        )
        _current_train_tasks = new_train_tasks
        _last_refresh_iter = iteration

        log_exists = os.path.exists(log_path)
        with open(log_path, "a") as f:
            if not log_exists:
                f.write("timestamp,iteration,train_tasks\n")
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S},{iteration},{new_train_tasks}\n")

        print(f"[Train Task Refresh @Iter {iteration}] -> {new_train_tasks}")
        print(f"任务日志已保存至：{log_path}")

    return _current_train_tasks, _eval_tasks_fixed, test_tasks


def sample_train_test_tasks(K_TRAIN=10, par_cd=None, iteration=0, save_dir=None, *, seed):
    global _last_refresh_iter, _current_train_tasks, _seen_counts, _eval_tasks_fixed

    if not os.path.exists(TASK_SPLIT_CSV):
        raise FileNotFoundError(f"未找到 {TASK_SPLIT_CSV}")

    df_split = pd.read_csv(TASK_SPLIT_CSV)

    if _eval_tasks_fixed is None:
        _eval_tasks_fixed = select_fixed_eval_tasks(df_split, k=EVAL_K, seed=BASE_SEED + seed)

    test_tasks = df_split[df_split["split"] == "test"]["task_id"].tolist()

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        log_path = os.path.join(save_dir, "train_task_log.csv")
    else:
        os.makedirs("task_split", exist_ok=True)
        log_path = os.path.join("task_split", "train_task_log.csv")

    if (iteration - _last_refresh_iter) >= REFRESH_EVERY or _current_train_tasks is None or iteration == 0:
        epoch_idx = iteration // REFRESH_EVERY
        new_train_tasks = sample_train_tasks(
            df_split=df_split,
            k=K_TRAIN,
            epoch=epoch_idx,
            base_seed=BASE_SEED + seed,
            seen_counts=_seen_counts
        )
        _current_train_tasks = new_train_tasks
        _last_refresh_iter = iteration

        log_exists = os.path.exists(log_path)
        with open(log_path, "a") as f:
            if not log_exists:
                f.write("timestamp,iteration,train_tasks\n")
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S},{iteration},{new_train_tasks}\n")

        print(f"[Train Task Refresh @Iter {iteration}] -> {new_train_tasks}")
        print(f"任务日志已保存至：{log_path}")

    return _current_train_tasks, _eval_tasks_fixed, test_tasks


if __name__ == "__main__":
    train, evals, tests = sample_train_eval_test_tasks(iteration=0, save_dir="./task_split", seed=0)
    print("\n=== 当前采样结果 ===")
    print(f"Train Tasks: {train}")
    print(f"Eval Tasks : {evals}")
    print(f"Test Tasks : {tests}")

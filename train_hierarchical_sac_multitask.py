"""Hierarchical SAC from-scratch：训练 Central + Area agents（单布局 / 多布局联合训练）。

多布局联合训练（multi-task HSAC baseline）：
  --task-split train 从 task_split CSV 读全部 369 个 train 布局，每个 epoch 用其中一个，
  所有布局共用同一套 Area / Central 权重与同一个 replay buffer。产物是一份 ckpt，

产物目录（任务/种子自动分层，便于跨 task、跨 seed 汇总）：
  reruns/<exp-name>/<task标签>/seed<N>/<save-file>/
  <task标签>   = task<id>（--task-id）或 layout JSON 的文件名主干（--layout-json）
  <save-file>  = --save-file，缺省为 %Y%m%d_%H%M%S 时间戳
  例：reruns/hsac/task389/seed0/20261130_201234/{model_params,tensorboard,*.csv,*.json}
  批量跑同一 task 的多个 seed 时目录天然互不覆盖：task389/seed0、task389/seed1 ...

布局来源（--task-id 与 --layout-json 二选一）：
  --task-id       par_cd.tasks[task_id]（默认 389）
  --layout-json   {"task": [[station_flag, piles, occupied_piles], ...]}，长度 = num_areas；
                  occupied_piles 是「已被占用的桩数」，开局一般全 0。
"""
import argparse
import copy
import csv
import datetime
import inspect
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("AREA_LOG_SIG_MIN", "-20")
os.environ.setdefault("AREA_LOG_SIG_MAX", "2")
os.environ.setdefault("CARS_CSV", "Chengdu_data/Cars/New_Cars_Chengdu.csv")

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from Class.Set import Operation_Action
from Loaddata import DataPaths, LoadData
from Parameters import Parameters_CD, Parameters_PEARL
from pearl.algorithm.buffers import SharedGraphReplayBuffer, SimpleReplayBuffer
from pearl.algorithm.central_agent import CentralAgent
from pearl.algorithm.meta_learner import result_dir_for
from pearl.algorithm.sac import SAC
from pearl.algorithm.sac import par_pearl as sac_par_pearl
from seed_utils import set_global_seed
from Simulator import (
    PeriodSimulation_Heuristic,
    get_adj,
    get_global_observation,
    get_observation,
)
from utils import nearest_charging_from_task

par_cd = Parameters_CD()
par_pearl = Parameters_PEARL()

_TRAVEL = LoadData().build_travel_matrices(area_order=par_cd.Areas)
par_cd.TravelDisMat, par_cd.TravelSocCostMat, par_cd.TravelTimeMat, par_cd.TravelFareMat, par_cd.TravelCostMat = _TRAVEL

N_AREAS = par_cd.num_areas
ACTION_DIM = 6 * N_AREAS

OBS_SCALE = 50.0


def override_hyper(name: str, value) -> None:
    setattr(sac_par_pearl, name, value)
    setattr(par_pearl, name, value)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Hierarchical SAC from-scratch（Central + SAC Area agents，无 encoder），"
                    "单布局训练 / --task-split 多布局联合训练",
    )
    p.add_argument("--exp-name", type=str, default="hsac", help="结果根目录名")
    p.add_argument("--save-file", type=str, default=None, help="产物目录名")
    layout = p.add_mutually_exclusive_group()
    layout.add_argument("--task-id", type=int, default=389, help="训练布局 id，与 --layout-json / --stations / --task-split 四选一")
    layout.add_argument("--layout-json", type=str, default=None, help="自定义布局 JSON")
    layout.add_argument("--stations", type=str, default=None, help="逗号分隔的有站区域下标，可用 --piles 覆盖桩数")
    layout.add_argument("--task-split", type=str, default=None, choices=["train", "eval", "test"],
                        help="多布局联合训练：读取该 split 的全部布局，每个 epoch 轮换一个，共享权重与 buffer")
    p.add_argument("--task-split-csv", type=str, default="Chengdu_data/task_split_5stations.csv",
                   help="--task-split 使用的划分 CSV")
    p.add_argument("--eval-task-ids", type=str, default=None,
                   help="多布局训练时用于评估和选 best 的布局，逗号分隔；不传则从 eval split 抽取。不能与训练布局重叠")
    p.add_argument("--eval-k", type=int, default=5, help="从 eval split 抽取的评估布局数量")
    p.add_argument("--layout-order", type=str, default="cycle", choices=["cycle", "shuffle"],
                   help="多布局遍历顺序：cycle 按 task_id 升序轮换，shuffle 每个 pass 重新打乱")
    p.add_argument("--epochs", type=int, default=1000, help="训练轮数")
    p.add_argument("--seed", type=int, default=0, help="随机种子")
    p.add_argument("--rollouts-per-epoch", type=int, default=1, help="每个 epoch 收集的轨迹条数")
    p.add_argument("--area-updates", type=int, default=5, help="每个 epoch 每个 Area agent 的更新次数")
    p.add_argument("--area-batch-size", type=int, default=16, help="Area 更新的 batch 大小")
    p.add_argument("--central-updates", type=int, default=3, help="每个 epoch Central agent 的更新次数")
    p.add_argument("--central-batch-size", type=int, default=32, help="Central 更新的 batch 大小")
    p.add_argument("--buffer-max-size", type=int, default=4096, help="RL buffer 上限")
    p.add_argument("--eval-every", type=int, default=10, help="每隔多少 epoch 评估一次")
    p.add_argument("--eval-runs", type=int, default=1, help="每次评估跑几条轨迹")
    p.add_argument("--save-every", type=int, default=200, help="每隔多少 epoch 保存一次")
    p.add_argument("--train-orders-file-id", type=int, default=None, help="固定训练需求场景；不传则按 epoch 轮换")
    p.add_argument("--eval-orders-file-id", type=int, default=None, help="评估需求场景")
    p.add_argument("--cars-csv", type=str, default=os.environ["CARS_CSV"], help="车辆 CSV；--cars-scenario 非 Medium 时会被覆盖")
    p.add_argument("--cars-scenario", type=str, default="Medium", choices=["Small", "Medium", "Large"], help="车辆规模")
    p.add_argument("--device", type=str, default="auto", help="计算设备")
    p.add_argument("--gpu-headroom-mb", type=int, default=6000, help="auto 选卡时的显存预留")
    p.add_argument("--area-policy-lr", type=float, default=None, help="Area actor 学习率")
    p.add_argument("--area-qf-lr", type=float, default=None, help="Area critic 学习率")
    p.add_argument("--central-pi-lr", type=float, default=None, help="Central actor 学习率")
    p.add_argument("--central-qf-lr", type=float, default=None, help="Central critic 学习率")
    p.add_argument("--alpha-init", type=float, default=0.01, help="Area 熵温度初值")
    p.add_argument("--alpha-lr", type=float, default=3e-3, help="Area 熵温度学习率")
    p.add_argument("--alpha-min", type=float, default=None, help="Area 熵温度下界")
    p.add_argument("--target-entropy-scale", type=float, default=None, help="Area 目标熵缩放系数")
    p.add_argument("--central-alpha-init", type=float, default=5e-4, help="Central 熵温度初值")
    p.add_argument("--central-alpha-lr", type=float, default=3e-3, help="Central 熵温度学习率")
    p.add_argument("--no-area-reward-rescale", action="store_true", help="Area 奖励不再按区域数再除一次")
    p.add_argument("--area-reward-scale", type=float, default=30.0, help="Area 奖励缩放倍数")
    p.add_argument("--no-tensorboard", action="store_true", help="不写 TensorBoard")
    p.add_argument("--skip-existing", action="store_true", help="最后一个 epoch 的 ckpt 已存在则跳过")
    p.add_argument("--no-save-weights", action="store_true", help="不保存权重")
    p.add_argument("--init-from", type=str, default=None, help="从同架构 hsac ckpt 热启动")
    p.add_argument("--init-tag", type=str, default="best", help="热启动加载的 ckpt 标签")
    p.add_argument("--piles", type=int, default=None, help="覆盖每个充电站的桩数")
    p.add_argument("--orders-scenario", type=str, default="Medium", choices=["Low", "Medium", "High"], help="订单需求场景")
    return p


def resolve_model_dir(path: str) -> str:
    if os.path.isdir(os.path.join(path, "model_params")):
        return os.path.join(path, "model_params")
    if os.path.isdir(os.path.join(path, "area_0")):
        return path
    raise FileNotFoundError(f"--init-from {path} 下既没有 model_params/ 也没有 area_0/")


def resolve_device(name: str, headroom_mb: int) -> torch.device:
    if name == "auto":
        from gpu_picker import pick_gpu

        return pick_gpu(headroom_mb=headroom_mb, max_wait_seconds=300)
    return torch.device(name)


def _area_soft_update_tau() -> float:
    defaults = inspect.signature(SAC.soft_target_update).parameters["tau"].default
    return float(defaults)


def build_task(task_id: int):
    if not 0 <= task_id < len(par_cd.tasks):
        raise IndexError(f"--task-id {task_id} 超出布局范围 [0, {len(par_cd.tasks)})")
    return copy.deepcopy(par_cd.tasks[task_id])


def set_station_piles(task, piles: int):
    if piles < 1:
        raise ValueError(f"--piles 必须 >= 1，收到 {piles}")
    out = copy.deepcopy(task)
    n_stations = 0
    for cell in out:
        if cell[0] > 0:
            cell[1] = int(piles)
            cell[2] = 0
            n_stations += 1
    if n_stations == 0:
        raise ValueError("布局没有任何充电站，无法设置 --piles")
    return out


def load_split_task_ids(csv_path: str, split: str) -> list[int]:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"task split CSV 不存在：{csv_path}")
    df = pd.read_csv(csv_path)
    missing = {"task_id", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} 缺少列 {sorted(missing)}")
    ids = sorted(int(x) for x in df.loc[df["split"] == split, "task_id"])
    if not ids:
        raise ValueError(f"{csv_path} 里没有 split={split!r} 的布局")
    return ids


def parse_task_ids(spec: str) -> list[int]:
    ids = [int(part.strip()) for part in spec.split(",") if part.strip()]
    if not ids:
        raise ValueError("--eval-task-ids 不能为空")
    if len(set(ids)) != len(ids):
        raise ValueError(f"--eval-task-ids 有重复 task_id：{spec}")
    for i in ids:
        if not 0 <= i < len(par_cd.tasks):
            raise ValueError(f"--eval-task-ids 的 task_id {i} 超出 [0, {len(par_cd.tasks)})")
    return ids


def sample_eval_layout_ids(
    csv_path: str, train_ids, k: int, seed: int
) -> list[int]:
    if k < 1:
        raise ValueError(f"--eval-k 必须 >= 1，收到 {k}")
    pool = [tid for tid in load_split_task_ids(csv_path, "eval") if tid not in set(train_ids)]
    if len(pool) < k:
        raise ValueError(
            f"eval split 扣掉训练布局后只剩 {len(pool)} 个，不够 --eval-k={k}；"
            f"请调小 --eval-k，或用 --eval-task-ids 显式指定"
        )
    rng = np.random.default_rng(seed)
    picked = sorted(int(x) for x in rng.choice(pool, size=k, replace=False))
    print(f"[eval] seed={seed} 从 {len(pool)} 个候选 eval 布局中抽 {k} 个 -> {picked}")
    return picked


def parse_station_indices(spec: str) -> list[int]:
    ids = [int(part.strip()) for part in spec.split(",")]
    if not ids:
        raise ValueError("--stations 不能为空")
    seen = set()
    for i in ids:
        if not 0 <= i < N_AREAS:
            raise ValueError(f"--stations 下标 {i} 超出 [0, {N_AREAS})")
        if i in seen:
            raise ValueError(f"--stations 有重复下标 {i}: {spec}")
        seen.add(i)
    return ids


def build_task_from_stations(station_ids: list[int], piles: int):
    if piles < 1:
        raise ValueError(f"--piles 必须 >= 1，收到 {piles}")
    task = [[0, 0, 0] for _ in range(N_AREAS)]
    for i in station_ids:
        task[i] = [1, int(piles), 0]
    return task


def load_layout_task(path: str):
    cells = json.loads(Path(path).read_text(encoding="utf-8"))["task"]
    if len(cells) != N_AREAS:
        raise ValueError(f"layout {path} 有 {len(cells)} 个区域，与 num_areas={N_AREAS} 不一致")
    task = []
    for area_index, cell in enumerate(cells):
        station_flag, piles, occupied_piles = cell
        if int(station_flag) not in (0, 1):
            raise ValueError(f"layout {path} 第 {area_index} 格 station_flag={station_flag}，应为 0/1")
        if int(piles) < 0 or int(occupied_piles) < 0 or int(occupied_piles) > int(piles):
            raise ValueError(
                f"layout {path} 第 {area_index} 格 piles={piles}/occupied={occupied_piles} 不合法"
            )
        if int(station_flag) == 1 and int(piles) == 0:
            raise ValueError(
                f"layout {path} 第 {area_index} 格 station_flag=1 但 piles=0，"
                f"没有桩位的站会让占用率计算除零"
            )
        task.append([int(station_flag), int(piles), int(occupied_piles)])
    if not any(cell[0] > 0 for cell in task):
        raise ValueError(f"layout {path} 没有任何充电站（station_flag=1），仿真无法构造最近站表")
    return task


def station_area_ids(task) -> list[int]:
    return [int(par_cd.Areas[i]) for i, cell in enumerate(task) if cell[0] > 0]


def orders_dir_for(scenario: str) -> Path:
    if "ORDERS_DIR" in os.environ:
        return Path(os.environ["ORDERS_DIR"])
    return Path(f"Chengdu_data/Orders_{scenario}")


def cars_csv_for(scenario: str) -> Path:
    if scenario == "Medium":
        return Path("Chengdu_data/Cars/New_Cars_Chengdu.csv")
    return Path(f"Chengdu_data/Cars/New_Cars_Chengdu_{scenario}.csv")


def load_scenario(orders_file_id: int, cars_csv: str, orders_dir: Path):
    paths = DataPaths(
        cars=Path(cars_csv),
        orders=Path(orders_dir) / f"task_{int(orders_file_id):03d}_orders.csv",
    )
    loader = LoadData(paths)
    return loader.to_order_objects(), loader.to_car_objects()


def neutral_central_action() -> dict:
    return dict(
        delta=np.zeros(N_AREAS),
        q=np.ones(N_AREAS),
        p=np.zeros(N_AREAS),
    )


def to_operation_action(action: np.ndarray) -> Operation_Action:
    new_action = (np.asarray(action) + 1) * par_pearl.max_action
    oa = Operation_Action()
    oa.low_SOC_matching["origin"] = new_action[0:N_AREAS]
    oa.low_SOC_relocation["origin"] = new_action[N_AREAS:2 * N_AREAS]
    oa.low_SOC_charging["origin"] = new_action[2 * N_AREAS:3 * N_AREAS]
    oa.high_SOC_matching["origin"] = new_action[3 * N_AREAS:4 * N_AREAS]
    oa.high_SOC_relocation["origin"] = new_action[4 * N_AREAS:5 * N_AREAS]
    oa.high_SOC_charging["origin"] = new_action[5 * N_AREAS:6 * N_AREAS]
    oa.low_SOC_matching["dynamic"] = np.zeros(N_AREAS)
    oa.low_SOC_relocation["dynamic"] = np.zeros(N_AREAS)
    oa.low_SOC_charging["dynamic"] = np.zeros(N_AREAS)
    oa.high_SOC_matching["dynamic"] = np.zeros(N_AREAS)
    oa.high_SOC_relocation["dynamic"] = np.zeros(N_AREAS)
    oa.high_SOC_charging["dynamic"] = np.zeros(N_AREAS)
    return oa


def advance_idle_cars(Cars, period) -> None:
    for car in Cars:
        if car.state == 0 and period[0] <= car.timeline < period[1]:
            car.timeline = period[1]


def episode_seed(base_seed: int, epoch: int, rollout_i: int) -> int:
    return int(base_seed) * 1_000_003 + int(epoch) * 97 + int(rollout_i)


def run_episode(
    *,
    task,
    agents,
    central_agent,
    orders_file_id: int,
    orders_dir: Path,
    cars_csv: str,
    deterministic: bool,
    seed: int,
    epoch: int,
    central_ratio: float,
    area_ratio: float,
    area_buffer: SharedGraphReplayBuffer | None,
    central_buffer: SimpleReplayBuffer | None,
) -> dict:
    task = copy.deepcopy(task)
    set_global_seed(seed)
    Orders, Cars = load_scenario(orders_file_id, cars_csv, orders_dir)
    stations, nearest_soc, nearest_pos = nearest_charging_from_task(task)

    for agent in agents:
        agent.policy.is_deterministic = deterministic
        agent.train(not deterministic)
    central_agent.policy.train(not deterministic)

    R_comp = {"order": 0.0, "relocation": 0.0, "charge": 0.0, "wait": 0.0, "abandon": 0.0}
    R_global_sum = 0.0
    penalty_sum = 0.0
    served = 0
    abandoned = 0
    period_metrics = []
    act_abs_sum = 0.0
    act_sat_sum = 0.0
    score_by_cat_sum = np.zeros(6)
    steps = 0

    cached = None

    for period_index, period in enumerate(par_cd.Periods):
        is_last_period = period_index == len(par_cd.Periods) - 1

        if cached is None:
            current_global_obs = get_global_observation(Orders, Cars, period, task)
            a_central = central_agent.select_action(current_global_obs, eval_mode=deterministic)

            obs = get_observation(task, Orders, Cars, period, period_index, a_central) / OBS_SCALE
            adj = get_adj(task)
        else:
            current_global_obs = cached["global_obs"]
            a_central = cached["action"]
            obs = cached["obs"]
            adj = cached["adj"]
        actions = []
        operation_actions = []
        for agent in agents:
            action = agent.get_action(obs, adj)
            actions.append(action)
            operation_actions.append(to_operation_action(action))

        act_matrix = np.asarray(actions, dtype=np.float64)
        act_abs_sum += float(np.abs(act_matrix).mean())
        act_sat_sum += float((np.abs(act_matrix) > 0.95).mean())
        scores = (act_matrix + 1) * par_pearl.max_action
        score_by_cat_sum += scores.reshape(N_AREAS, 6, N_AREAS).mean(axis=(0, 2))
        steps += 1

        R_global, R_list, penalty, R_components, _, metrics = PeriodSimulation_Heuristic(
            Orders,
            Cars,
            period,
            period_index,
            operation_actions,
            stations,
            nearest_soc,
            nearest_pos,
            task,
            a_central,
        )

        for key, value in R_components.items():
            R_comp[key] += value
        R_global_sum += R_global
        penalty_sum += float(penalty)
        served += metrics["order_count"]
        abandoned += metrics["abandon_count"]

        period_hi = period[1] + 1 if is_last_period else period[1]
        period_orders = [o for o in Orders if period[0] <= o.pickup_time_waiting < period_hi]
        occupancy_by_area = {}
        for area in stations:
            idx = par_cd.Areas.index(area)
            occupancy_by_area[int(area)] = task[idx][2] / task[idx][1]

        period_metrics.append(
            {
                "epoch": epoch,
                "period_index": period_index,
                "wait_time": metrics["wait_time"],
                "charge_count": metrics["charge_count"],
                "order_count": metrics["order_count"],
                "order_charge_ratio": metrics["order_charge_ratio"],
                "R_order": R_components["order"],
                "R_relocation": R_components["relocation"],
                "R_charge": R_components["charge"],
                "R_wait": R_components["wait"],
                "R_abandon": R_components["abandon"],
                "R_global": R_global,
                "penalty": float(penalty),
                "total_orders": len(period_orders),
                "served_orders": sum(1 for o in period_orders if o.pickup_flag),
                "abandoned_orders": sum(1 for o in period_orders if o.abandon_flag),
                "occupancy_by_area": occupancy_by_area,
                "central_delta": np.asarray(a_central["delta"]).tolist(),
                "central_q": np.asarray(a_central["q"]).tolist(),
                "central_p": np.asarray(a_central["p"]).tolist(),
                "area_actions": [np.asarray(a).tolist() for a in actions],
            }
        )

        advance_idle_cars(Cars, period)
        done = is_last_period

        if done:
            next_global_obs, next_obs, next_adj = current_global_obs, obs, adj
        else:
            next_period = [period[0] + par_cd.period_length, period[1] + par_cd.period_length]
            next_global_obs = get_global_observation(Orders, Cars, next_period, task)
            a_central_next = central_agent.select_action(next_global_obs, eval_mode=deterministic)
            next_obs = get_observation(
                task, Orders, Cars, next_period, period_index + 1, a_central_next
            ) / OBS_SCALE
            next_adj = adj
            cached = {
                "global_obs": next_global_obs,
                "action": a_central_next,
                "obs": next_obs,
                "adj": next_adj,
            }

        if central_buffer is not None:
            central_buffer.add(
                current_global_obs,
                np.concatenate([a_central["delta"], a_central["q"], a_central["p"]]),
                np.array([(R_global - par_pearl.lambda_penalty * penalty) / central_ratio]),
                next_global_obs,
                np.array([float(done)]),
            )
        if area_buffer is not None:
            area_buffer.add_step_all_areas(
                obs=obs[0],
                next_obs=next_obs[0],
                done=np.array([float(done)], dtype=np.float32),
                adj=adj[0],
                next_adj=next_adj[0],
                actions=np.asarray(actions, dtype=np.float32),
                rewards=np.asarray(R_list, dtype=np.float32).reshape(N_AREAS, 1) / area_ratio,
            )

    return {
        "period_metrics": period_metrics,
        "R_components": R_comp,
        "R_global": R_global_sum,
        "penalty": penalty_sum,
        "n_orders": len(Orders),
        "served": served,
        "abandoned": abandoned,
        "action_stats": {
            "action_abs_mean": act_abs_sum / steps,
            "action_sat_frac": act_sat_sum / steps,
            "score_match": (score_by_cat_sum[0] + score_by_cat_sum[3]) / 2 / steps,
            "score_reloc": (score_by_cat_sum[1] + score_by_cat_sum[4]) / 2 / steps,
            "score_charge": (score_by_cat_sum[2] + score_by_cat_sum[5]) / 2 / steps,
        },
    }


def episode_return(R_components: dict) -> float:
    return (
        R_components["order"]
        - R_components["relocation"]
        - R_components["charge"]
        - R_components["wait"]
        - R_components["abandon"]
    )


def evaluate(
    *,
    task,
    agents,
    central_agent,
    eval_orders_file_id: int,
    orders_dir: Path,
    cars_csv: str,
    seed: int,
    runs: int,
    epoch: int,
    central_ratio: float,
    area_ratio: float,
) -> dict:
    returns, fulfillments, served, abandoned, totals = [], [], [], [], []
    action_stats = []
    last_metrics = None
    for run in range(runs):
        out = run_episode(
            task=task,
            agents=agents,
            central_agent=central_agent,
            orders_file_id=eval_orders_file_id,
            orders_dir=orders_dir,
            cars_csv=cars_csv,
            deterministic=True,
            seed=seed + run,
            epoch=epoch,
            central_ratio=central_ratio,
            area_ratio=area_ratio,
            area_buffer=None,
            central_buffer=None,
        )
        returns.append(episode_return(out["R_components"]))
        fulfillments.append(out["served"] / out["n_orders"])
        served.append(out["served"])
        abandoned.append(out["abandoned"])
        totals.append(out["n_orders"])
        action_stats.append(out["action_stats"])
        last_metrics = out["period_metrics"]
    return {
        "return": float(np.mean(returns)),
        "fulfillment_rate": float(np.mean(fulfillments)),
        "served_orders": float(np.mean(served)),
        "abandoned_orders": float(np.mean(abandoned)),
        "total_orders": float(np.mean(totals)),
        "period_metrics": last_metrics,
        "action_stats": {
            key: float(np.mean([s[key] for s in action_stats])) for key in action_stats[0]
        },
    }


def evaluate_multitask(
    *,
    tasks: dict,
    agents,
    central_agent,
    eval_orders_file_id: int,
    orders_dir: Path,
    cars_csv: str,
    seed: int,
    runs: int,
    epoch: int,
    central_ratio: float,
    area_ratio: float,
) -> dict:
    per_layout = {}
    for task_id, task in tasks.items():
        per_layout[task_id] = evaluate(
            task=task,
            agents=agents,
            central_agent=central_agent,
            eval_orders_file_id=eval_orders_file_id,
            orders_dir=orders_dir,
            cars_csv=cars_csv,
            seed=seed,
            runs=runs,
            epoch=epoch,
            central_ratio=central_ratio,
            area_ratio=area_ratio,
        )
    outs = list(per_layout.values())
    action_keys = outs[0]["action_stats"].keys()
    return {
        "return": float(np.mean([o["return"] for o in outs])),
        "fulfillment_rate": float(np.mean([o["fulfillment_rate"] for o in outs])),
        "served_orders": float(np.mean([o["served_orders"] for o in outs])),
        "abandoned_orders": float(np.mean([o["abandoned_orders"] for o in outs])),
        "total_orders": float(np.mean([o["total_orders"] for o in outs])),
        "period_metrics": outs[0]["period_metrics"],
        "action_stats": {
            key: float(np.mean([o["action_stats"][key] for o in outs])) for key in action_keys
        },
        "per_layout": per_layout,
    }


def save_checkpoint(agents, central_agent, model_dir: str, tag, include_optimizers: bool) -> None:
    for area_index, agent in enumerate(agents):
        area_dir = os.path.join(model_dir, f"area_{area_index}")
        os.makedirs(area_dir, exist_ok=True)
        ckpt = {
            "policy": agent.policy.state_dict(),
            "qf1": agent.qf1.state_dict(),
            "qf2": agent.qf2.state_dict(),
            "target_qf1": agent.target_qf1.state_dict(),
            "target_qf2": agent.target_qf2.state_dict(),
            "log_alpha": agent.log_alpha.detach().clone(),
            "alpha": agent.alpha.detach().clone(),
            "target_entropy": agent.target_entropy,
        }
        if include_optimizers:
            ckpt["policy_optimizer"] = agent.policy_optimizer.state_dict()
            ckpt["qf_optimizer"] = agent.qf_optimizer.state_dict()
            ckpt["alpha_optimizer"] = agent.alpha_optimizer.state_dict()
        torch.save(ckpt, os.path.join(area_dir, f"checkpoint_{tag}.pt"))
    central_agent.save_model(tag, save_dir=model_dir, include_optimizers=include_optimizers)


def csv_append(path: str, row) -> None:
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


def init_agents_from_ckpt(agents, central_agent, model_dir: str, tag) -> None:
    for area_index, agent in enumerate(agents):
        path = os.path.join(model_dir, f"area_{area_index}", f"checkpoint_{tag}.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"--init-from 缺少 area ckpt: {path}")
        ckpt = torch.load(path, map_location=agent.device)
        for name in ("policy", "qf1", "qf2", "target_qf1", "target_qf2"):
            getattr(agent, name).load_state_dict(ckpt[name])
        with torch.no_grad():
            agent.log_alpha.copy_(ckpt["log_alpha"].to(agent.log_alpha.device))
            agent.alpha = agent.log_alpha.exp().clamp(
                min=par_pearl.alpha_min, max=par_pearl.alpha_max
            )

    central_path = os.path.join(model_dir, "central_agent", f"checkpoint_{tag}.pt")
    if not os.path.exists(central_path):
        raise FileNotFoundError(f"--init-from 缺少 central ckpt: {central_path}")
    central_ckpt = torch.load(central_path, map_location=central_agent.device)
    for key, module in (
        ("policy_state_dict", central_agent.policy),
        ("q1_state_dict", central_agent.q1),
        ("q2_state_dict", central_agent.q2),
        ("q1_tgt_state_dict", central_agent.q1_tgt),
        ("q2_tgt_state_dict", central_agent.q2_tgt),
    ):
        module.load_state_dict(central_ckpt[key])
    with torch.no_grad():
        central_agent.log_alpha.copy_(central_ckpt["log_alpha"].to(central_agent.device))
        central_agent.alpha = central_agent.log_alpha.exp()

    print(f"[init] 从 {model_dir} (tag={tag}) 完整加载："
          f"{len(agents)} 个 area agent + central_agent，形状全部匹配")
    print(f"[init]   area alpha={agents[0].alpha.item():.5f} "
          f"| central alpha={central_agent.alpha.item():.5f}；优化器已重建")


def init_csv_logs(task_root: str, station_ids, *, multitask: bool = False) -> dict:
    files = {
        "train_stats": os.path.join(task_root, "train_stats.csv"),
        "reward_components": os.path.join(task_root, "reward_components.csv"),
        "eval": os.path.join(task_root, "eval.csv"),
        "eval_by_layout": os.path.join(task_root, "eval_by_layout.csv"),
        "period_stats": os.path.join(task_root, "period_stats.csv"),
        "env_config": os.path.join(task_root, "env_config.json"),
        "best_eval": os.path.join(task_root, "best_eval.json"),
        "manifest": os.path.join(task_root, "manifest.json"),
    }
    if multitask:
        files["train_layouts"] = os.path.join(task_root, "train_layouts.csv")
    with open(files["train_stats"], "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch",
            "area_policy_loss", "area_qf_loss", "area_alpha_loss", "area_alpha",
            "area_policy_entropy", "area_entropy_bonus", "area_q_term",
            "central_pi_loss", "central_q_loss", "central_alpha",
            "area_buffer_size", "central_buffer_size",
        ])
    with open(files["reward_components"], "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "order", "relocation", "charge", "wait", "abandon", "total",
            "R_global", "penalty", "penalty_cost", "reconcile_gap", "fulfillment_rate",
            "served_orders", "abandoned_orders", "n_orders",
        ])
    with open(files["eval"], "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "return", "fulfillment_rate",
            "served_orders", "abandoned_orders", "total_orders",
            "action_abs_mean", "action_sat_frac",
            "score_match", "score_reloc", "score_charge",
        ])
    with open(files["eval_by_layout"], "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "task_id", "return", "fulfillment_rate",
            "served_orders", "abandoned_orders", "total_orders",
            "action_abs_mean", "action_sat_frac",
            "score_match", "score_reloc", "score_charge",
        ])
    if multitask:
        with open(files["train_layouts"], "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "task_id", "layout_pass"])
    header = [
        "epoch", "period_index",
        "wait_time", "charge_count", "order_count", "order_charge_ratio",
        "R_order", "R_relocation", "R_charge", "R_wait", "R_abandon", "R_global",
        "penalty",
        "total_orders", "served_orders", "abandoned_orders", "fulfillment_rate",
        "charging_occupancy_avg",
    ]
    header.extend(f"occupancy_{sid}" for sid in station_ids)
    with open(files["period_stats"], "w", newline="") as f:
        csv.writer(f).writerow(header)
    return files


def write_period_stats(path: str, period_metrics, station_ids) -> None:
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        for pm in period_metrics:
            occ = pm["occupancy_by_area"]
            row = [
                pm["epoch"], pm["period_index"],
                f"{pm['wait_time']:.2f}", pm["charge_count"], pm["order_count"],
                f"{pm['order_charge_ratio']:.4f}",
                f"{pm['R_order']:.2f}", f"{pm['R_relocation']:.2f}", f"{pm['R_charge']:.2f}",
                f"{pm['R_wait']:.2f}", f"{pm['R_abandon']:.2f}", f"{pm['R_global']:.2f}",
                f"{pm['penalty']:.6f}",
                pm["total_orders"], pm["served_orders"], pm["abandoned_orders"],
                pm["served_orders"] / pm["total_orders"],
                float(np.mean([occ[sid] for sid in station_ids])),
            ]
            row.extend(occ[sid] for sid in station_ids)
            writer.writerow(row)


def area_transition(area_buffer: SharedGraphReplayBuffer, area_index: int, batch_size: int, device):
    batch = area_buffer.sample(batch_size, area_index=area_index)
    return [
        torch.as_tensor(batch[key], dtype=torch.float32, device=device)
        for key in ("cur_obs", "actions", "rewards", "next_obs", "dones", "adj", "next_adj")
    ]


def main(args=None) -> None:
    if args is None:
        args = build_parser().parse_args()

    if args.eval_every < 1:
        raise ValueError(f"--eval-every 必须 >= 1，收到 {args.eval_every}")
    if args.save_every < 1:
        raise ValueError(f"--save-every 必须 >= 1，收到 {args.save_every}")
    if args.eval_runs < 1:
        raise ValueError(f"--eval-runs 必须 >= 1，收到 {args.eval_runs}")
    if args.rollouts_per_epoch < 1:
        raise ValueError(f"--rollouts-per-epoch 必须 >= 1，收到 {args.rollouts_per_epoch}")
    if args.epochs < 1:
        raise ValueError(f"--epochs 必须 >= 1，收到 {args.epochs}")

    multitask = args.task_split is not None
    layout_ids: list[int] = []
    tasks_by_id: dict[int, list] = {}
    eval_layout_ids: list[int] = []
    eval_tasks_by_id: dict[int, list] = {}

    if multitask:
        layout_ids = load_split_task_ids(args.task_split_csv, args.task_split)
        tasks_by_id = {tid: build_task(tid) for tid in layout_ids}
        if args.piles is not None:
            tasks_by_id = {tid: set_station_piles(t, args.piles) for tid, t in tasks_by_id.items()}
        layout_label = f"mt{len(layout_ids)}"
        if args.piles is not None:
            layout_label = f"{layout_label}_piles{args.piles}"

        if args.eval_task_ids is not None:
            eval_layout_ids = parse_task_ids(args.eval_task_ids)
        else:
            eval_layout_ids = sample_eval_layout_ids(
                args.task_split_csv, layout_ids, args.eval_k, args.seed
            )
        overlap = sorted(set(eval_layout_ids) & set(layout_ids))
        if overlap:
            raise ValueError(
                f"评估布局与训练布局重叠 {overlap[:10]}："
                f"请换 --eval-task-ids 或换 --task-split"
            )
        eval_tasks_by_id = {tid: build_task(tid) for tid in eval_layout_ids}
        if args.piles is not None:
            eval_tasks_by_id = {
                tid: set_station_piles(t, args.piles) for tid, t in eval_tasks_by_id.items()
            }
        task = tasks_by_id[layout_ids[0]]
        task_id = None
    elif args.layout_json is not None:
        task = load_layout_task(args.layout_json)
        task_id = None
        layout_label = Path(args.layout_json).stem
        if args.piles is not None:
            task = set_station_piles(task, args.piles)
            layout_label = f"{layout_label}_piles{args.piles}"
    elif args.stations is not None:
        station_ids = parse_station_indices(args.stations)
        pile_n = 50 if args.piles is None else args.piles
        task = build_task_from_stations(station_ids, pile_n)
        task_id = None
        layout_label = "stations_" + "_".join(str(i) for i in sorted(station_ids))
        if args.piles is not None:
            layout_label = f"{layout_label}_piles{args.piles}"
    else:
        task_id = args.task_id
        task = build_task(task_id)
        layout_label = f"task{task_id}"
        if args.piles is not None:
            task = set_station_piles(task, args.piles)
            layout_label = f"{layout_label}_piles{args.piles}"
    if args.orders_scenario != "Medium":
        layout_label = f"{layout_label}_orders{args.orders_scenario}"
    if args.cars_scenario != "Medium":
        args.cars_csv = str(cars_csv_for(args.cars_scenario))
        layout_label = f"{layout_label}_cars{args.cars_scenario}"
    orders_dir = orders_dir_for(args.orders_scenario)
    if not orders_dir.is_dir():
        raise FileNotFoundError(f"订单目录不存在 {orders_dir}")
    if not Path(args.cars_csv).is_file():
        raise FileNotFoundError(f"车辆文件不存在 {args.cars_csv}")
    stations = station_area_ids(task)
    log_stations = station_area_ids(next(iter(eval_tasks_by_id.values()))) if multitask else stations
    device = resolve_device(args.device, args.gpu_headroom_mb)

    obs_w = get_observation(task, [], [], par_cd.Periods[0], 0, neutral_central_action()).shape[-1]
    obs_dim_c = get_global_observation([], [], par_cd.Periods[0], task).shape[0]
    policy_hidden = obs_w * N_AREAS

    if args.area_policy_lr is not None:
        override_hyper("policy_lr", args.area_policy_lr)
    if args.area_qf_lr is not None:
        override_hyper("qf_lr", args.area_qf_lr)
    if args.alpha_min is not None:
        override_hyper("alpha_min", args.alpha_min)
        override_hyper("log_alpha_min", float(np.log(args.alpha_min)))
    if args.alpha_init is not None:
        if args.alpha_init < par_pearl.alpha_min:
            raise ValueError(
                f"--alpha-init {args.alpha_init} 低于 alpha_min={par_pearl.alpha_min}，"
                f"会被 log_alpha 的下界夹掉；请同时给 --alpha-min"
            )
        override_hyper("alpha_init", args.alpha_init)
    if args.alpha_lr is not None:
        override_hyper("alpha_lr", args.alpha_lr)
    if args.target_entropy_scale is not None:
        override_hyper("target_entropy_scale", args.target_entropy_scale)

    reward_ratio = float(par_pearl.reward_norm_ratio)
    central_ratio = reward_ratio
    area_ratio = reward_ratio if args.no_area_reward_rescale else reward_ratio / N_AREAS
    area_ratio = area_ratio / args.area_reward_scale

    eval_orders_file_id = (
        int(par_pearl.eval_orders_file_id)
        if args.eval_orders_file_id is None
        else args.eval_orders_file_id
    )

    save_file = args.save_file or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    task_root = result_dir_for(
        args.exp_name, os.path.join(layout_label, f"seed{args.seed}", save_file)
    )
    model_dir = os.path.join(task_root, "model_params")
    save_weights = not args.no_save_weights
    os.makedirs(task_root, exist_ok=True)
    if save_weights:
        os.makedirs(model_dir, exist_ok=True)

    last_ckpt = os.path.join(model_dir, "area_0", f"checkpoint_{args.epochs}.pt")
    if save_weights and args.skip_existing and os.path.isfile(last_ckpt):
        print(f"[hsac] skip {layout_label}: {last_ckpt} 已存在")
        return

    set_global_seed(args.seed)

    agents = [
        SAC(
            observ_dim=obs_w,
            action_dim=ACTION_DIM,
            latent_dim=0,
            hidden_dim=policy_hidden,
            device=device,
        )
        for _ in range(N_AREAS)
    ]
    for agent in agents:
        if agent.encoder is not None:
            raise RuntimeError("Area agent 不应构造 context encoder")

    central_kwargs = {}
    if args.central_pi_lr is not None:
        central_kwargs["pi_lr"] = args.central_pi_lr
    if args.central_qf_lr is not None:
        central_kwargs["qf_lr"] = args.central_qf_lr
    central_agent = CentralAgent(
        num_areas=N_AREAS,
        obs_dim=obs_dim_c,
        travel_time_matrix=np.array(par_cd.TravelTimeMat),
        device=device,
        **central_kwargs,
    )
    if args.central_alpha_init is not None or args.central_alpha_lr is not None:
        central_alpha_init = (
            args.central_alpha_init if args.central_alpha_init is not None else float(central_agent.alpha.item())
        )
        central_alpha_lr = (
            args.central_alpha_lr if args.central_alpha_lr is not None else central_agent.alpha_optim.param_groups[0]["lr"]
        )
        with torch.no_grad():
            central_agent.log_alpha.fill_(np.log(central_alpha_init))
            central_agent.alpha = central_agent.log_alpha.exp()
        central_agent.alpha_optim = torch.optim.Adam(
            [central_agent.log_alpha], lr=central_alpha_lr
        )

    if args.init_from is not None:
        init_agents_from_ckpt(
            agents, central_agent, resolve_model_dir(args.init_from), args.init_tag
        )

    area_buffer = SharedGraphReplayBuffer(
        n_areas=N_AREAS,
        obs_h=N_AREAS,
        obs_w=obs_w,
        action_dim=ACTION_DIM,
        max_size=args.buffer_max_size,
        initial_capacity=par_pearl.buffer_initial_capacity,
    )
    central_buffer = SimpleReplayBuffer(
        obs_h=1,
        obs_w=obs_dim_c,
        action_dim=3 * N_AREAS,
        max_size=args.buffer_max_size,
        initial_capacity=par_pearl.buffer_initial_capacity,
    )

    files = init_csv_logs(task_root, log_stations, multitask=multitask)
    env_config = {
        "framework": "hierarchical_sac",
        "from_scratch": True,
        "has_encoder": False,
        "has_gat": True,
        "multitask": multitask,
        "task_split": args.task_split,
        "task_split_csv": args.task_split_csv if multitask else None,
        "train_layout_ids": layout_ids if multitask else None,
        "eval_layout_ids": eval_layout_ids if multitask else None,
        "layout_order": args.layout_order if multitask else None,
        "eval_k": args.eval_k if multitask else None,
        "task_id": task_id,
        "layout_json": args.layout_json,
        "stations": args.stations,
        "piles": args.piles,
        "task": None if multitask else task,
        "station_indices": None if multitask else [i for i, cell in enumerate(task) if cell[0] > 0],
        "station_area_ids": None if multitask else stations,
        "num_areas": N_AREAS,
        "obs_dim_per_area": obs_w,
        "action_dim_per_area": ACTION_DIM,
        "policy_hidden": policy_hidden,
        "central_obs_dim": obs_dim_c,
        "central_action_dim": 3 * N_AREAS,
        "simulator": "PeriodSimulation_Heuristic",
        "cars_csv": args.cars_csv,
        "cars_scenario": args.cars_scenario,
        "orders_scenario": args.orders_scenario,
        "orders_dir": str(orders_dir),
        "eval_orders_file_id": eval_orders_file_id,
        "num_periods": par_cd.num_periods,
        "period_length": par_cd.period_length,
        "epochs": args.epochs,
        "seed": args.seed,
        "device": str(device),
        "rollouts_per_epoch": args.rollouts_per_epoch,
        "eval_every": args.eval_every,
        "eval_runs": args.eval_runs,
        "save_every": args.save_every,
        "train_orders_file_id": args.train_orders_file_id,
        "train_orders_file_mod": int(par_pearl.train_orders_file_mod),
        "area_updates": args.area_updates,
        "area_batch_size": args.area_batch_size,
        "central_updates": args.central_updates,
        "central_batch_size": args.central_batch_size,
        "buffer_max_size": args.buffer_max_size,
        "reward_norm_ratio": reward_ratio,
        "central_ratio": central_ratio,
        "area_ratio": area_ratio,
        "area_reward_rescale": not args.no_area_reward_rescale,
        "area_reward_scale": args.area_reward_scale,
        "lambda_penalty": float(par_pearl.lambda_penalty),
        "area_policy_lr": float(par_pearl.policy_lr),
        "area_qf_lr": float(par_pearl.qf_lr),
        "area_alpha_init": float(np.exp(agents[0].log_alpha.item())),
        "area_alpha_lr": float(agents[0].alpha_optimizer.param_groups[0]["lr"]),
        "area_target_entropy": float(agents[0].target_entropy),
        "central_alpha_init": float(central_agent.alpha.item()),
        "central_alpha_lr": float(central_agent.alpha_optim.param_groups[0]["lr"]),
        "central_target_entropy": float(central_agent.target_entropy),
        "gamma": float(par_pearl.gamma),
        "area_log_sig_min": float(par_pearl.area_log_sig_min),
        "area_log_sig_max": float(par_pearl.area_log_sig_max),
        "policy_qf_clip_norm": float(par_pearl.policy_qf_clip_norm),
        "area_tau": _area_soft_update_tau(),
        "central_tau": float(central_agent.tau),
        "argv": sys.argv,
    }
    with open(files["env_config"], "w") as f:
        json.dump(env_config, f, ensure_ascii=False, indent=2)

    print(f"[hsac] save {task_root}")
    if multitask:
        print(
            f"[hsac] {layout_label} task_split={args.task_split} "
            f"train_layouts={len(layout_ids)} eval_layouts={eval_layout_ids} "
            f"layout_order={args.layout_order} piles={args.piles} "
            f"orders_scenario={args.orders_scenario} "
            f"cars_scenario={args.cars_scenario} cars_csv={args.cars_csv} "
            f"epochs={args.epochs} seed={args.seed} "
            f"obs={obs_w}/area policy_hidden={policy_hidden} action={ACTION_DIM}/area "
            f"area_ratio={area_ratio:g} central_ratio={central_ratio:g} "
            f"buffer={args.buffer_max_size} device={device}"
        )
        one_pass = len(layout_ids) * par_cd.num_periods * args.rollouts_per_epoch
        if args.buffer_max_size < one_pass:
            print(
                f"[warn] --buffer-max-size={args.buffer_max_size} < 一轮布局的 transition 数 "
                f"{one_pass}：早先布局的经验会被 FIFO 覆盖。建议设为 {2 * one_pass} 左右"
            )
    else:
        print(
            f"[hsac] {layout_label} task_id={task_id} piles={args.piles} "
            f"orders_scenario={args.orders_scenario} "
            f"cars_scenario={args.cars_scenario} cars_csv={args.cars_csv} "
            f"station_indices={[i for i, cell in enumerate(task) if cell[0] > 0]} "
            f"stations={stations} "
            f"epochs={args.epochs} seed={args.seed} "
            f"obs={obs_w}/area policy_hidden={policy_hidden} action={ACTION_DIM}/area "
            f"area_ratio={area_ratio:g} central_ratio={central_ratio:g} device={device}"
        )

    writer = None
    if not args.no_tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=os.path.join(task_root, "tensorboard"))

    steps_per_epoch = args.rollouts_per_epoch * par_cd.num_periods
    if steps_per_epoch < args.area_batch_size:
        raise ValueError(
            f"每 epoch 只收集 {steps_per_epoch} 条 area 经验，小于 area-batch-size="
            f"{args.area_batch_size}；请调大 --rollouts-per-epoch 或调小 batch"
        )
    if steps_per_epoch < args.central_batch_size:
        raise ValueError(
            f"每 epoch 只收集 {steps_per_epoch} 条 central 经验，小于 central-batch-size="
            f"{args.central_batch_size}；请调大 --rollouts-per-epoch 或调小 batch"
        )

    best_eval_return = None
    best_epoch = None
    last_stats = None

    layout_sequence = None
    if multitask:
        n_passes = (args.epochs + len(layout_ids) - 1) // len(layout_ids)
        if args.layout_order == "cycle":
            layout_sequence = np.tile(np.arange(len(layout_ids)), n_passes)
        else:
            rng = np.random.default_rng(args.seed)
            layout_sequence = np.concatenate(
                [rng.permutation(len(layout_ids)) for _ in range(n_passes)]
            )
        print(
            f"[hsac] {len(layout_ids)} 个布局 × {n_passes} pass（{args.layout_order}），"
            f"每个布局平均 {args.epochs / len(layout_ids):.2f} 次 rollout"
        )

    for epoch in tqdm(range(args.epochs), desc=layout_label):
        if multitask:
            layout_pass = epoch // len(layout_ids)
            epoch_task_id = layout_ids[int(layout_sequence[epoch])]
            task = tasks_by_id[epoch_task_id]
            stations = station_area_ids(task)
            csv_append(files["train_layouts"], [epoch, epoch_task_id, layout_pass])
        train_orders_file_id = (
            int(epoch) % par_pearl.train_orders_file_mod
            if args.train_orders_file_id is None
            else args.train_orders_file_id
        )

        epoch_R = {"order": 0.0, "relocation": 0.0, "charge": 0.0, "wait": 0.0, "abandon": 0.0}
        epoch_R_global = 0.0
        epoch_penalty = 0.0
        epoch_served = 0
        epoch_abandoned = 0
        epoch_n_orders = 0
        for rollout_i in range(args.rollouts_per_epoch):
            out = run_episode(
                task=task,
                agents=agents,
                central_agent=central_agent,
                orders_file_id=train_orders_file_id,
                orders_dir=orders_dir,
                cars_csv=args.cars_csv,
                deterministic=False,
                seed=episode_seed(args.seed, epoch, rollout_i),
                epoch=epoch,
                central_ratio=central_ratio,
                area_ratio=area_ratio,
                area_buffer=area_buffer,
                central_buffer=central_buffer,
            )
            for key, value in out["R_components"].items():
                epoch_R[key] += value
            epoch_R_global += out["R_global"]
            epoch_penalty += out["penalty"]
            epoch_served += out["served"]
            epoch_abandoned += out["abandoned"]
            epoch_n_orders += out["n_orders"]

        area_stats = []
        for _ in range(args.area_updates):
            for area_index, agent in enumerate(agents):
                area_stats.append(
                    agent.standard_train_step_hsac(
                        transition_batch=area_transition(
                            area_buffer, area_index, args.area_batch_size, device
                        ),
                        meta_batch_size=1,
                        batch_size=args.area_batch_size,
                    )
                )

        central_stats = [
            central_agent.update_parameters(central_buffer.sample(args.central_batch_size))
            for _ in range(args.central_updates)
        ]

        last_stats = {
            "area_policy_loss": float(np.mean([s["policy_loss"] for s in area_stats])),
            "area_qf_loss": float(np.mean([s["qf1_loss"] + s["qf2_loss"] for s in area_stats])),
            "area_alpha_loss": float(np.mean([s["alpha_loss"] for s in area_stats])),
            "area_alpha": float(np.mean([s["alpha"] for s in area_stats])),
            "area_policy_entropy": float(np.mean([s["policy_entropy"] for s in area_stats])),
            "area_q_term": float(np.mean([s["q_term"] for s in area_stats])),
            "central_pi_loss": float(np.mean([s["pi_loss"] for s in central_stats])),
            "central_q_loss": float(np.mean([s["q_loss"] for s in central_stats])),
            "central_alpha": float(np.mean([s["alpha"] for s in central_stats])),
        }
        last_stats["area_entropy_bonus"] = float(
            np.mean([s["alpha"] * s["policy_entropy"] for s in area_stats])
        )
        csv_append(files["train_stats"], [
            epoch,
            last_stats["area_policy_loss"], last_stats["area_qf_loss"],
            last_stats["area_alpha_loss"], last_stats["area_alpha"],
            last_stats["area_policy_entropy"], last_stats["area_entropy_bonus"],
            last_stats["area_q_term"],
            last_stats["central_pi_loss"], last_stats["central_q_loss"],
            last_stats["central_alpha"],
            len(area_buffer), len(central_buffer),
        ])

        total = episode_return(epoch_R)
        fulfillment = epoch_served / epoch_n_orders
        csv_append(files["reward_components"], [
            epoch,
            epoch_R["order"], epoch_R["relocation"], epoch_R["charge"],
            epoch_R["wait"], epoch_R["abandon"], total,
            epoch_R_global, epoch_penalty,
            par_pearl.lambda_penalty * epoch_penalty,
            epoch_R_global - total, fulfillment,
            epoch_served, epoch_abandoned, epoch_n_orders,
        ])
        if writer is not None:
            writer.add_scalar("train/area_policy_loss", last_stats["area_policy_loss"], epoch)
            writer.add_scalar("train/area_qf_loss", last_stats["area_qf_loss"], epoch)
            writer.add_scalar("train/area_alpha", last_stats["area_alpha"], epoch)
            writer.add_scalar("train/area_policy_entropy", last_stats["area_policy_entropy"], epoch)
            writer.add_scalar("train/area_entropy_bonus", last_stats["area_entropy_bonus"], epoch)
            writer.add_scalar("train/area_q_term", last_stats["area_q_term"], epoch)
            writer.add_scalar("train/central_pi_loss", last_stats["central_pi_loss"], epoch)
            writer.add_scalar("train/central_q_loss", last_stats["central_q_loss"], epoch)
            writer.add_scalar("train/central_alpha", last_stats["central_alpha"], epoch)
            writer.add_scalar("train/reward_total", total, epoch)
            writer.add_scalar("train/fulfillment_rate", fulfillment, epoch)
            writer.add_scalar("train/penalty", epoch_penalty, epoch)
            writer.add_scalar(
                "train/penalty_cost", par_pearl.lambda_penalty * epoch_penalty, epoch
            )
            for key in ("order", "relocation", "charge", "wait", "abandon"):
                writer.add_scalar(f"reward_component/{key}", epoch_R[key], epoch)

        is_last = epoch + 1 == args.epochs
        if epoch % args.eval_every == 0 or is_last:
            if multitask:
                eval_out = evaluate_multitask(
                    tasks=eval_tasks_by_id,
                    agents=agents,
                    central_agent=central_agent,
                    eval_orders_file_id=eval_orders_file_id,
                    orders_dir=orders_dir,
                    cars_csv=args.cars_csv,
                    seed=args.seed * 1_000_003 + 7_919,
                    runs=args.eval_runs,
                    epoch=epoch,
                    central_ratio=central_ratio,
                    area_ratio=area_ratio,
                )
            else:
                eval_out = evaluate(
                    task=task,
                    agents=agents,
                    central_agent=central_agent,
                    eval_orders_file_id=eval_orders_file_id,
                    orders_dir=orders_dir,
                    cars_csv=args.cars_csv,
                    seed=args.seed * 1_000_003 + 7_919,
                    runs=args.eval_runs,
                    epoch=epoch,
                    central_ratio=central_ratio,
                    area_ratio=area_ratio,
                )
            write_period_stats(files["period_stats"], eval_out["period_metrics"], log_stations)
            per_layout = eval_out.get("per_layout") or {task_id: eval_out}
            for layout_id, out in per_layout.items():
                stats = out["action_stats"]
                csv_append(files["eval_by_layout"], [
                    epoch, "custom" if layout_id is None else layout_id,
                    f"{out['return']:.6f}", f"{out['fulfillment_rate']:.6f}",
                    f"{out['served_orders']:.1f}", f"{out['abandoned_orders']:.1f}",
                    f"{out['total_orders']:.1f}",
                    f"{stats['action_abs_mean']:.4f}",
                    f"{stats['action_sat_frac']:.4f}",
                    f"{stats['score_match']:.2f}",
                    f"{stats['score_reloc']:.2f}",
                    f"{stats['score_charge']:.2f}",
                ])
            action_stats = eval_out["action_stats"]
            csv_append(files["eval"], [
                epoch, f"{eval_out['return']:.6f}", f"{eval_out['fulfillment_rate']:.6f}",
                f"{eval_out['served_orders']:.1f}", f"{eval_out['abandoned_orders']:.1f}",
                f"{eval_out['total_orders']:.1f}",
                f"{action_stats['action_abs_mean']:.4f}",
                f"{action_stats['action_sat_frac']:.4f}",
                f"{action_stats['score_match']:.2f}",
                f"{action_stats['score_reloc']:.2f}",
                f"{action_stats['score_charge']:.2f}",
            ])
            if writer is not None:
                writer.add_scalar("eval/return", eval_out["return"], epoch)
                writer.add_scalar("eval/fulfillment_rate", eval_out["fulfillment_rate"], epoch)
                writer.add_scalar("eval/action_sat_frac", action_stats["action_sat_frac"], epoch)
                writer.add_scalar("eval/score_charge", action_stats["score_charge"], epoch)
            print(
                f"[eval] {layout_label} epoch {epoch} return={eval_out['return']:.2f} "
                f"fulfillment={eval_out['fulfillment_rate']:.4f} "
                f"served={eval_out['served_orders']:.0f}/{eval_out['total_orders']:.0f} "
                f"|a|={action_stats['action_abs_mean']:.2f} "
                f"sat={action_stats['action_sat_frac']:.2f} "
                f"score(m/r/c)={action_stats['score_match']:.1f}/"
                f"{action_stats['score_reloc']:.1f}/{action_stats['score_charge']:.1f}"
            )
            if best_eval_return is None or eval_out["return"] > best_eval_return:
                best_eval_return = eval_out["return"]
                best_epoch = epoch
                if save_weights:
                    save_checkpoint(agents, central_agent, model_dir, "best", include_optimizers=False)
                with open(files["best_eval"], "w") as f:
                    json.dump(
                        {
                            "best_epoch": int(epoch),
                            "best_return": float(eval_out["return"]),
                            "best_fulfillment_rate": float(eval_out["fulfillment_rate"]),
                        },
                        f,
                        indent=2,
                    )
                print(f"[{'save' if save_weights else 'best'}] {layout_label} "
                      f"best={best_eval_return:.2f} @ epoch {epoch}")

        if save_weights and (is_last or (epoch + 1) % args.save_every == 0):
            save_checkpoint(
                agents, central_agent, model_dir, epoch + 1, include_optimizers=True
            )

    if writer is not None:
        writer.close()

    manifest = {
        "phase": "hsac_train",
        "framework": "hierarchical_sac",
        "has_encoder": False,
        "has_gat": True,
        "multitask": multitask,
        "task_split": args.task_split,
        "task_split_csv": args.task_split_csv if multitask else None,
        "train_layout_ids": layout_ids if multitask else None,
        "eval_layout_ids": eval_layout_ids if multitask else None,
        "layout_order": args.layout_order if multitask else None,
        "eval_k": args.eval_k if multitask else None,
        "task_id": task_id,
        "layout_json": args.layout_json,
        "stations": args.stations,
        "piles": args.piles,
        "station_indices": None if multitask else [i for i, cell in enumerate(task) if cell[0] > 0],
        "station_area_ids": None if multitask else stations,
        "orders_scenario": args.orders_scenario,
        "orders_dir": str(orders_dir),
        "cars_scenario": args.cars_scenario,
        "cars_csv": args.cars_csv,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_eval_return": best_eval_return,
        "last_stats": last_stats,
        "device": str(device),
        "models_dir": model_dir if save_weights else None,
        "save_weights": save_weights,
        "save_file": save_file,
        "exp_name": args.exp_name,
        "argv": sys.argv,
    }
    with open(files["manifest"], "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[hsac] done. results in {task_root}")


if __name__ == "__main__":
    main()

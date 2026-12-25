"""Centralized SAC：去掉分层，**一个** agent 一次输出所有区域的动作（11×66 = 726 维）。

产物目录（与 train_hierarchical_sac.py 同一套约定，便于跨 task、跨 seed 汇总）：
  reruns/<exp-name>/<task标签>/seed<N>/<save-file>/
  <task标签>   = task<id>（--task-id）或 layout JSON 的文件名主干（--layout-json）
  <save-file>  = --save-file，缺省为 %Y%m%d_%H%M%S 时间戳
  例：reruns/csac/task389/seed0/20261130_201234/{model_params,tensorboard,*.csv,*.json}

布局来源（--task-id 与 --layout-json 二选一）：
  --task-id       par_cd.tasks[task_id]（默认 389）
  --layout-json   {"task": [[station_flag, piles, occupied_piles], ...]}，长度 = num_areas。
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
import torch
from tqdm import tqdm

from Class.Set import Operation_Action
from Loaddata import DataPaths, LoadData
from Parameters import Parameters_CD, Parameters_PEARL
from pearl.algorithm.buffers import GATReplayBuffer
from pearl.algorithm.meta_learner import result_dir_for
from pearl.algorithm.sac import SAC
from pearl.algorithm.sac import par_pearl as sac_par_pearl
from seed_utils import set_global_seed
from Simulator import (
    PeriodSimulation_Heuristic,
    get_adj,
    get_observation,
)
from utils import nearest_charging_from_task

par_cd = Parameters_CD()
par_pearl = Parameters_PEARL()

_TRAVEL = LoadData().build_travel_matrices(area_order=par_cd.Areas)
par_cd.TravelDisMat, par_cd.TravelSocCostMat, par_cd.TravelTimeMat, par_cd.TravelFareMat, par_cd.TravelCostMat = _TRAVEL

N_AREAS = par_cd.num_areas
ACTION_DIM_PER_AREA = 6 * N_AREAS
JOINT_ACTION_DIM = N_AREAS * ACTION_DIM_PER_AREA
ORDERS_DIR = (
    Path(os.environ["ORDERS_DIR"])
    if "ORDERS_DIR" in os.environ
    else Path("Chengdu_data/Orders_Medium")
)

OBS_SCALE = 50.0


def override_hyper(name: str, value) -> None:
    setattr(sac_par_pearl, name, value)
    setattr(par_pearl, name, value)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Centralized SAC from-scratch",
    )
    p.add_argument("--exp-name", type=str, default="csac", help="结果根目录名")
    p.add_argument("--save-file", type=str, default=None, help="产物目录名")
    layout = p.add_mutually_exclusive_group()
    layout.add_argument("--task-id", type=int, default=389, help="训练布局 id，与 --layout-json 二选一")
    layout.add_argument("--layout-json", type=str, default=None, help="自定义布局 JSON")
    p.add_argument("--epochs", type=int, default=2000, help="训练轮数")
    p.add_argument("--seed", type=int, default=0, help="随机种子")
    p.add_argument("--rollouts-per-epoch", type=int, default=1, help="每个 epoch 收集的轨迹条数")
    p.add_argument("--updates-per-epoch", type=int, default=5, help="每个 epoch 的更新次数")
    p.add_argument("--batch-size", type=int, default=32, help="更新的 batch 大小")
    p.add_argument("--buffer-max-size", type=int, default=4096, help="RL buffer 上限")
    p.add_argument("--eval-every", type=int, default=10, help="每隔多少 epoch 评估一次")
    p.add_argument("--eval-runs", type=int, default=1, help="每次评估跑几条轨迹")
    p.add_argument("--save-every", type=int, default=200, help="每隔多少 epoch 保存一次")
    p.add_argument("--train-orders-file-id", type=int, default=None, help="固定训练需求场景；不传则按 epoch 轮换")
    p.add_argument("--eval-orders-file-id", type=int, default=None, help="评估需求场景")
    p.add_argument("--cars-csv", type=str, default=os.environ["CARS_CSV"], help="车辆 CSV")
    p.add_argument("--device", type=str, default="auto", help="计算设备")
    p.add_argument("--gpu-headroom-mb", type=int, default=6000, help="auto 选卡时的显存预留")
    p.add_argument("--policy-lr", type=float, default=None, help="actor 学习率")
    p.add_argument("--qf-lr", type=float, default=None, help="critic 学习率")
    p.add_argument("--alpha-init", type=float, default=3e-3, help="熵温度初值")
    p.add_argument("--alpha-lr", type=float, default=3e-3, help="熵温度学习率")
    p.add_argument("--alpha-min", type=float, default=1e-4, help="熵温度下界")
    p.add_argument("--target-entropy-scale", type=float, default=None, help="目标熵缩放系数")
    p.add_argument("--reward-scale", type=float, default=30.0, help="奖励缩放倍数")
    p.add_argument("--no-tensorboard", action="store_true", help="不写 TensorBoard")
    p.add_argument("--skip-existing", action="store_true", help="最后一个 epoch 的 ckpt 已存在则跳过")
    p.add_argument("--no-save-weights", action="store_true", help="不保存权重")
    return p


def resolve_device(name: str, headroom_mb: int) -> torch.device:
    if name == "auto":
        from gpu_picker import pick_gpu

        return pick_gpu(headroom_mb=headroom_mb, max_wait_seconds=300)
    return torch.device(name)


def build_task(task_id: int):
    if not 0 <= task_id < len(par_cd.tasks):
        raise IndexError(f"--task-id {task_id} 超出布局范围 [0, {len(par_cd.tasks)})")
    return copy.deepcopy(par_cd.tasks[task_id])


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


def load_scenario(orders_file_id: int, cars_csv: str):
    paths = DataPaths(
        cars=Path(cars_csv),
        orders=ORDERS_DIR / f"task_{int(orders_file_id):03d}_orders.csv",
    )
    loader = LoadData(paths)
    return loader.to_order_objects(), loader.to_car_objects()


def neutral_central_action() -> dict:
    return dict(
        delta=np.zeros(N_AREAS),
        q=np.ones(N_AREAS),
        p=np.zeros(N_AREAS),
    )


def build_operation_action_list(joint_action: np.ndarray) -> list:
    if joint_action.shape[-1] != JOINT_ACTION_DIM:
        raise ValueError(
            f"joint action dim={joint_action.shape[-1]}，期望 {JOINT_ACTION_DIM}"
        )
    out = []
    for area_index in range(N_AREAS):
        start = area_index * ACTION_DIM_PER_AREA
        new_action = (joint_action[start:start + ACTION_DIM_PER_AREA] + 1) * par_pearl.max_action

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
        out.append(oa)
    return out


def advance_idle_cars(Cars, period) -> None:
    for car in Cars:
        if car.state == 0 and period[0] <= car.timeline < period[1]:
            car.timeline = period[1]


def episode_seed(base_seed: int, epoch: int, rollout_i: int) -> int:
    return int(base_seed) * 1_000_003 + int(epoch) * 97 + int(rollout_i)


def _soft_update_tau() -> float:
    return float(inspect.signature(SAC.soft_target_update).parameters["tau"].default)


def run_episode(
    *,
    task,
    agent,
    orders_file_id: int,
    cars_csv: str,
    deterministic: bool,
    seed: int,
    epoch: int,
    reward_ratio: float,
    buffer: GATReplayBuffer | None,
) -> dict:
    task = copy.deepcopy(task)
    set_global_seed(seed)
    Orders, Cars = load_scenario(orders_file_id, cars_csv)
    stations, nearest_soc, nearest_pos = nearest_charging_from_task(task)

    agent.policy.is_deterministic = deterministic
    agent.train(not deterministic)

    central_action = neutral_central_action()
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

    cached_obs = None
    cached_adj = None

    for period_index, period in enumerate(par_cd.Periods):
        is_last_period = period_index == len(par_cd.Periods) - 1

        if cached_obs is None:
            obs = get_observation(task, Orders, Cars, period, period_index, central_action) / OBS_SCALE
            adj = get_adj(task)
        else:
            obs, adj = cached_obs, cached_adj

        joint_action = agent.get_action(obs, adj)
        operation_actions = build_operation_action_list(joint_action)

        act_matrix = np.asarray(joint_action, dtype=np.float64).reshape(N_AREAS, ACTION_DIM_PER_AREA)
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
            central_action,
        )

        for key, value in R_components.items():
            R_comp[key] += value
        R_global_sum += R_global
        penalty_sum += penalty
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
                "penalty": penalty,
                "total_orders": len(period_orders),
                "served_orders": sum(1 for o in period_orders if o.pickup_flag),
                "abandoned_orders": sum(1 for o in period_orders if o.abandon_flag),
                "occupancy_by_area": occupancy_by_area,
                "joint_action": np.asarray(joint_action).tolist(),
            }
        )

        advance_idle_cars(Cars, period)
        done = is_last_period

        if done:
            next_obs, next_adj = obs, adj
        else:
            next_period = [period[0] + par_cd.period_length, period[1] + par_cd.period_length]
            next_obs = get_observation(
                task, Orders, Cars, next_period, period_index + 1, central_action
            ) / OBS_SCALE
            next_adj = adj
            cached_obs, cached_adj = next_obs, next_adj

        if buffer is not None:
            buffer.add(
                obs[0],
                joint_action,
                np.array([R_global / reward_ratio], dtype=np.float32),
                next_obs[0],
                np.array([float(done)], dtype=np.float32),
                adj[0],
                next_adj[0],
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
    agent,
    eval_orders_file_id: int,
    cars_csv: str,
    seed: int,
    runs: int,
    epoch: int,
    reward_ratio: float,
) -> dict:
    returns, fulfillments, served, abandoned, totals = [], [], [], [], []
    action_stats = []
    last_metrics = None
    for run in range(runs):
        out = run_episode(
            task=task,
            agent=agent,
            orders_file_id=eval_orders_file_id,
            cars_csv=cars_csv,
            deterministic=True,
            seed=seed + run,
            epoch=epoch,
            reward_ratio=reward_ratio,
            buffer=None,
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


def ckpt_path(model_dir: str, tag) -> str:
    return os.path.join(model_dir, f"checkpoint_{tag}.pt")


def save_checkpoint(agent, model_dir: str, tag, include_optimizers: bool) -> None:
    os.makedirs(model_dir, exist_ok=True)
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
    torch.save(ckpt, ckpt_path(model_dir, tag))


def csv_append(path: str, row) -> None:
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


def init_csv_logs(task_root: str, station_ids) -> dict:
    files = {
        "train_stats": os.path.join(task_root, "train_stats.csv"),
        "reward_components": os.path.join(task_root, "reward_components.csv"),
        "eval": os.path.join(task_root, "eval.csv"),
        "period_stats": os.path.join(task_root, "period_stats.csv"),
        "env_config": os.path.join(task_root, "env_config.json"),
        "best_eval": os.path.join(task_root, "best_eval.json"),
        "manifest": os.path.join(task_root, "manifest.json"),
    }
    with open(files["train_stats"], "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch",
            "policy_loss", "qf1_loss", "qf2_loss", "alpha_loss", "alpha",
            "policy_entropy", "entropy_bonus", "q_term", "buffer_size",
        ])
    with open(files["reward_components"], "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "order", "relocation", "charge", "wait", "abandon", "total",
            "R_global", "reconcile_gap", "penalty", "fulfillment_rate",
            "served_orders", "abandoned_orders", "n_orders",
        ])
    with open(files["eval"], "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "return", "fulfillment_rate",
            "served_orders", "abandoned_orders", "total_orders",
            "action_abs_mean", "action_sat_frac",
            "score_match", "score_reloc", "score_charge",
        ])
    header = [
        "epoch", "period_index",
        "wait_time", "charge_count", "order_count", "order_charge_ratio",
        "R_order", "R_relocation", "R_charge", "R_wait", "R_abandon", "R_global",
        "penalty", "total_orders", "served_orders", "abandoned_orders", "fulfillment_rate",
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
            total = pm["total_orders"]
            row = [
                pm["epoch"], pm["period_index"],
                f"{pm['wait_time']:.2f}", pm["charge_count"], pm["order_count"],
                f"{pm['order_charge_ratio']:.4f}",
                f"{pm['R_order']:.2f}", f"{pm['R_relocation']:.2f}", f"{pm['R_charge']:.2f}",
                f"{pm['R_wait']:.2f}", f"{pm['R_abandon']:.2f}", f"{pm['R_global']:.2f}",
                f"{pm['penalty']:.6f}",
                total, pm["served_orders"], pm["abandoned_orders"],
                pm["served_orders"] / total if total else 0.0,
                float(np.mean([occ[sid] for sid in station_ids])),
            ]
            row.extend(occ[sid] for sid in station_ids)
            writer.writerow(row)


def sample_transition(buffer: GATReplayBuffer, batch_size: int, device):
    batch = buffer.sample(batch_size)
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
    if args.updates_per_epoch < 1:
        raise ValueError(f"--updates-per-epoch 必须 >= 1，收到 {args.updates_per_epoch}")
    if args.epochs < 1:
        raise ValueError(f"--epochs 必须 >= 1，收到 {args.epochs}")

    if args.layout_json is not None:
        task = load_layout_task(args.layout_json)
        task_id = None
        layout_label = Path(args.layout_json).stem
    else:
        task_id = args.task_id
        task = build_task(task_id)
        layout_label = f"task{task_id}"
    stations = station_area_ids(task)
    device = resolve_device(args.device, args.gpu_headroom_mb)

    obs_w = get_observation(task, [], [], par_cd.Periods[0], 0, neutral_central_action()).shape[-1]
    policy_hidden = obs_w * N_AREAS

    if args.policy_lr is not None:
        override_hyper("policy_lr", args.policy_lr)
    if args.qf_lr is not None:
        override_hyper("qf_lr", args.qf_lr)
    if args.alpha_min > par_pearl.alpha_max:
        raise ValueError(
            f"--alpha-min {args.alpha_min} 超过 alpha_max={par_pearl.alpha_max}，"
            f"torch.clamp(min>max) 会静默把温度钉在 max"
        )
    override_hyper("alpha_min", args.alpha_min)
    override_hyper("log_alpha_min", float(np.log(args.alpha_min)))
    if args.alpha_init < par_pearl.alpha_min:
        raise ValueError(
            f"--alpha-init {args.alpha_init} 低于 alpha_min={par_pearl.alpha_min}，"
            f"会被 log_alpha 的下界夹掉"
        )
    override_hyper("alpha_init", args.alpha_init)
    override_hyper("alpha_lr", args.alpha_lr)
    if args.target_entropy_scale is not None:
        override_hyper("target_entropy_scale", args.target_entropy_scale)

    reward_ratio = float(par_pearl.reward_norm_ratio) / args.reward_scale

    eval_orders_file_id = (
        int(par_pearl.eval_orders_file_id)
        if args.eval_orders_file_id is None
        else args.eval_orders_file_id
    )

    if args.train_orders_file_id is not None:
        probe = ORDERS_DIR / f"task_{int(args.train_orders_file_id):03d}_orders.csv"
        if not probe.is_file():
            raise FileNotFoundError(f"--train-orders-file-id 指向的订单文件不存在：{probe}")

    save_file = args.save_file or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    task_root = result_dir_for(
        args.exp_name, os.path.join(layout_label, f"seed{args.seed}", save_file)
    )
    model_dir = os.path.join(task_root, "model_params")
    save_weights = not args.no_save_weights
    os.makedirs(task_root, exist_ok=True)
    if save_weights:
        os.makedirs(model_dir, exist_ok=True)

    last_ckpt = ckpt_path(model_dir, args.epochs)
    if save_weights and args.skip_existing and os.path.isfile(last_ckpt):
        print(f"[csac] skip {layout_label}: {last_ckpt} 已存在")
        return

    set_global_seed(args.seed)

    agent = SAC(
        observ_dim=obs_w,
        action_dim=JOINT_ACTION_DIM,
        latent_dim=0,
        hidden_dim=policy_hidden,
        device=device,
    )
    if agent.encoder is not None:
        raise RuntimeError("Centralized SAC 不应构造 context encoder")

    buffer = GATReplayBuffer(
        obs_h=N_AREAS,
        obs_w=obs_w,
        action_dim=JOINT_ACTION_DIM,
        max_size=args.buffer_max_size,
        initial_capacity=par_pearl.buffer_initial_capacity,
    )

    files = init_csv_logs(task_root, stations)
    env_config = {
        "framework": "centralized_sac",
        "from_scratch": True,
        "hierarchical": False,
        "has_central_agent": False,
        "has_encoder": False,
        "has_gat": True,
        "task_id": task_id,
        "layout_json": args.layout_json,
        "station_area_ids": stations,
        "num_areas": N_AREAS,
        "obs_dim_per_area": obs_w,
        "action_dim_per_area": ACTION_DIM_PER_AREA,
        "joint_action_dim": JOINT_ACTION_DIM,
        "policy_hidden": policy_hidden,
        "q_in_dim": policy_hidden + JOINT_ACTION_DIM,
        "neutral_central_action": {
            "delta": [0.0] * N_AREAS,
            "q": [1.0] * N_AREAS,
            "p": [0.0] * N_AREAS,
        },
        "simulator": "PeriodSimulation_Heuristic",
        "cars_csv": args.cars_csv,
        "eval_orders_file_id": eval_orders_file_id,
        "num_periods": par_cd.num_periods,
        "period_length": par_cd.period_length,
        "epochs": args.epochs,
        "seed": args.seed,
        "device": str(device),
        "rollouts_per_epoch": args.rollouts_per_epoch,
        "updates_per_epoch": args.updates_per_epoch,
        "batch_size": args.batch_size,
        "buffer_max_size": args.buffer_max_size,
        "eval_every": args.eval_every,
        "eval_runs": args.eval_runs,
        "save_every": args.save_every,
        "train_orders_file_id": args.train_orders_file_id,
        "train_orders_file_mod": int(par_pearl.train_orders_file_mod),
        "reward_norm_ratio": float(par_pearl.reward_norm_ratio),
        "reward_scale": args.reward_scale,
        "reward_ratio": reward_ratio,
        "policy_lr": float(par_pearl.policy_lr),
        "qf_lr": float(par_pearl.qf_lr),
        "alpha_init": float(np.exp(agent.log_alpha.item())),
        "alpha_lr": float(agent.alpha_optimizer.param_groups[0]["lr"]),
        "alpha_min": float(par_pearl.alpha_min),
        "target_entropy": float(agent.target_entropy),
        "gamma": float(par_pearl.gamma),
        "area_log_sig_min": float(par_pearl.area_log_sig_min),
        "area_log_sig_max": float(par_pearl.area_log_sig_max),
        "policy_qf_clip_norm": float(par_pearl.policy_qf_clip_norm),
        "tau": _soft_update_tau(),
        "argv": sys.argv,
    }
    with open(files["env_config"], "w") as f:
        json.dump(env_config, f, ensure_ascii=False, indent=2)

    print(f"[csac] save {task_root}")
    print(
        f"[csac] {layout_label} task_id={task_id} stations={stations} epochs={args.epochs} "
        f"seed={args.seed} obs={obs_w}/area policy_hidden={policy_hidden} "
        f"joint_action={JOINT_ACTION_DIM} (per_area={ACTION_DIM_PER_AREA}) "
        f"reward_ratio={reward_ratio:g} alpha={float(np.exp(agent.log_alpha.item())):g} "
        f"device={device}"
    )

    writer = None
    if not args.no_tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=os.path.join(task_root, "tensorboard"))

    steps_per_epoch = args.rollouts_per_epoch * par_cd.num_periods
    if steps_per_epoch < args.batch_size:
        raise ValueError(
            f"每 epoch 只收集 {steps_per_epoch} 条经验，小于 batch-size={args.batch_size}；"
            f"请调大 --rollouts-per-epoch 或调小 batch"
        )

    best_eval_return = None
    best_epoch = None
    last_stats = None

    for epoch in tqdm(range(args.epochs), desc=layout_label):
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
                agent=agent,
                orders_file_id=train_orders_file_id,
                cars_csv=args.cars_csv,
                deterministic=False,
                seed=episode_seed(args.seed, epoch, rollout_i),
                epoch=epoch,
                reward_ratio=reward_ratio,
                buffer=buffer,
            )
            for key, value in out["R_components"].items():
                epoch_R[key] += value
            epoch_R_global += out["R_global"]
            epoch_penalty += out["penalty"]
            epoch_served += out["served"]
            epoch_abandoned += out["abandoned"]
            epoch_n_orders += out["n_orders"]

        for _ in range(args.updates_per_epoch):
            last_stats = agent.standard_train_step_hsac(
                transition_batch=sample_transition(buffer, args.batch_size, device),
                meta_batch_size=1,
                batch_size=args.batch_size,
            )

        last_stats["entropy_bonus"] = last_stats["alpha"] * last_stats["policy_entropy"]
        csv_append(files["train_stats"], [
            epoch,
            last_stats["policy_loss"], last_stats["qf1_loss"], last_stats["qf2_loss"],
            last_stats["alpha_loss"], last_stats["alpha"],
            last_stats["policy_entropy"], last_stats["entropy_bonus"],
            last_stats["q_term"], len(buffer),
        ])

        total = episode_return(epoch_R)
        fulfillment = epoch_served / epoch_n_orders
        csv_append(files["reward_components"], [
            epoch,
            epoch_R["order"], epoch_R["relocation"], epoch_R["charge"],
            epoch_R["wait"], epoch_R["abandon"], total,
            epoch_R_global, epoch_R_global - total, epoch_penalty, fulfillment,
            epoch_served, epoch_abandoned, epoch_n_orders,
        ])
        if writer is not None:
            writer.add_scalar("train/policy_loss", last_stats["policy_loss"], epoch)
            writer.add_scalar("train/qf1_loss", last_stats["qf1_loss"], epoch)
            writer.add_scalar("train/qf2_loss", last_stats["qf2_loss"], epoch)
            writer.add_scalar("train/alpha", last_stats["alpha"], epoch)
            writer.add_scalar("train/policy_entropy", last_stats["policy_entropy"], epoch)
            writer.add_scalar("train/entropy_bonus", last_stats["entropy_bonus"], epoch)
            writer.add_scalar("train/q_term", last_stats["q_term"], epoch)
            writer.add_scalar("train/reward_total", total, epoch)
            writer.add_scalar("train/fulfillment_rate", fulfillment, epoch)
            for key in ("order", "relocation", "charge", "wait", "abandon"):
                writer.add_scalar(f"reward_component/{key}", epoch_R[key], epoch)

        is_last = epoch + 1 == args.epochs
        if epoch % args.eval_every == 0 or is_last:
            eval_out = evaluate(
                task=task,
                agent=agent,
                eval_orders_file_id=eval_orders_file_id,
                cars_csv=args.cars_csv,
                seed=args.seed * 1_000_003 + 7_919,
                runs=args.eval_runs,
                epoch=epoch,
                reward_ratio=reward_ratio,
            )
            write_period_stats(files["period_stats"], eval_out["period_metrics"], stations)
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
                    save_checkpoint(agent, model_dir, "best", include_optimizers=False)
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
            save_checkpoint(agent, model_dir, epoch + 1, include_optimizers=True)

    if writer is not None:
        writer.close()

    manifest = {
        "phase": "csac_train",
        "framework": "centralized_sac",
        "has_encoder": False,
        "has_gat": True,
        "task_id": task_id,
        "layout_json": args.layout_json,
        "station_area_ids": stations,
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
    print(f"[csac] done. results in {task_root}")


if __name__ == "__main__":
    main()

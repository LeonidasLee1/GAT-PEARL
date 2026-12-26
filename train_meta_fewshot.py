"""在单个 test task 上微调已训好的 meta ckpt。

落盘（与 HSAC 对齐，旧 period csv / tensorboard 仍保留）：
  detailed_period_metrics_task_<id>.csv       每个训练 ep 的 period 明细
  detailed_period_metrics_eval_task_<id>.csv  评估 period 明细
  train_stats.csv / reward_components.csv     每个训练 ep
  eval.csv / period_stats.csv                 评估（履约、动作饱和、占用率等）
  best_eval.json / manifest.json / train_config.json
"""
import argparse
import csv
import datetime
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import train_meta as meta
from pearl.algorithm.buffers import (
    MultiTaskReplayBuffer,
    MultiTaskSharedGraphReplayBuffer,
    SharedGraphEncoderStore,
)
from pearl.algorithm.central_agent import CentralAgent, central_ckpt_path
from pearl.algorithm.meta_learner import (
    MetaLearner,
    ckpt_path_for,
    decide_ckpt_writes,
    result_dir_for,
    update_best_eval_score,
)
from pearl.algorithm.sac import SAC
from seed_utils import set_global_seed


def build_parser():
    p = argparse.ArgumentParser(
        description="加载 meta ckpt，在单个 test task 上 few-shot 微调（encoder 冻结）"
    )
    p.add_argument("--init-from", default="reruns/meta/seed0", help="meta run 目录（含 model_params/）")
    p.add_argument("--init-tag", default="best", help="要加载的 ckpt 标签")
    p.add_argument("--task-id", type=int, default=None, help="微调任务 id，与 --layout-json 二选一")
    p.add_argument("--layout-json", type=str, default=None, help="自定义布局 JSON，与 --task-id 二选一")
    p.add_argument("--epochs", type=int, default=None, help="微调轮数")
    p.add_argument("--seed", type=int, default=None, help="随机种子")
    p.add_argument("--save-file", type=str, default=None, help="产物目录名")
    p.add_argument("--exp-name", type=str, default=None, help="实验名")
    p.add_argument("--area-updates", type=int, default=None, help="每个 ep 每个 Area 的更新次数")
    p.add_argument("--central-every", type=int, default=10, help="Central 每隔多少 ep 更新一次")
    p.add_argument("--central-updates", type=int, default=None, help="轮到 Central 时的更新次数")
    p.add_argument("--train-orders-file-id", type=int, default=None, help="训练用订单 realization id")
    p.add_argument("--rl-buffer-size", type=int, default=None, help="Area/Central RL buffer 上限")
    p.add_argument("--encoder-buffer-size", type=int, default=None, help="encoder context buffer 上限")
    p.add_argument("--freeze-alpha", action="store_true", help="冻住 meta 的熵温度")
    p.add_argument("--critic-warmup", type=int, default=0, help="前若干 ep 只更新 critic，不更新 actor/GAT")
    p.add_argument("--update-every", type=int, default=1, help="每隔多少个 collect ep 做一次 Area 梯度更新")
    p.add_argument("--area-lr", type=float, default=None, help="Area actor 学习率")
    p.add_argument("--qf-lr", type=float, default=None, help="Area critic 学习率")
    p.add_argument("--alpha-lr", type=float, default=None, help="Area 熵温度学习率")
    p.add_argument("--central-pi-lr", type=float, default=None, help="Central actor 学习率")
    p.add_argument("--central-qf-lr", type=float, default=None, help="Central critic 学习率")
    p.add_argument("--fix-z-after", type=int, default=0, help="从该 ep 起把 z 钉死为当时的后验均值")
    p.add_argument("--eval-every", type=int, default=5, help="每隔多少 ep 评估一次")
    p.add_argument("--save-every", type=int, default=200, help="每隔多少 ep 保存一次")
    p.add_argument("--no-save-weights", action="store_true", help="不保存权重")
    return p


def resolve_meta_run_dir(path: str) -> str:
    p = os.path.abspath(path)
    if os.path.isdir(os.path.join(p, "model_params")):
        return p
    if os.path.isdir(os.path.join(p, "area_0")):
        return os.path.dirname(p)
    raise FileNotFoundError(f"--init-from {path} 下既没有 model_params/ 也没有 area_0/")


def split_results_path(run_dir: str):
    rel = os.path.relpath(run_dir, "reruns")
    parts = Path(rel).parts
    if parts[0] == ".." or len(parts) < 2:
        raise ValueError(f"--init-from 必须落在 reruns/<exp>/<file> 下，当前 {run_dir}")
    load_file_name = parts[-1]
    load_exp_name = str(Path(*parts[:-1]))
    return load_exp_name, load_file_name


def require_meta_ckpts(run_dir: str, tag, n_areas: int) -> None:
    for i in range(n_areas):
        path = ckpt_path_for(run_dir, i, tag)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Area {i} ckpt 不存在: {path}")
    central_path = central_ckpt_path(os.path.join(run_dir, "model_params"), tag)
    if not os.path.isfile(central_path):
        raise FileNotFoundError(f"Central ckpt 不存在: {central_path}")


def infer_acting_z(meta_learner_list, task_id: int) -> None:
    enc_buf = meta_learner_list[0].encoder_replay_buffer
    has_context = enc_buf.task_buffers[task_id]._size > 0
    for learner in meta_learner_list:
        if has_context:
            context = learner.sample_context(np.array([task_id]))
            with torch.no_grad():
                learner.agent.encoder.infer_posterior(context, sample=False)
        else:
            learner.agent.encoder.clear_z(sample=False)


def load_layout_task(path: str):
    n_areas = meta.par_cd.num_areas
    cells = json.loads(Path(path).read_text(encoding="utf-8"))["task"]
    if len(cells) != n_areas:
        raise ValueError(f"layout {path} 有 {len(cells)} 个区域，与 num_areas={n_areas} 不一致")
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


def resolve_finetune_task(args) -> tuple[int, str]:
    if (args.task_id is None) == (args.layout_json is None):
        raise ValueError("--task-id 与 --layout-json 必须且只能给一个")
    if args.layout_json is not None:
        layout = load_layout_task(args.layout_json)
        task_id = meta.install_test_layouts([layout], [{"layout_json": args.layout_json}])[0]
        return int(task_id), Path(args.layout_json).stem
    task_id = int(args.task_id)
    if task_id < 0 or task_id >= len(meta.par_cd.tasks):
        raise IndexError(f"--task-id {task_id} 超出 par_cd.tasks 范围 [0, {len(meta.par_cd.tasks)})")
    return task_id, f"task{task_id}"


def station_ids_of(task) -> list:
    return [int(meta.par_cd.Areas[i]) for i, cell in enumerate(task) if cell[0] > 0]


def csv_append(path: str, row) -> None:
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


def episode_return_yuan(pms) -> float:
    return float(
        sum(pm["R_order"] for pm in pms)
        - sum(pm["R_charge"] for pm in pms)
        - sum(pm["R_relocation"] for pm in pms)
        - sum(pm["R_wait"] for pm in pms)
        - sum(pm["R_abandon"] for pm in pms)
    )


def action_stats_from_periods(pms) -> dict:
    n_areas = meta.par_cd.num_areas
    act_abs_sum = 0.0
    act_sat_sum = 0.0
    score_by_cat_sum = np.zeros(6, dtype=np.float64)
    for pm in pms:
        act_matrix = np.asarray(pm["area_actions"], dtype=np.float64)
        act_abs_sum += float(np.abs(act_matrix).mean())
        act_sat_sum += float((np.abs(act_matrix) > 0.95).mean())
        scores = (act_matrix + 1) * meta.par_pearl.max_action
        score_by_cat_sum += scores.reshape(n_areas, 6, n_areas).mean(axis=(0, 2))
    steps = len(pms)
    return {
        "action_abs_mean": act_abs_sum / steps,
        "action_sat_frac": act_sat_sum / steps,
        "score_match": (score_by_cat_sum[0] + score_by_cat_sum[3]) / 2 / steps,
        "score_reloc": (score_by_cat_sum[1] + score_by_cat_sum[4]) / 2 / steps,
        "score_charge": (score_by_cat_sum[2] + score_by_cat_sum[5]) / 2 / steps,
    }


def init_hsac_logs(result_path: str, station_ids) -> dict:
    files = {
        "train_stats": os.path.join(result_path, "train_stats.csv"),
        "reward_components": os.path.join(result_path, "reward_components.csv"),
        "eval": os.path.join(result_path, "eval.csv"),
        "period_stats": os.path.join(result_path, "period_stats.csv"),
        "best_eval": os.path.join(result_path, "best_eval.json"),
        "manifest": os.path.join(result_path, "manifest.json"),
    }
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


def write_train_reward_components(path: str, epoch: int, pms) -> dict:
    order = float(sum(pm["R_order"] for pm in pms))
    relocation = float(sum(pm["R_relocation"] for pm in pms))
    charge = float(sum(pm["R_charge"] for pm in pms))
    wait = float(sum(pm["R_wait"] for pm in pms))
    abandon = float(sum(pm["R_abandon"] for pm in pms))
    total = episode_return_yuan(pms)
    r_global = float(sum(pm["R_global"] for pm in pms))
    penalty = float(sum(pm["penalty"] for pm in pms))
    penalty_cost = float(meta.par_pearl.lambda_penalty) * penalty
    served = int(sum(pm["order_count"] for pm in pms))
    abandoned = int(sum(pm["abandon_count"] for pm in pms))
    n_orders = int(pms[0]["n_orders"])
    fulfillment = served / n_orders
    csv_append(path, [
        epoch, order, relocation, charge, wait, abandon, total,
        r_global, penalty, penalty_cost, r_global - total, fulfillment,
        served, abandoned, n_orders,
    ])
    return {
        "total": total,
        "fulfillment_rate": fulfillment,
        "served_orders": served,
        "n_orders": n_orders,
    }


def write_eval_row(path: str, epoch: int, pms) -> dict:
    ret = episode_return_yuan(pms)
    served = float(sum(pm["order_count"] for pm in pms))
    abandoned = float(sum(pm["abandon_count"] for pm in pms))
    total_orders = float(pms[0]["n_orders"])
    fulfillment = served / total_orders
    stats = action_stats_from_periods(pms)
    csv_append(path, [
        epoch, f"{ret:.6f}", f"{fulfillment:.6f}",
        f"{served:.1f}", f"{abandoned:.1f}", f"{total_orders:.1f}",
        f"{stats['action_abs_mean']:.4f}", f"{stats['action_sat_frac']:.4f}",
        f"{stats['score_match']:.2f}", f"{stats['score_reloc']:.2f}",
        f"{stats['score_charge']:.2f}",
    ])
    return {
        "return": ret,
        "fulfillment_rate": fulfillment,
        "served_orders": served,
        "abandoned_orders": abandoned,
        "total_orders": total_orders,
        **stats,
    }


def write_period_stats(path: str, pms, station_ids) -> None:
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        for pm in pms:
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


def mean_area_log(averaged_logs_list, key: str) -> float:
    return float(np.mean([logs[key] for logs in averaged_logs_list]))


def main() -> None:
    run(build_parser().parse_args())


def run(args) -> None:
    task_id, layout_label = resolve_finetune_task(args)

    epochs = int(args.epochs if args.epochs is not None else meta.par_pearl.num_iterations)
    seed = int(args.seed if args.seed is not None else meta.par_pearl.seed)
    area_updates = int(args.area_updates if args.area_updates is not None else meta.par_pearl.num_meta_grads)
    central_updates = int(
        args.central_updates if args.central_updates is not None else meta.par_pearl.num_meta_grads
    )
    central_every = int(args.central_every)
    critic_warmup = int(args.critic_warmup)
    update_every = int(args.update_every)
    fix_z_after = int(args.fix_z_after)
    if epochs <= 0 or area_updates <= 0 or central_updates <= 0 or central_every <= 0:
        raise ValueError("epochs / area-updates / central-updates / central-every 必须 > 0")
    if update_every <= 0:
        raise ValueError("--update-every 必须 > 0")
    if fix_z_after < 0:
        raise ValueError("--fix-z-after 必须 >= 0")
    if critic_warmup < 0:
        raise ValueError("--critic-warmup 必须 >= 0")
    rl_buffer_size = int(
        args.rl_buffer_size if args.rl_buffer_size is not None else meta.par_pearl.max_buffer_size
    )
    encoder_buffer_size = int(
        args.encoder_buffer_size
        if args.encoder_buffer_size is not None
        else meta.par_pearl.encoder_buffer_max_size
    )
    if rl_buffer_size <= 0 or encoder_buffer_size <= 0:
        raise ValueError("rl-buffer-size / encoder-buffer-size 必须 > 0")
    if rl_buffer_size < meta.par_pearl.buffer_initial_capacity:
        raise ValueError(
            f"--rl-buffer-size {rl_buffer_size} < buffer_initial_capacity "
            f"{meta.par_pearl.buffer_initial_capacity}"
        )

    run_dir = resolve_meta_run_dir(args.init_from)
    load_exp_name, load_file_name = split_results_path(run_dir)
    load_tag = args.init_tag
    require_meta_ckpts(run_dir, load_tag, meta.par_cd.num_areas)

    save_exp_name = args.exp_name if args.exp_name is not None else f"fewshot/meta/{layout_label}"
    save_file_name = (
        args.save_file
        if args.save_file is not None
        else (meta.par_pearl.save_file_name or datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
    )
    no_save_weights = bool(args.no_save_weights) or meta.NO_SAVE_WEIGHTS

    if args.area_lr is not None:
        meta.par_pearl.ft_area_policy_lr = float(args.area_lr)
        meta.sac_par_pearl.ft_area_policy_lr = float(args.area_lr)
    if args.qf_lr is not None:
        meta.par_pearl.ft_area_qf_lr = float(args.qf_lr)
        meta.sac_par_pearl.ft_area_qf_lr = float(args.qf_lr)
    if args.alpha_lr is not None:
        meta.AREA_ALPHA_LR = float(args.alpha_lr)

    meta.par_pearl.seed = seed
    meta.par_pearl.num_iterations = epochs
    meta.par_pearl.save_exp_name = save_exp_name
    meta.par_pearl.save_file_name = save_file_name
    meta.par_pearl.load_exp_name = load_exp_name
    meta.par_pearl.load_file_name = load_file_name
    meta.par_pearl.load_ckpt_num = load_tag

    set_global_seed(seed)
    for _pp in (meta.par_pearl, meta.sac_par_pearl):
        _pp.alpha_init = meta.AREA_ALPHA_INIT
        _pp.alpha_lr = meta.AREA_ALPHA_LR

    agent_list = [
        SAC(
            observ_dim=meta.par_pearl.observ_dim_multiagent,
            action_dim=6 * meta.par_cd.num_areas,
            latent_dim=meta.par_pearl.latent_dim,
            hidden_dim=582,
            encoder_input_dim=meta.par_pearl.encoder_input_dim,
            encoder_output_dim=meta.par_pearl.encoder_output_dim,
            device=meta.device,
        )
        for _ in range(meta.par_cd.num_areas)
    ]

    ft_tasks = [task_id]
    action_dim_area = 6 * meta.par_cd.num_areas
    shared_rl_buffer = MultiTaskSharedGraphReplayBuffer(
        n_areas=meta.par_cd.num_areas,
        obs_h=meta.par_cd.num_areas,
        obs_w=meta.par_pearl.observ_dim_multiagent,
        action_dim=action_dim_area,
        tasks=ft_tasks,
        max_size=rl_buffer_size,
        initial_capacity=meta.par_pearl.buffer_initial_capacity,
    )
    shared_encoder_store = SharedGraphEncoderStore(
        n_areas=meta.par_cd.num_areas,
        obs_h=meta.par_cd.num_areas,
        obs_w=meta.par_pearl.observ_dim_multiagent,
        action_dim=action_dim_area,
        max_size=encoder_buffer_size,
        initial_capacity=meta.par_pearl.buffer_initial_capacity,
    )

    meta_learner_list = [
        MetaLearner(
            agent=agent_list[i],
            observ_dim=meta.par_pearl.observ_dim_multiagent,
            obs_h=meta.par_cd.num_areas,
            obs_w=meta.par_pearl.observ_dim_multiagent,
            action_dim=action_dim_area,
            train_tasks=ft_tasks,
            test_tasks=ft_tasks,
            save_exp_name=save_exp_name,
            save_file_name=save_file_name,
            load_exp_name=load_exp_name,
            load_file_name=load_file_name,
            load_ckpt_num=load_tag,
            device=meta.device,
            area_index=i,
            shared_rl_buffer=shared_rl_buffer,
            shared_encoder_store=shared_encoder_store,
        )
        for i in range(meta.par_cd.num_areas)
    ]

    dummy_task = meta.par_cd.tasks[task_id]
    obs_dim_c = meta.get_global_observation([], [], [0, 15], dummy_task).shape[0]
    action_dim_c = 3 * meta.par_cd.num_areas
    central_agent = CentralAgent(
        num_areas=meta.par_cd.num_areas,
        obs_dim=obs_dim_c,
        device=meta.device,
        travel_time_matrix=np.array(meta.par_cd.TravelTimeMat),
        alpha_init=meta.CENTRAL_ALPHA_INIT,
        alpha_lr=meta.CENTRAL_ALPHA_LR,
        pi_lr=1e-5 if args.central_pi_lr is None else float(args.central_pi_lr),
        qf_lr=1e-4 if args.central_qf_lr is None else float(args.central_qf_lr),
    )
    central_path = central_ckpt_path(os.path.join(run_dir, "model_params"), load_tag)
    if not central_agent.load_model(central_path):
        raise FileNotFoundError(f"Central Agent ckpt 加载失败: {central_path}")
    central_buffer = MultiTaskReplayBuffer(
        obs_h=1,
        obs_w=obs_dim_c,
        action_dim=action_dim_c,
        tasks=[-1],
        max_size=rl_buffer_size,
        buffer_use_gat=False,
        initial_capacity=meta.par_pearl.buffer_initial_capacity,
    )

    for learner in meta_learner_list:
        agent = learner.agent
        agent.freeze_encoder()
        if any(p.requires_grad for p in agent.encoder.parameters()):
            raise RuntimeError("encoder 冻结失败")
        if not any(p.requires_grad for p in agent.policy.gat_model.parameters()):
            raise RuntimeError("GAT 应保持可训练")
        if args.freeze_alpha:
            # 只冻熵温度，不动 encoder/GAT。
            agent.log_alpha.requires_grad = False
        agent.rebuild_finetune_optimizers()

    set_global_seed(seed)

    EVAL_EVERY = int(args.eval_every)
    SAVE_EVERY = int(args.save_every)
    batch_size_c = 32
    best_eval_score = float("-inf")

    result_path = meta_learner_list[0].result_path
    station_ids = station_ids_of(dummy_task)
    detailed_csv_path_task_list = meta._init_period_metrics_csv(result_path, ft_tasks)
    eval_detailed_csv_path_task_list = meta._init_period_metrics_csv(
        result_path, ft_tasks, prefix="eval_"
    )
    hsac_files = init_hsac_logs(result_path, station_ids)
    train_config = {
        "mode": "fewshot",
        "init_from": run_dir,
        "init_tag": str(load_tag),
        "task_id": task_id,
        "layout_json": args.layout_json,
        "encoder_frozen": True,
        "gat_trainable": True,
        "alpha_frozen": bool(args.freeze_alpha),
        "critic_warmup": int(critic_warmup),
        "update_every": int(update_every),
        "z_sample": False,
        "fix_z_after": int(fix_z_after),
        "central_pi_lr": float(central_agent.pi_lr),
        "central_qf_lr": float(central_agent.qf_lr),
        "alpha_lr": float(meta.AREA_ALPHA_LR),
        "train_orders_file_id": args.train_orders_file_id,
        "eval_orders_file_id": int(meta.par_pearl.eval_orders_file_id),
        "rl_buffer_size": int(rl_buffer_size),
        "encoder_buffer_size": int(encoder_buffer_size),
        "central_every": central_every,
        "area_updates": area_updates,
        "central_updates": central_updates,
        "area_reward_rescale": bool(meta.par_pearl.area_reward_rescale),
        "area_reward_scale": float(meta.area_reward_scale),
        "area_ratio": float(meta.area_ratio),
        "reward_norm_ratio": float(meta.par_pearl.reward_norm_ratio),
        "num_areas": int(meta.par_cd.num_areas),
        "gamma": float(meta.par_pearl.gamma),
        "ft_area_policy_lr": float(meta.sac_par_pearl.ft_area_policy_lr),
        "ft_area_qf_lr": float(meta.sac_par_pearl.ft_area_qf_lr),
        "num_iterations": int(epochs),
        "eval_every": int(EVAL_EVERY),
        "save_every": int(SAVE_EVERY),
        "orders_scenario": meta.ORDERS_SCENARIO,
        "cars_csv": meta.CARS_CSV,
        "no_save_weights": bool(no_save_weights),
        "seed": int(seed),
    }
    train_config_path = os.path.join(result_path, "train_config.json")
    with open(train_config_path, "w") as f:
        json.dump(train_config, f, indent=2)
    print(f"[fewshot] 加载 {run_dir} tag={load_tag}")
    print(
        f"[fewshot] 微调 {layout_label} (task={task_id})  epochs={epochs}  area_updates={area_updates}  "
        f"update_every={update_every}  central_every={central_every}  "
        f"freeze_alpha={bool(args.freeze_alpha)}  critic_warmup={critic_warmup}  "
        f"z_sample=False  train_orders={args.train_orders_file_id}  rl_buf={rl_buffer_size}"
    )
    print(f"[fewshot] 产物 {result_path}")

    frozen_z = None
    best_eval_return = None
    best_eval_fulfillment = None
    best_epoch = None
    last_stats = None

    for iteration in range(epochs):
        print(f"\n--- Few-shot Iteration {iteration}: task {task_id} ---")
        if fix_z_after > 0 and iteration >= fix_z_after:
            if frozen_z is None:
                infer_acting_z(meta_learner_list, task_id)
                frozen_z = [l.agent.encoder.task_z.detach().clone() for l in meta_learner_list]
                print(f"[fewshot] 钉住 z 于 iteration {iteration}")
            for learner, z in zip(meta_learner_list, frozen_z):
                learner.agent.encoder.task_z = z
        else:
            infer_acting_z(meta_learner_list, task_id)
        train_period_metrics = meta.collect_and_store_data(
            iteration=iteration,
            task_index=task_id,
            max_iters=meta.par_pearl.num_sample_tasks,
            meta_learner_list=meta_learner_list,
            central_agent=central_agent,
            central_buffer=central_buffer,
            orders_file_id=args.train_orders_file_id,
            resample_z=False,
        )
        meta._append_period_metrics_csv(
            detailed_csv_path_task_list, [train_period_metrics], 1
        )
        write_train_reward_components(
            hsac_files["reward_components"], iteration, train_period_metrics
        )

        rl_size = len(shared_rl_buffer.task_buffers[task_id])
        enc_size = shared_encoder_store.size(task_id)
        iteration_logs = [{} for _ in range(meta.par_cd.num_areas)]
        do_area_update = ((iteration + 1) % update_every == 0) and rl_size > 0 and enc_size > 0
        if do_area_update:
            indices = np.array([task_id])
            for _ in range(area_updates):
                for area_index, learner in enumerate(meta_learner_list):
                    context = learner.sample_context(indices)
                    transitions = learner.sample_transition(indices)
                    log_values = learner.agent.finetune_train_step(
                        context_batch=context,
                        transition_batch=transitions,
                        meta_batch_size=1,
                        batch_size=learner.batch_size,
                        update_actor=iteration >= critic_warmup,
                    )
                    if not iteration_logs[area_index]:
                        for key in log_values:
                            iteration_logs[area_index][key] = []
                    for key, value in log_values.items():
                        iteration_logs[area_index][key].append(value)

        central_agent_logs = {}
        if (iteration + 1) % central_every == 0 and len(central_buffer.task_buffers[-1]) > batch_size_c:
            print(f"Start Central Agent updates at iteration {iteration}...")
            for _ in range(central_updates):
                batch = central_buffer.sample_batch(task=-1, batch_size=batch_size_c)
                log_values_c = central_agent.update_parameters(batch)
                if not central_agent_logs:
                    for key in log_values_c:
                        central_agent_logs[key] = []
                for key, value in log_values_c.items():
                    central_agent_logs[key].append(value)
            writer_c = meta_learner_list[0].writer
            for key, values in central_agent_logs.items():
                writer_c.add_scalar(f"train_central_agent/{key}", np.mean(values), iteration)

        averaged_logs_list = []
        for area_logs in iteration_logs:
            averaged_log_values = {}
            for key, values in area_logs.items():
                averaged_log_values[key] = np.mean(values)
            averaged_logs_list.append(averaged_log_values)

        if averaged_logs_list[0]:
            area_policy_loss = mean_area_log(averaged_logs_list, "policy_loss")
            area_qf_loss = mean_area_log(averaged_logs_list, "qf1_loss") + mean_area_log(
                averaged_logs_list, "qf2_loss"
            )
            area_alpha_loss = mean_area_log(averaged_logs_list, "alpha_loss")
            area_alpha = mean_area_log(averaged_logs_list, "alpha")
            area_policy_entropy = mean_area_log(averaged_logs_list, "policy_entropy")
            area_entropy_bonus = mean_area_log(averaged_logs_list, "entropy_term")
            area_q_term = mean_area_log(averaged_logs_list, "q_term")
        else:
            area_policy_loss = ""
            area_qf_loss = ""
            area_alpha_loss = ""
            area_alpha = ""
            area_policy_entropy = ""
            area_entropy_bonus = ""
            area_q_term = ""
        if central_agent_logs:
            central_pi_loss = float(np.mean(central_agent_logs["pi_loss"]))
            central_q_loss = float(np.mean(central_agent_logs["q_loss"]))
            central_alpha = float(np.mean(central_agent_logs["alpha"]))
        else:
            central_pi_loss = ""
            central_q_loss = ""
            central_alpha = ""
        csv_append(hsac_files["train_stats"], [
            iteration,
            area_policy_loss, area_qf_loss, area_alpha_loss, area_alpha,
            area_policy_entropy, area_entropy_bonus, area_q_term,
            central_pi_loss, central_q_loss, central_alpha,
            rl_size, len(central_buffer.task_buffers[-1]),
        ])
        last_stats = {
            "area_policy_loss": area_policy_loss,
            "area_qf_loss": area_qf_loss,
            "area_alpha_loss": area_alpha_loss,
            "area_alpha": area_alpha,
            "area_policy_entropy": area_policy_entropy,
            "area_entropy_bonus": area_entropy_bonus,
            "area_q_term": area_q_term,
            "central_pi_loss": central_pi_loss,
            "central_q_loss": central_q_loss,
            "central_alpha": central_alpha,
        }

        is_last = iteration == epochs - 1
        is_save_point = ((iteration + 1) % SAVE_EVERY == 0) or is_last
        is_periodic_eval = (iteration % EVAL_EVERY == 0) or is_last
        iter_eval_score = float("-inf")
        if is_periodic_eval:
            eval_period_metrics_list, iter_eval_score = meta.meta_test(
                iteration,
                averaged_logs_list,
                meta_learner_list,
                ft_tasks,
                central_agent,
                n_eval_runs=1,
                tb_prefix="eval",
                z_sample=False,
            )
            meta._append_period_metrics_csv(
                eval_detailed_csv_path_task_list, eval_period_metrics_list, 1
            )
            eval_pms = eval_period_metrics_list[0]
            eval_out = write_eval_row(hsac_files["eval"], iteration, eval_pms)
            write_period_stats(hsac_files["period_stats"], eval_pms, station_ids)
            print(
                f"[eval] {layout_label} epoch {iteration} return={eval_out['return']:.2f} "
                f"fulfillment={eval_out['fulfillment_rate']:.4f} "
                f"served={eval_out['served_orders']:.0f}/{eval_out['total_orders']:.0f} "
                f"|a|={eval_out['action_abs_mean']:.2f} "
                f"sat={eval_out['action_sat_frac']:.2f} "
                f"score(m/r/c)={eval_out['score_match']:.1f}/"
                f"{eval_out['score_reloc']:.1f}/{eval_out['score_charge']:.1f}"
            )
            if best_eval_return is None or eval_out["return"] > best_eval_return:
                best_eval_return = eval_out["return"]
                best_eval_fulfillment = eval_out["fulfillment_rate"]
                best_epoch = iteration
                with open(hsac_files["best_eval"], "w") as f:
                    json.dump(
                        {
                            "best_epoch": int(iteration),
                            "best_return": float(eval_out["return"]),
                            "best_fulfillment_rate": float(eval_out["fulfillment_rate"]),
                        },
                        f,
                        indent=2,
                    )

        best_eval_score, is_best_save = update_best_eval_score(iter_eval_score, best_eval_score)
        if no_save_weights:
            is_save_point = False
            is_best_save = False
        for tag, include_optimizers in decide_ckpt_writes(iteration, is_save_point, is_best_save):
            kind = "full ckpt" if include_optimizers else "best"
            print(
                f"--- Saving models at iteration {iteration} "
                f"(tag={tag}, {kind}, eval_score={iter_eval_score:.4f}, "
                f"best={best_eval_score:.4f}) ---"
            )
            for area_index, learner in enumerate(meta_learner_list):
                learner.save_model(
                    iteration=tag, area_index=area_index, include_optimizers=include_optimizers
                )
            central_agent.save_model(
                iteration=tag,
                save_dir=os.path.join(result_path, "model_params"),
                include_optimizers=include_optimizers,
            )

        torch.cuda.empty_cache()
        gc.collect()

    with open(hsac_files["manifest"], "w", encoding="utf-8") as f:
        json.dump(
            {
                "phase": "fewshot",
                "framework": "meta_fewshot",
                "has_encoder": True,
                "has_gat": True,
                "task_id": task_id,
                "layout_json": args.layout_json,
                "station_area_ids": station_ids,
                "epochs": epochs,
                "best_epoch": best_epoch,
                "best_eval_return": best_eval_return,
                "best_fulfillment_rate": best_eval_fulfillment,
                "last_stats": last_stats,
                "device": str(meta.device),
                "models_dir": None if no_save_weights else os.path.join(result_path, "model_params"),
                "save_weights": (not no_save_weights),
                "save_file": save_file_name,
                "exp_name": save_exp_name,
                "init_from": run_dir,
                "init_tag": str(load_tag),
                "argv": sys.argv,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[fewshot] done. results in {result_path}")


if __name__ == "__main__":
    main()

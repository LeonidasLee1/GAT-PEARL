import contextlib
import datetime
import os
import warnings
from typing import Any, Dict, List, Optional, Union

warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from pearl.algorithm.buffers import (
    MultiTaskReplayBuffer,
    MultiTaskSharedGraphReplayBuffer,
    SharedGraphEncoderStore,
)
from pearl.algorithm.sac import SAC
from Parameters import Parameters_PEARL, Parameters_CD
from pearl.algorithm.central_agent import CentralAgent

par_pearl = Parameters_PEARL()
par_cd = Parameters_CD()


def update_best_eval_score(iter_eval_score, best_eval_score):
    if iter_eval_score > best_eval_score:
        return iter_eval_score, True
    return best_eval_score, False


def decide_ckpt_writes(iteration: int, is_save_point: bool, is_best_save: bool):
    plan = []
    if is_save_point:
        plan.append((str(iteration), True))
    if is_best_save:
        plan.append(("best", False))
    return plan


def ckpt_path_for(result_path: str, area_index: int, ckpt_tag) -> str:
    return os.path.join(
        result_path, "model_params", f"area_{area_index}", f"checkpoint_{ckpt_tag}.pt"
    )


def result_dir_for(exp_name, file_name) -> str:
    return os.path.join("reruns", str(exp_name), str(file_name))


@contextlib.contextmanager
def eval_modules(agents, extra_modules=()):
    modules = [a.policy for a in agents] + [m for m in extra_modules if m is not None]
    flags = [m.training for m in modules]
    for m in modules:
        m.train(False)
    try:
        yield
    finally:
        for m, flag in zip(modules, flags):
            m.train(flag)


class MetaLearner:
    def __init__(
        self,
        agent: SAC,
        observ_dim: int,
        obs_h: int,
        obs_w: int,
        action_dim: int,
        train_tasks: List[int],
        test_tasks: List[int],
        save_exp_name: str,
        save_file_name: str,
        load_exp_name: Optional[str],
        load_file_name: Optional[str],
        load_ckpt_num: Optional[Union[int, str]],
        device: torch.device,
        area_index: int = 0,
        enable_encoder_replay_buffer: bool = True,
        shared_rl_buffer: Optional[MultiTaskSharedGraphReplayBuffer] = None,
        shared_encoder_store: Optional[SharedGraphEncoderStore] = None,
        enable_tensorboard: bool = True,
    ) -> None:
        self.agent = agent
        self.train_tasks = train_tasks
        self.test_tasks = test_tasks
        self.device = device
        self.area_index = area_index
        self.obs_h = obs_h
        self.obs_w = obs_w

        self.num_iterations: int = par_pearl.num_iterations
        self.num_sample_tasks: int = par_pearl.num_sample_tasks

        self.num_meta_grads: int = par_pearl.num_meta_grads
        self.meta_batch_size: int = par_pearl.meta_batch_size
        self.batch_size: int = par_pearl.batch_size

        if shared_rl_buffer is not None:
            self.rl_replay_buffer = shared_rl_buffer
            for t in train_tasks:
                self.rl_replay_buffer.add_task_if_missing(t)
        else:
            self.rl_replay_buffer = MultiTaskReplayBuffer(
                obs_h=obs_h,
                obs_w=obs_w,
                action_dim=action_dim,
                tasks=train_tasks,
                max_size=par_pearl.max_buffer_size,
                buffer_use_gat=True,
                initial_capacity=par_pearl.buffer_initial_capacity,
            )
        if enable_encoder_replay_buffer:
            if shared_encoder_store is not None:
                self.encoder_replay_buffer = shared_encoder_store
                for t in train_tasks:
                    self.encoder_replay_buffer.add_task_if_missing(t)
            else:
                self.encoder_replay_buffer = MultiTaskReplayBuffer(
                    obs_h=obs_h,
                    obs_w=obs_w,
                    action_dim=action_dim,
                    tasks=train_tasks,
                    max_size=par_pearl.max_buffer_size,
                    buffer_use_gat=True,
                    initial_capacity=par_pearl.buffer_initial_capacity,
                )
        else:
            self.encoder_replay_buffer = None

        if not save_file_name:
            save_file_name = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        self.result_path = result_dir_for(save_exp_name, save_file_name)

        if enable_tensorboard:
            self.writer = SummaryWriter(log_dir=self.result_path)
        else:
            self.writer = None

        if load_exp_name and load_file_name:
            if load_ckpt_num is None:
                raise ValueError(
                    "配了 load_exp_name/load_file_name 时必须同时给 load_ckpt_num"
                    "（迭代号或 'best'），否则会静默拼出 checkpoint_None.pt"
                )
            load_path = result_dir_for(load_exp_name, load_file_name)
            self.load_model(load_path, load_ckpt_num, self.area_index)

    def update_tasks(self, train_tasks):
        self.train_tasks = train_tasks
        for task in train_tasks:
            self.encoder_replay_buffer.add_task_if_missing(task)
            self.rl_replay_buffer.add_task_if_missing(task)

    def update_context(self, obs: np.ndarray, action: np.ndarray, reward: np.ndarray) -> None:
        obs = obs.reshape((1, 1, *obs.shape))
        action = action.reshape((1, 1, *action.shape))
        reward = reward.reshape((1, 1, *reward.shape))

        obs = torch.from_numpy(obs).float().to(self.device)
        action = torch.from_numpy(action).float().to(self.device)
        reward = torch.from_numpy(reward).float().to(self.device)
        transition = torch.cat([obs, action, reward], dim=-1).to(self.device)

        if self.agent.encoder.context is None:
            self.agent.encoder.context = transition
        else:
            self.agent.encoder.context = torch.cat([self.agent.encoder.context, transition], dim=1).to(
                self.device,
            )

    def sample_context(self, indices: np.ndarray, batch_size: int = None) -> torch.Tensor:
        bs = self.batch_size if batch_size is None else batch_size
        context_batch = []
        for index in indices:
            if isinstance(self.encoder_replay_buffer, SharedGraphEncoderStore):
                batch = self.encoder_replay_buffer.sample_area(
                    index, self.area_index, bs
                )
            else:
                batch = self.encoder_replay_buffer.sample_batch(task=index, batch_size=bs)
            obs_flat = batch["cur_obs"].reshape(bs, -1)
            context_batch.append(
                np.concatenate(
                    (obs_flat, batch["actions"], batch["rewards"]), axis=-1
                )
            )
        return torch.Tensor(context_batch).to(self.device)

    def sample_transition(self, indices: np.ndarray, batch_size: int = None) -> List[torch.Tensor]:
        bs = self.batch_size if batch_size is None else batch_size
        cur_obs, actions, rewards, next_obs, dones, adj, next_adj = [], [], [], [], [], [], []
        for index in indices:
            if isinstance(self.rl_replay_buffer, MultiTaskSharedGraphReplayBuffer):
                batch = self.rl_replay_buffer.sample_batch(
                    task=index, batch_size=bs, area_index=self.area_index
                )
            else:
                batch = self.rl_replay_buffer.sample_batch(task=index, batch_size=bs)
            cur_obs.append(batch["cur_obs"])
            actions.append(batch["actions"])
            rewards.append(batch["rewards"])
            next_obs.append(batch["next_obs"])
            dones.append(batch["dones"])
            adj.append(batch["adj"])
            next_adj.append(batch["next_adj"])

        cur_obs = torch.Tensor(cur_obs).view(
            len(indices), bs, self.obs_h, self.obs_w).to(self.device)
        actions = torch.Tensor(actions).view(len(indices), bs, -1).to(self.device)
        rewards = torch.Tensor(rewards).view(len(indices), bs, -1).to(self.device)
        next_obs = torch.Tensor(next_obs).view(
            len(indices), bs, self.obs_h, self.obs_w).to(self.device)
        dones = torch.Tensor(dones).view(len(indices), bs, -1).to(self.device)
        adj = torch.Tensor(adj).view(
            len(indices), bs, self.obs_h, self.obs_h).to(self.device)
        next_adj = torch.Tensor(next_adj).view(
            len(indices), bs, self.obs_h, self.obs_h).to(self.device)
        return [cur_obs, actions, rewards, next_obs, dones, adj, next_adj]



    def visualize_within_tensorboard(
        self,
        test_results: Dict[str, Any],
        iteration: int,
        area_index,
        tb_prefix: str = "test",
        eval_tasks=None,
    ) -> None:
        tasks_to_log = self.test_tasks if eval_tasks is None else eval_tasks
        for index in tasks_to_log:
            self.writer.add_scalar(
                f"{tb_prefix}/return_before_infer_task_{index}_area_{area_index}",
                test_results[f"return_before_infer_task_{index}_area_{area_index}"],
                iteration,
            )
            self.writer.add_scalar(
                f"{tb_prefix}/return_after_infer_task_{index}_area_{area_index}",
                test_results[f"return_after_infer_task_{index}_area_{area_index}"],
                iteration
            )
            self.writer.add_scalar(
                f"{tb_prefix}/total_return_before_infer_task_{index}",
                test_results[f"total_return_before_infer_task_{index}"],
                iteration,
            )
            self.writer.add_scalar(
                f"reward_component/total_order_reward_before_infer_task_{index}",
                test_results[f"total_order_reward_before_infer_task_{index}"],
                iteration,
            )
            self.writer.add_scalar(
                f"reward_component/total_relocation_cost_before_infer_task_{index}",
                test_results[f"total_relocation_cost_before_infer_task_{index}"],
                iteration,
            )
            self.writer.add_scalar(
                f"reward_component/total_charge_cost_before_infer_task_{index}",
                test_results[f"total_charge_cost_before_infer_task_{index}"],
                iteration,
            )
            self.writer.add_scalar(
                f"reward_component/total_abandon_cost_before_infer_task_{index}",
                test_results[f"total_abandon_cost_before_infer_task_{index}"],
                iteration,
            )
            self.writer.add_scalar(
                f"reward_component/total_wait_cost_before_infer_task_{index}",
                test_results[f"total_wait_cost_before_infer_task_{index}"],
                iteration,
            )


            self.writer.add_scalar(
                f"{tb_prefix}/total_return_after_infer_task_{index}",
                test_results[f"total_return_after_infer_task_{index}"],
                iteration,
            )
            self.writer.add_scalar(
                f"reward_component/total_order_reward_after_infer_task_{index}",
                test_results[f"total_order_reward_after_infer_task_{index}"],
                iteration,
            )
            self.writer.add_scalar(
                f"reward_component/total_relocation_cost_after_infer_task_{index}",
                test_results[f"total_relocation_cost_after_infer_task_{index}"],
                iteration,
            )
            self.writer.add_scalar(
                f"reward_component/total_charge_cost_after_infer_task_{index}",
                test_results[f"total_charge_cost_after_infer_task_{index}"],
                iteration,
            )
            self.writer.add_scalar(
                f"reward_component/total_abandon_cost_after_infer_task_{index}",
                test_results[f"total_abandon_cost_after_infer_task_{index}"],
                iteration,
            )
            self.writer.add_scalar(
                f"reward_component/total_wait_cost_after_infer_task_{index}",
                test_results[f"total_wait_cost_after_infer_task_{index}"],
                iteration,
            )

        self.writer.add_scalar(f"train/policy_loss_area_{area_index}", test_results[f"policy_loss_area_{area_index}"], iteration)
        self.writer.add_scalar(f"train/qf1_loss_area_{area_index}", test_results[f"qf1_loss_area_{area_index}"], iteration)
        self.writer.add_scalar(f"train/qf2_loss_area_{area_index}", test_results[f"qf2_loss_area_{area_index}"], iteration)
        self.writer.add_scalar(f"train/encoder_loss_area_{area_index}", test_results[f"encoder_loss_area_{area_index}"], iteration)
        self.writer.add_scalar(f"train/alpha_loss_area_{area_index}", test_results[f"alpha_loss_area_{area_index}"], iteration)
        self.writer.add_scalar(f"train/alpha_area_{area_index}", test_results[f"alpha_area_{area_index}"], iteration)
        for key, tag in (
            ("policy_entropy_area_", "train/policy_entropy_area_"),
            ("q_term_area_", "train/q_term_area_"),
            ("entropy_term_area_", "train/entropy_term_area_"),
        ):
            self.writer.add_scalar(
                tag + str(area_index),
                test_results.get(key + str(area_index), float("nan")),
                iteration,
            )
        self.writer.add_scalar(f"train/z_mean_area_{area_index}", test_results[f"z_mean_area_{area_index}"], iteration)
        self.writer.add_scalar(f"train/z_var_area_{area_index}", test_results[f"z_var_area_{area_index}"], iteration)

    def save_model(self, iteration, area_index, include_optimizers: bool = True) -> None:
        area_path = os.path.join(self.result_path, "model_params", f"area_{area_index}")
        if not os.path.exists(area_path):
            os.makedirs(area_path)
        ckpt_path = os.path.join(area_path, "checkpoint_" + str(iteration) + ".pt")
        ckpt: Dict[str, Any] = {
                "policy": self.agent.policy.state_dict(),
                "qf1": self.agent.qf1.state_dict(),
                "qf2": self.agent.qf2.state_dict(),
                "target_qf1": self.agent.target_qf1.state_dict(),
                "target_qf2": self.agent.target_qf2.state_dict(),
                "log_alpha": self.agent.log_alpha.detach().clone(),
                "alpha": self.agent.alpha.detach().clone(),
                "target_entropy": self.agent.target_entropy,
            }
        if self.agent.encoder is not None:
            ckpt["encoder"] = self.agent.encoder.state_dict()
        if include_optimizers:
            ckpt["policy_optimizer"] = self.agent.policy_optimizer.state_dict()
            ckpt["qf_optimizer"] = self.agent.qf_optimizer.state_dict()
            ckpt["alpha_optimizer"] = self.agent.alpha_optimizer.state_dict()
            if self.agent.encoder_optimizer is not None:
                ckpt["encoder_optimizer"] = self.agent.encoder_optimizer.state_dict()
        torch.save(
            ckpt,
            ckpt_path,
        )
        print(f"Model saved to {ckpt_path}")

    def _restore_from_ckpt(self, ckpt: Dict[str, Any]) -> None:
        self.agent.policy.load_state_dict(ckpt["policy"])
        if self.agent.encoder is not None:
            self.agent.encoder.load_state_dict(ckpt["encoder"])
        self.agent.qf1.load_state_dict(ckpt["qf1"])
        self.agent.qf2.load_state_dict(ckpt["qf2"])
        self.agent.target_qf1.load_state_dict(ckpt["target_qf1"])
        self.agent.target_qf2.load_state_dict(ckpt["target_qf2"])
        with torch.no_grad():
            self.agent.log_alpha.copy_(ckpt["log_alpha"].to(self.agent.log_alpha.device))
            self.agent.alpha = self.agent.log_alpha.exp().clamp(
                min=par_pearl.alpha_min, max=par_pearl.alpha_max
            )

    def load_model(self, result_path, ckpt_tag, area_index: Optional[int] = None) -> None:
        idx = self.area_index if area_index is None else area_index
        ckpt_path = ckpt_path_for(result_path, idx, ckpt_tag)
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=self.device)
            self._restore_from_ckpt(ckpt)
            if "policy_optimizer" in ckpt:
                self.agent.policy_optimizer.load_state_dict(ckpt["policy_optimizer"])
                if self.agent.encoder_optimizer is not None:
                    self.agent.encoder_optimizer.load_state_dict(ckpt["encoder_optimizer"])
                self.agent.qf_optimizer.load_state_dict(ckpt["qf_optimizer"])
                if "alpha_optimizer" not in ckpt:
                    raise KeyError(
                        f"{ckpt_path} 含 policy_optimizer 但缺 alpha_optimizer，ckpt 不完整"
                    )
                self.agent.alpha_optimizer.load_state_dict(ckpt["alpha_optimizer"])
            print(f"Model loaded from {ckpt_path}")
        else:
            print(f"No checkpoint found at {ckpt_path}")

from typing import Dict, List
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import higher

from pearl.algorithm.networks import FlattenMLP, MLPEncoder, TanhGaussianPolicy
from GAT_Models import GAT
from Parameters import Parameters_PEARL, Parameters_CD
from Simulator import get_adj

par_pearl = Parameters_PEARL()
par_cd = Parameters_CD()


def _clamp_log_alpha_(log_alpha) -> None:
    if log_alpha is None:
        return
    with torch.no_grad():
        log_alpha.clamp_(min=par_pearl.log_alpha_min, max=par_pearl.log_alpha_max)



class SAC(nn.Module):
    def __init__(
        self,
        observ_dim: int,
        action_dim: int,
        latent_dim: int,
        hidden_dim: int,
        device: torch.device,
        encoder_input_dim: int | None = None,
        encoder_output_dim: int | None = None,
        policy_use_gat: bool = True,
    ) -> None:
        super().__init__()

        self.device = device
        self.latent_dim = latent_dim
        self.observ_dim = observ_dim
        self.gamma: float = par_pearl.gamma
        self.batch_size: int = par_pearl.batch_size

        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.GRU) or isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if "weight" in name:
                        nn.init.xavier_uniform_(param.data, gain=0.5)
                    elif "bias" in name:
                        nn.init.constant_(param.data, 0.0)

        self.policy = TanhGaussianPolicy(
            observ_dim=observ_dim,
            latent_dim=latent_dim,
            output_dim=action_dim,
            feature_dim=observ_dim * par_cd.num_areas + latent_dim,
            is_deterministic=False,
            policy_use_gat=policy_use_gat,
        ).to(device)
        if latent_dim > 0:
            if encoder_input_dim is None or encoder_output_dim is None:
                raise ValueError("latent_dim>0 必须提供 encoder_input_dim / encoder_output_dim")
            self.encoder = MLPEncoder(
                input_dim=encoder_input_dim,
                output_dim=encoder_output_dim,
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                device=device,
            ).to(device)
        else:
            self.encoder = None
        q_in = observ_dim * par_cd.num_areas + action_dim + latent_dim
        self.qf1 = FlattenMLP(
            input_dim=q_in,
            output_dim=1,
            hidden_dim=hidden_dim,
        ).to(device)
        self.qf2 = FlattenMLP(
            input_dim=q_in,
            output_dim=1,
            hidden_dim=hidden_dim,
        ).to(device)
        self.target_qf1 = FlattenMLP(
            input_dim=q_in,
            output_dim=1,
            hidden_dim=hidden_dim,
        ).to(device)
        self.target_qf2 = FlattenMLP(
            input_dim=q_in,
            output_dim=1,
            hidden_dim=hidden_dim,
        ).to(device)

        self.policy.apply(init_weights)
        if self.encoder is not None:
            self.encoder.apply(init_weights)
        self.qf1.apply(init_weights)
        self.qf2.apply(init_weights)
        self.target_qf1.apply(init_weights)
        self.target_qf2.apply(init_weights)

        self.hard_target_update(self.qf1, self.target_qf1)
        self.hard_target_update(self.qf2, self.target_qf2)
        for _p in list(self.target_qf1.parameters()) + list(self.target_qf2.parameters()):
            _p.requires_grad_(False)

        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=par_pearl.policy_lr)
        self.encoder_optimizer = (
            None
            if self.encoder is None
            else optim.Adam(self.encoder.parameters(), lr=par_pearl.encoder_lr)
        )
        self.qf_parameters: List[torch.nn.parameter.Parameter] = list(self.qf1.parameters()) + list(
            self.qf2.parameters(),
        )
        self.qf_optimizer = optim.Adam(self.qf_parameters, lr=par_pearl.qf_lr)

        self.target_entropy: float = (
            -np.prod((action_dim,)).item()
            * par_pearl.target_entropy_rate
            * par_pearl.target_entropy_scale
        )

        self.log_alpha = nn.Parameter(torch.tensor(np.log(par_pearl.alpha_init), device=device))
        _clamp_log_alpha_(self.log_alpha)
        with torch.no_grad():
            self.alpha = self.log_alpha.exp().clamp(
                min=par_pearl.alpha_min, max=par_pearl.alpha_max
            )
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=par_pearl.alpha_lr)
        self._last_diag: dict | None = None

    @classmethod
    def hard_target_update(cls, main: FlattenMLP, target: FlattenMLP) -> None:
        target.load_state_dict(main.state_dict())

    @classmethod
    def soft_target_update(cls, main: FlattenMLP, target: FlattenMLP, tau: float = 0.005):
        for main_param, target_param in zip(main.parameters(), target.parameters()):
            target_param.data.copy_(tau * main_param.data + (1.0 - tau) * target_param.data)

    def freeze_encoder(self) -> None:
        if self.encoder is None:
            raise RuntimeError("freeze_encoder 要求 SAC.encoder 已构造")
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

    def rebuild_finetune_optimizers(self) -> None:
        actor_params = [p for p in self.policy.parameters() if p.requires_grad]
        if not actor_params:
            raise RuntimeError("few-shot actor 没有可训练参数")
        self.policy_optimizer = optim.Adam(actor_params, lr=par_pearl.ft_area_policy_lr)
        self.qf_optimizer = optim.Adam(self.qf_parameters, lr=par_pearl.ft_area_qf_lr)

    def get_action(self, obs: np.ndarray, adj) -> np.ndarray:
        with torch.no_grad():
            obs = torch.Tensor(obs).to(self.device)
            adj = torch.Tensor(adj).to(self.device)
            if self.encoder is None:
                action, _ = self.policy(obs, adj)
            else:
                action, _ = self.policy(obs, adj, self.encoder.task_z)
            return action.view(-1).detach().cpu().numpy()

    def _run_policy(self, obs, adj, task_z):
        if task_z is None:
            return self.policy(obs, adj)
        return self.policy(obs, adj, task_z)

    def _run_q(self, net, obs_flat, action, task_z):
        if task_z is None:
            return net(obs_flat, action)
        return net(obs_flat, action, task_z)

    def bilevel_train_model(
        self,
        iteration: int,
        meta_batch_size: int,
        batch_size: int,
        support_context: torch.Tensor,
        support_transitions: list,
        query_context: torch.Tensor,
        query_transitions: list,
        pearl_loss_weight: float = 0.1,
        inner_loop_steps: int = 5,
    ) -> dict:
        inner_optim = torch.optim.Adam([
            {'params': self.policy.parameters(), 'lr': par_pearl.policy_lr},
            {'params': list(self.qf1.parameters()) + list(self.qf2.parameters()), 'lr': par_pearl.qf_lr}
        ])

        with higher.innerloop_ctx(
            self,
            inner_optim,
            copy_initial_weights=True,
            track_higher_grads=False
        ) as (fast_agent, diff_optim):

            for _ in range(inner_loop_steps):
                _, inner_task_z = fast_agent.calculate_encoder_loss(iteration, support_context)
                p_loss, q_loss, a_loss = fast_agent.calculate_sac_losses(
                    meta_batch_size, batch_size, support_transitions, inner_task_z
                )
                diff_optim.step(p_loss + q_loss + a_loss)

            meta_encoder_loss, meta_task_z = fast_agent.calculate_encoder_loss(iteration, query_context)
            meta_p_loss, meta_q_loss, meta_a_loss = fast_agent.calculate_sac_losses(
                meta_batch_size, batch_size, query_transitions, meta_task_z
            )
            meta_loss = meta_p_loss + meta_q_loss + meta_a_loss + meta_encoder_loss

            pearl_encoder_loss, pearl_task_z = self.calculate_encoder_loss(iteration, query_context)
            _, pearl_q_loss, _ = self.calculate_sac_losses(
                meta_batch_size, batch_size, query_transitions, pearl_task_z
            )
            pearl_total_loss = pearl_encoder_loss + pearl_q_loss

            for p in self.parameters():
                if p.grad is not None:
                    p.grad = None

            fast_policy_params = list(fast_agent.policy.parameters())
            fast_q_params = list(fast_agent.qf1.parameters()) + list(fast_agent.qf2.parameters())
            fast_enc_params = list(fast_agent.encoder.parameters())

            g_policy = torch.autograd.grad(
                meta_loss,
                fast_policy_params,
                retain_graph=True,
                allow_unused=True
            )

            critic_meta_loss = meta_p_loss + meta_q_loss
            g_q = torch.autograd.grad(
                critic_meta_loss,
                fast_q_params,
                retain_graph=True,
                allow_unused=True
            )

            g_enc_meta = torch.autograd.grad(
                meta_loss,
                fast_enc_params,
                retain_graph=True,
                allow_unused=True
            )

            base_enc_params = list(self.encoder.parameters())
            g_enc_pearl = torch.autograd.grad(
                pearl_total_loss * pearl_loss_weight,
                base_enc_params,
                retain_graph=True,
                allow_unused=True,
            )

            fast_named = dict(fast_agent.encoder.named_parameters())
            base_named = dict(self.encoder.named_parameters())

            for idx, (name, base_p) in enumerate(base_named.items()):
                g_meta = None
                if name in fast_named:
                    g_meta = g_enc_meta[list(fast_named.keys()).index(name)]
                g_pearl = g_enc_pearl[idx] if idx < len(g_enc_pearl) else None

                if g_meta is not None and g_pearl is not None:
                    g_total = g_meta + g_pearl
                elif g_meta is not None:
                    g_total = g_meta
                elif g_pearl is not None:
                    g_total = g_pearl
                else:
                    g_total = None

                if g_total is not None:
                    if g_total.shape == base_p.shape:
                        base_p.grad = g_total.clone()
                    else:
                        print(f"[WARN] Encoder shape mismatch on {name}: base={tuple(base_p.shape)}, grad={tuple(g_total.shape)}")

            g_alpha = None
            if hasattr(fast_agent, "log_alpha"):
                (g_alpha,) = torch.autograd.grad(
                    meta_a_loss,
                    [fast_agent.log_alpha],
                    retain_graph=True,
                    allow_unused=True
                )
            elif hasattr(self, "log_alpha"):
                (g_alpha,) = torch.autograd.grad(
                    meta_a_loss,
                    [self.log_alpha],
                    retain_graph=True,
                    allow_unused=True
                )

            def map_grad_by_name(fast_module, base_module, grads_tuple):
                grads = list(grads_tuple)
                fast_named = dict(fast_module.named_parameters())
                base_named = dict(base_module.named_parameters())
                for (name, _), g in zip(fast_named.items(), grads):
                    if g is None:
                        continue
                    if name in base_named:
                        base_param = base_named[name]
                        if base_param.shape == g.shape:
                            base_param.grad = g.clone()
                        else:
                            print(f"[WARN] shape mismatch on {name}: base={tuple(base_param.shape)}, grad={tuple(g.shape)}")
                    else:
                        print(f"[WARN] param {name} not found in base model")

            map_grad_by_name(fast_agent.policy, self.policy, g_policy)
            qf1_len = len(list(fast_agent.qf1.parameters()))
            map_grad_by_name(fast_agent.qf1, self.qf1, g_q[:qf1_len])
            map_grad_by_name(fast_agent.qf2, self.qf2, g_q[qf1_len:])

            if g_alpha is not None and hasattr(self, "log_alpha") and self.log_alpha is not None:
                self.log_alpha.grad = g_alpha.clone()

            torch.nn.utils.clip_grad_norm_(
                self.encoder.parameters(), max_norm=par_pearl.encoder_clip_norm
            )
            torch.nn.utils.clip_grad_norm_(
                list(self.policy.parameters()) + list(self.qf1.parameters()) + list(self.qf2.parameters()),
                max_norm=par_pearl.policy_qf_clip_norm,
            )

            self.policy_optimizer.step()
            self.qf_optimizer.step()
            self.alpha_optimizer.step()
            self.encoder_optimizer.step()
            _clamp_log_alpha_(self.log_alpha)
            with torch.no_grad():
                self.alpha = self.log_alpha.exp().clamp(
                    min=par_pearl.alpha_min, max=par_pearl.alpha_max
                )

        self.soft_target_update(self.qf1, self.target_qf1)
        self.soft_target_update(self.qf2, self.target_qf2)

        import gc
        del meta_loss, meta_task_z, pearl_task_z
        gc.collect()

        return {
            "policy_loss": meta_p_loss.item(),
            "qf1_loss": meta_q_loss.item() / 2,
            "qf2_loss": meta_q_loss.item() / 2,
            "encoder_loss": meta_encoder_loss.item(),
            "alpha_loss": meta_a_loss.item(),
            "alpha": self.alpha.item(),
            "log_alpha": self.log_alpha.item(),
            "z_mean": self.encoder.z_mean.detach().cpu().numpy().mean().item(),
            "z_var": self.encoder.z_var.detach().cpu().numpy().mean().item(),
            "target_entropy": self.target_entropy,
            "pearl_loss": pearl_total_loss.item(),
            "policy_entropy": self._last_diag["policy_entropy"],
            "q_term": self._last_diag["q_term"],
            "entropy_term": self._last_diag["entropy_term"],
        }



    def calculate_sac_losses(
        self,
        meta_batch_size: int,
        batch_size: int,
        transition_batch: list,
        task_z=None,
    ):
        cur_obs, actions, rewards, next_obs, dones, adj, next_adj = transition_batch

        obs_h = par_cd.num_areas
        obs_w = self.observ_dim
        cur_obs = cur_obs.view(meta_batch_size * batch_size, obs_h, obs_w)
        actions = actions.view(meta_batch_size * batch_size, -1)
        rewards = rewards.view(meta_batch_size * batch_size, -1)
        next_obs = next_obs.view(meta_batch_size * batch_size, obs_h, obs_w)
        dones = dones.view(meta_batch_size * batch_size, -1)
        adj = adj.view(meta_batch_size * batch_size, obs_h, obs_h)
        next_adj = next_adj.view(meta_batch_size * batch_size, obs_h, obs_h)
        n = meta_batch_size * batch_size
        obs_flat = cur_obs.view(n, -1)
        next_obs_flat = next_obs.view(n, -1)

        if self.encoder is None:
            z = None
            z_det = None
        else:
            if task_z is None:
                raise RuntimeError("calculate_sac_losses 有 encoder 时必须传入 task_z")
            z = torch.cat([row.repeat(batch_size, 1) for row in task_z], dim=0)
            z_det = z.detach()

        with torch.no_grad():
            next_policy, next_log_policy = self._run_policy(next_obs, next_adj, z)
            min_target_q = torch.min(
                self._run_q(self.target_qf1, next_obs_flat, next_policy, z),
                self._run_q(self.target_qf2, next_obs_flat, next_policy, z),
            )
            target_v = min_target_q - self.alpha * next_log_policy
            target_q = rewards + self.gamma * (1 - dones) * target_v

        pred_q1 = self._run_q(self.qf1, obs_flat, actions, z)
        pred_q2 = self._run_q(self.qf2, obs_flat, actions, z)
        qf_loss = F.mse_loss(pred_q1, target_q) + F.mse_loss(pred_q2, target_q)

        policy, log_policy = self._run_policy(cur_obs, adj, z_det)
        min_q = torch.min(
            self._run_q(self.qf1, obs_flat, policy, z_det),
            self._run_q(self.qf2, obs_flat, policy, z_det),
        )

        policy_loss = (self.alpha * log_policy - min_q).mean()
        alpha_loss = -(self.log_alpha * (log_policy + self.target_entropy).detach()).mean()

        self._last_diag = {
            "policy_entropy": (-log_policy.mean()).item(),
            "q_term": min_q.mean().item(),
            "entropy_term": (self.alpha * log_policy.mean()).item(),
        }

        return policy_loss, qf_loss, alpha_loss


    def calculate_encoder_loss(self, iteration: int, context_batch: torch.Tensor):
        self.encoder.infer_posterior(context_batch)
        task_z = self.encoder.task_z

        kl_div = self.encoder.compute_kl_div()

        current_kl_lambda = par_pearl.kl_lambda_start + \
                            (par_pearl.kl_lambda_end - par_pearl.kl_lambda_start) * \
                            min(1.0, iteration / par_pearl.kl_anneal_epochs)

        encoder_loss = current_kl_lambda * kl_div

        return encoder_loss, task_z

    def finetune_train_step(
        self,
        context_batch: torch.Tensor,
        transition_batch: list,
        meta_batch_size: int,
        batch_size: int,
        update_actor: bool = True,
    ) -> dict:
        if self.encoder is None:
            raise RuntimeError("finetune_train_step 要求 SAC.encoder 已构造")
        with torch.no_grad():
            self.encoder.infer_posterior(context_batch, sample=False)
        task_z = self.encoder.task_z

        saved_det = self.policy.is_deterministic
        self.policy.is_deterministic = False
        policy_loss, qf_loss, alpha_loss = self.calculate_sac_losses(
            meta_batch_size, batch_size, transition_batch, task_z
        )
        self.policy.is_deterministic = saved_det

        if update_actor:
            saved_qf_grad = [p.requires_grad for p in self.qf_parameters]
            for p in self.qf_parameters:
                p.requires_grad_(False)

            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.policy.parameters() if p.requires_grad],
                max_norm=par_pearl.policy_qf_clip_norm,
            )
            self.policy_optimizer.step()

            for p, flag in zip(self.qf_parameters, saved_qf_grad):
                p.requires_grad_(flag)

        self.qf_optimizer.zero_grad()
        qf_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.qf_parameters, max_norm=par_pearl.policy_qf_clip_norm)
        self.qf_optimizer.step()

        if self.log_alpha.requires_grad:
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            _clamp_log_alpha_(self.log_alpha)
            with torch.no_grad():
                self.alpha = self.log_alpha.exp().clamp(
                    min=par_pearl.alpha_min, max=par_pearl.alpha_max
                )

        self.soft_target_update(self.qf1, self.target_qf1)
        self.soft_target_update(self.qf2, self.target_qf2)

        return {
            "policy_loss": policy_loss.item(),
            "qf1_loss": qf_loss.item() / 2,
            "qf2_loss": qf_loss.item() / 2,
            "encoder_loss": 0.0,
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item(),
            "policy_entropy": self._last_diag["policy_entropy"],
            "q_term": self._last_diag["q_term"],
            "entropy_term": self._last_diag["entropy_term"],
            "z_mean": self.encoder.z_mean.detach().cpu().numpy().mean().item(),
            "z_var": self.encoder.z_var.detach().cpu().numpy().mean().item(),
            "target_entropy": self.target_entropy,
        }

    def standard_train_step_hsac(
        self,
        transition_batch: list,
        meta_batch_size: int,
        batch_size: int,
    ) -> dict:
        if self.encoder is not None:
            raise RuntimeError("standard_train_step_hsac 要求 SAC.encoder is None")
        saved_det = self.policy.is_deterministic
        self.policy.is_deterministic = False
        policy_loss, qf_loss, alpha_loss = self.calculate_sac_losses(
            meta_batch_size, batch_size, transition_batch
        )
        self.policy.is_deterministic = saved_det

        saved_qf_grad = [p.requires_grad for p in self.qf_parameters]
        for p in self.qf_parameters:
            p.requires_grad_(False)

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=par_pearl.policy_qf_clip_norm)
        self.policy_optimizer.step()

        for p, flag in zip(self.qf_parameters, saved_qf_grad):
            p.requires_grad_(flag)

        self.qf_optimizer.zero_grad()
        qf_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.qf_parameters, max_norm=par_pearl.policy_qf_clip_norm)
        self.qf_optimizer.step()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        _clamp_log_alpha_(self.log_alpha)
        with torch.no_grad():
            self.alpha = self.log_alpha.exp().clamp(
                min=par_pearl.alpha_min, max=par_pearl.alpha_max
            )

        self.soft_target_update(self.qf1, self.target_qf1)
        self.soft_target_update(self.qf2, self.target_qf2)

        return {
            "policy_loss": policy_loss.item(),
            "qf1_loss": qf_loss.item() / 2,
            "qf2_loss": qf_loss.item() / 2,
            "encoder_loss": 0.0,
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item(),
            "policy_entropy": self._last_diag["policy_entropy"],
            "q_term": self._last_diag["q_term"],
            "entropy_term": self._last_diag["entropy_term"],
            "target_entropy": self.target_entropy,
        }

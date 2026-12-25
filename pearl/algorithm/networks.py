from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from Parameters import Parameters_PEARL
from GAT_Models import GAT

par_pearl = Parameters_PEARL()


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        hidden_activation: torch.nn.functional = F.relu,
        init_w: float = 3e-3,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_activation = hidden_activation
        self.fc_layers = nn.ModuleList()
        self.hidden_layers = [hidden_dim] * par_pearl.num_layers
        in_layer = input_dim

        for i, hidden_layer in enumerate(self.hidden_layers):
            fc_layer = nn.Linear(in_layer, hidden_layer)
            in_layer = hidden_layer
            self.__setattr__("fc_layer{}".format(i), fc_layer)
            self.fc_layers.append(fc_layer)

        self.last_fc_layer = nn.Linear(hidden_dim, output_dim)
        self.last_fc_layer.weight.data.uniform_(-init_w, init_w)
        self.last_fc_layer.bias.data.uniform_(-init_w, init_w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for fc_layer in self.fc_layers:
            x = self.hidden_activation(fc_layer(x))
        x = self.last_fc_layer(x)
        return x


class FlattenMLP(MLP):
    def forward(self, *x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = torch.cat(x, dim=-1)
        return super().forward(x)


class MLPEncoder(FlattenMLP):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        latent_dim: int,
        hidden_dim: int,
        device: torch.device,
    ) -> None:
        super().__init__(input_dim=input_dim, output_dim=output_dim, hidden_dim=hidden_dim)

        self.output_dim = output_dim
        self.latent_dim = latent_dim
        self.device = device

        self.z_mean = None
        self.z_var = None
        self.task_z = None
        self.clear_z()

    def clear_z(self, num_tasks: int = 1, sample: bool = True) -> None:
        self.z_mean = torch.zeros(num_tasks, self.latent_dim).to(self.device)
        self.z_var = torch.ones(num_tasks, self.latent_dim).to(self.device)

        self.sample_z(sample=sample)

        self.context = None

    def sample_z(self, sample: bool = True) -> None:
        if self.latent_dim == 0:
            self.task_z = torch.zeros(self.z_mean.shape[0], 0, device=self.device)
            return
        if not sample:
            self.task_z = self.z_mean
            return
        dists = []
        for mean, var in zip(torch.unbind(self.z_mean), torch.unbind(self.z_var)):
            dist = torch.distributions.Normal(mean, torch.sqrt(var))
            dists.append(dist)
        sampled_z = [dist.rsample() for dist in dists]
        self.task_z = torch.stack(sampled_z).to(self.device)

    @classmethod
    def product_of_gaussians(
        cls,
        mean: torch.Tensor,
        var: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        var = torch.clamp(var, min=1e-7)
        pog_var = 1.0 / torch.sum(torch.reciprocal(var), dim=0)
        pog_mean = pog_var * torch.sum(mean / var, dim=0)
        return pog_mean, pog_var

    def infer_posterior(self, context: torch.Tensor, sample: bool = True) -> None:
        new_context = context.view(-1, context.size(-1))

        params = self.forward(new_context)
        params = params.view(context.size(0), -1, self.output_dim).to(self.device)

        z_mean = torch.unbind(params[..., : self.latent_dim])
        z_var = torch.unbind(F.softplus(params[..., self.latent_dim :]))
        z_params = [self.product_of_gaussians(mu, var) for mu, var in zip(z_mean, z_var)]

        self.z_mean = torch.stack([z_param[0] for z_param in z_params]).to(self.device)
        self.z_var = torch.stack([z_param[1] for z_param in z_params]).to(self.device)
        self.sample_z(sample=sample)

    def compute_kl_div(self) -> torch.Tensor:
        prior = torch.distributions.Normal(
            torch.zeros(self.latent_dim).to(self.device),
            torch.ones(self.latent_dim).to(self.device),
        )

        posteriors = []
        for mean, var in zip(torch.unbind(self.z_mean), torch.unbind(self.z_var)):
            dist = torch.distributions.Normal(mean, torch.sqrt(var))
            posteriors.append(dist)

        kl_div = [torch.distributions.kl.kl_divergence(posterior, prior) for posterior in posteriors]
        kl_div = torch.stack(kl_div).sum().to(self.device)
        return kl_div


LOG_SIG_MIN = par_pearl.area_log_sig_min
LOG_SIG_MAX = par_pearl.area_log_sig_max


class TanhGaussianPolicy(nn.Module):
    def __init__(
        self,
        observ_dim: int,
        latent_dim: int,
        output_dim: int,
        feature_dim: int,
        is_deterministic: bool = False,
        policy_use_gat: bool = True,
    ) -> None:
        super().__init__()

        self.is_deterministic = is_deterministic
        self.latent_dim = latent_dim

        if policy_use_gat:
            self.gat_model = GAT(
                in_feature=observ_dim,
                hidden_feature=par_pearl.gat_hidden_dim,
                out_feature=observ_dim,
                dropout=par_pearl.dropout,
                attention_layers=par_pearl.gat_num_heads,
                alpha=par_pearl.alpha
            )
        else:
            self.gat_model = None

        self.norm = nn.LayerNorm(feature_dim)
        self.last_fc_layer = nn.Linear(feature_dim, output_dim)
        self.last_fc_log_std = nn.Linear(feature_dim, output_dim)
        self.last_fc_log_std.bias.data.fill_(-1.0)

        nn.init.xavier_uniform_(self.last_fc_layer.weight, gain=1.0)
        nn.init.constant_(self.last_fc_layer.bias, 0.0)
        nn.init.xavier_uniform_(self.last_fc_log_std.weight, gain=1.0)
        nn.init.constant_(self.last_fc_log_std.bias, 0.0)

    def forward(self, x: torch.Tensor, adj, task_z=None) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.gat_model is not None:
            x = self.gat_model(x, adj)
        B, N, _ = x.shape

        x = x.view(B, -1)
        if self.latent_dim > 0:
            if task_z is None:
                raise RuntimeError("TanhGaussianPolicy latent_dim>0 必须传入 task_z")
            x = torch.cat([x, task_z], dim=1)

        x = self.norm(x)
        mean = self.last_fc_layer(x)
        raw_log_std = self.last_fc_log_std(x)
        self.last_raw_log_std = raw_log_std.detach()
        log_std = torch.clamp(raw_log_std, LOG_SIG_MIN, LOG_SIG_MAX)
        self.last_clamped_log_std = log_std.detach()
        std = torch.exp(log_std)

        if self.is_deterministic:
            action = mean
            log_prob = None
        else:
            normal = Normal(mean, std)
            action = normal.rsample()

            log_prob = normal.log_prob(action)
            adjust = 2 * (np.log(2) - action - F.softplus(-2 * action))
            log_prob = log_prob - adjust
            log_prob = log_prob.sum(-1, keepdim=True)

        action = torch.tanh(action)

        return action, log_prob

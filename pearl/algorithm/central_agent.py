import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

LOG_SIG_MIN, LOG_SIG_MAX = -20, 2


def central_ckpt_path(save_dir: str, ckpt_tag) -> str:
    return os.path.join(save_dir, "central_agent", f"checkpoint_{ckpt_tag}.pt")


class CentralPolicy(nn.Module):

    def __init__(self, obs_dim, act_dim, hid=256, init_w=1e-3, deterministic=False):
        super().__init__()
        self.det = deterministic
        self.fc1 = nn.Linear(obs_dim, hid)
        self.fc2 = nn.Linear(hid, hid)
        self.mu = nn.Linear(hid, act_dim)
        self.log_std = nn.Linear(hid, act_dim)
        for m in [self.mu, self.log_std]:
            m.weight.data.uniform_(-init_w, init_w)
            m.bias.data.uniform_(-init_w, init_w)

    def forward(self, obs):
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        mu = self.mu(x)
        log_std = torch.clamp(self.log_std(x), LOG_SIG_MIN, LOG_SIG_MAX)
        std = torch.exp(log_std)

        if self.det:
            action = torch.tanh(mu)
            log_prob = None
        else:
            normal = Normal(mu, std)
            z = normal.rsample()
            action = torch.tanh(z)
            log_prob = normal.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6)
            log_prob = log_prob.sum(-1, keepdim=True)
        return action, log_prob, mu, log_std


class CentralAgent:
    def __init__(self,
                 num_areas: int,
                 obs_dim: int,
                 travel_time_matrix: np.ndarray,
                 hidden_dim: int = 256,
                 p_max: float = 0.2,
                 d_max: float = 0.3,
                 device: str = "cuda",
                 gamma: float = 1.0,
                 tau: float = 0.005,
                 qf_lr: float = 1e-4,
                 pi_lr: float = 1e-5,
                 alpha_lr: float = 3e-4,
                 alpha_init: float = 1.0,
                 target_entropy: float | None = None,
                 ):
        self.num_areas = num_areas
        self.p_max = p_max
        self.d_max = d_max
        self.device = torch.device(device)
        self.gamma, self.tau = gamma, tau
        self.static_travel_time_matrix = torch.as_tensor(travel_time_matrix, dtype=torch.float32, device=self.device).flatten().unsqueeze(0)

        dynamic_obs_dim = obs_dim
        static_obs_dim = self.static_travel_time_matrix.shape[1]
        full_obs_dim = dynamic_obs_dim + static_obs_dim

        act_dim = 3 * num_areas
        self.policy = CentralPolicy(full_obs_dim, act_dim, hidden_dim).to(self.device)
        for m in self.policy.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

        q_in = full_obs_dim + act_dim
        self.q1 = nn.Sequential(
            nn.Linear(q_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        ).to(self.device)

        self.q2 = nn.Sequential(
            nn.Linear(q_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        ).to(self.device)

        import copy
        self.q1_tgt = copy.deepcopy(self.q1).to(self.device)
        self.q2_tgt = copy.deepcopy(self.q2).to(self.device)
        for p in self.q1_tgt.parameters(): p.requires_grad = False
        for p in self.q2_tgt.parameters(): p.requires_grad = False

        self.pi_lr = pi_lr
        self.qf_lr = qf_lr
        self.pi_optim = torch.optim.Adam(self.policy.parameters(), lr=pi_lr)
        self.q_optim = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=qf_lr)

        self.log_alpha = torch.full(
            (1,), float(np.log(alpha_init)), requires_grad=True, device=self.device
        )
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        self.target_entropy = target_entropy or -act_dim
        self.alpha = self.log_alpha.exp()

    def _add_static_features(self, dynamic_obs_tensor: torch.Tensor) -> torch.Tensor:
        batch_size = dynamic_obs_tensor.shape[0]
        static_obs_tensor = self.static_travel_time_matrix.expand(batch_size, -1)
        full_obs = torch.cat([dynamic_obs_tensor, static_obs_tensor], dim=-1)
        return full_obs

    def _split(self, raw):
        N = self.num_areas
        d_raw, q_raw, p_raw = torch.split(raw, N, dim=-1)
        d = torch.tanh(d_raw) * self.d_max
        d = d - d.mean(dim=-1, keepdim=True)
        q = (torch.tanh(q_raw) + 1) * 0.1 + 0.8
        p = torch.tanh(p_raw) * self.p_max
        return d, q, p

    def _concat_processed(self, raw):
        return torch.cat(self._split(raw), dim=-1)

    @torch.no_grad()
    def select_action(self, obs_np: np.ndarray, eval_mode=False):
        obs_dyn = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)

        full_obs = self._add_static_features(obs_dyn)

        self.policy.det = eval_mode
        act_raw, _, _, _ = self.policy(full_obs)
        d, q, p = self._split(act_raw)
        return dict(delta=d.squeeze(0).cpu().numpy(),
                    q=q.squeeze(0).cpu().numpy(),
                    p=p.squeeze(0).cpu().numpy())

    def update_parameters(self, batch):
        obs_dyn = torch.as_tensor(batch["cur_obs"], dtype=torch.float32, device=self.device).view(len(batch["cur_obs"]), -1)
        next_obs_dyn = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device).view(len(batch["next_obs"]), -1)
        action = torch.as_tensor(batch["actions"], dtype=torch.float32, device=self.device)
        reward = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        done = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)

        full_obs = self._add_static_features(obs_dyn)
        full_next_obs = self._add_static_features(next_obs_dyn)

        with torch.no_grad():
            a2_raw, logp2, _, _ = self.policy(full_next_obs)
            a2 = self._concat_processed(a2_raw)
            q1_t = self.q1_tgt(torch.cat([full_next_obs, a2], dim=-1))
            q2_t = self.q2_tgt(torch.cat([full_next_obs, a2], dim=-1))
            min_q_t = torch.min(q1_t, q2_t) - self.alpha * logp2
            target_q = reward + self.gamma * (1 - done) * min_q_t

        cur_q1 = self.q1(torch.cat([full_obs, action], dim=-1))
        cur_q2 = self.q2(torch.cat([full_obs, action], dim=-1))
        q_loss = F.mse_loss(cur_q1, target_q) + F.mse_loss(cur_q2, target_q)

        self.q_optim.zero_grad()
        q_loss.backward()
        self.q_optim.step()

        a_raw, logp, _, _ = self.policy(full_obs)
        a = self._concat_processed(a_raw)
        min_q = torch.min(
            self.q1(torch.cat([full_obs, a], dim=-1)),
            self.q2(torch.cat([full_obs, a], dim=-1)),
        )
        pi_loss = (self.alpha * logp - min_q).mean()

        self.pi_optim.zero_grad()
        pi_loss.backward()
        self.pi_optim.step()

        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()
        self.alpha = self.log_alpha.exp()

        for main, tgt in [(self.q1, self.q1_tgt), (self.q2, self.q2_tgt)]:
            for p_main, p_tgt in zip(main.parameters(), tgt.parameters()):
                p_tgt.data.mul_(1 - self.tau).add_(self.tau * p_main.data)

        return dict(pi_loss=pi_loss.item(), q_loss=q_loss.item(),
                    alpha=self.alpha.item())

    def save_model(self, iteration, save_dir: str = "./checkpoints", include_optimizers: bool = True):
        agent_save_path = os.path.join(save_dir, "central_agent")
        os.makedirs(agent_save_path, exist_ok=True)

        ckpt_path = os.path.join(agent_save_path, f"checkpoint_{iteration}.pt")

        print(f"Saving Central Agent checkpoint to {ckpt_path}...")
        ckpt = {
            'policy_state_dict': self.policy.state_dict(),
            'q1_state_dict': self.q1.state_dict(),
            'q2_state_dict': self.q2.state_dict(),
            'q1_tgt_state_dict': self.q1_tgt.state_dict(),
            'q2_tgt_state_dict': self.q2_tgt.state_dict(),
            'log_alpha': self.log_alpha.detach().clone(),
        }
        if include_optimizers:
            ckpt['pi_optim_state_dict'] = self.pi_optim.state_dict()
            ckpt['q_optim_state_dict'] = self.q_optim.state_dict()
            ckpt['alpha_optim_state_dict'] = self.alpha_optim.state_dict()
        torch.save(ckpt, ckpt_path)

    def load_model(self, ckpt_path: str) -> bool:
        if not os.path.exists(ckpt_path):
            print(f"Error: Checkpoint path for Central Agent does not exist: {ckpt_path}")
            return False

        print(f"Loading Central Agent checkpoint from {ckpt_path}...")
        ckpt = torch.load(ckpt_path, map_location=self.device)

        self.policy.load_state_dict(ckpt['policy_state_dict'])
        self.q1.load_state_dict(ckpt['q1_state_dict'])
        self.q2.load_state_dict(ckpt['q2_state_dict'])
        self.q1_tgt.load_state_dict(ckpt['q1_tgt_state_dict'])
        self.q2_tgt.load_state_dict(ckpt['q2_tgt_state_dict'])

        self.log_alpha.data.copy_(ckpt['log_alpha'].data)
        self.alpha = self.log_alpha.exp()

        if 'pi_optim_state_dict' in ckpt:
            self.pi_optim.load_state_dict(ckpt['pi_optim_state_dict'])
        if 'q_optim_state_dict' in ckpt:
            self.q_optim.load_state_dict(ckpt['q_optim_state_dict'])
        if 'alpha_optim_state_dict' in ckpt:
            self.alpha_optim.load_state_dict(ckpt['alpha_optim_state_dict'])
        return True

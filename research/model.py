"""ND-EINet model and training bundle.

A pure-attention graph convolution (AGSE) + Mamba backbone with a
Wilson-Cowan physics-informed loss.  Dataset-dependent settings come from
``config_seed.py`` / ``config_faced.py`` / ``config_thu_ep.py``.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat, einsum

from prepare_eeg import ModelBundle


# ---------------------------------------------------------------------------
# Fixed shared constants (shared across datasets; not configurable)
# ---------------------------------------------------------------------------
HIDDEN_DIM = 64
GCN_HIDDEN_DIM = 64
GCN_K = 2
ATTENTION_DIM = 7
GCN_RESIDUAL_WEIGHT = 1.0
MAMBA_DIM = 64
MAMBA_D_STATE = 16
MAMBA_D_CONV = 4
MAMBA_EXPAND = 2
MAMBA_DT_RANK = 4
NUM_MAMBA_LAYERS = 1
DECODER_LAYERS = 2
DROPOUT = 0.4
SHARED_HIDDEN_DIM = 160
LAMBDA_RECON = 0.5
LR = 3e-4
WEIGHT_DECAY = 1e-4

PHYS_INITIAL_RATIO = 0.0
PHYS_WARMUP_MODE = 'linear'


class GraphConv(nn.Module):
    def __init__(self, k, in_channels, out_channels):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.Tensor(k * in_channels, out_channels))
        nn.init.xavier_uniform_(self.weight)

    @staticmethod
    def laplacian(w):
        d = torch.sum(w, dim=-1)
        d_re = 1 / torch.sqrt(d + 1e-5)
        d_matrix = torch.diag_embed(d_re)
        eye = torch.eye(d_matrix.shape[-1], device=w.device)
        if w.dim() == 3:
            eye = eye.unsqueeze(0)
        lap = eye - torch.matmul(torch.matmul(d_matrix, w), d_matrix)
        return lap

    def chebyshev_polynomial(self, x, lap):
        x0 = x
        if lap.dim() == 3:
            x1 = torch.einsum('bnm,bmc->bnc', lap, x)
        else:
            x1 = torch.einsum('nm,bmc->bnc', lap, x)
        if self.k == 1:
            return x0.unsqueeze(1)
        res = [x0, x1]
        for _ in range(2, self.k):
            if lap.dim() == 3:
                tk = 2 * torch.einsum('bnm,bmc->bnc', lap, res[-1]) - res[-2]
            else:
                tk = 2 * torch.einsum('nm,bmc->bnc', lap, res[-1]) - res[-2]
            res.append(tk)
        return torch.stack(res[:self.k], dim=1)

    def forward(self, x, adj):
        lap = self.laplacian(adj)
        cp = self.chebyshev_polynomial(x, lap)
        cp = cp.permute(0, 2, 3, 1).flatten(start_dim=2)
        return torch.matmul(cp, self.weight)


class AGSE(nn.Module):
    def __init__(self, num_nodes, in_features, hidden_features, gcn_k=2,
                 attention_dim=None, attention_scale_dim=None,
                 residual_weight=1.0):
        super().__init__()
        self.num_nodes = num_nodes
        self.attention_scale_dim = attention_scale_dim or num_nodes
        self.residual_weight = residual_weight
        attention_dim = attention_dim or in_features
        self.attn_q = nn.Linear(in_features, attention_dim)
        self.attn_k = nn.Linear(in_features, attention_dim)
        self.gcn = GraphConv(gcn_k, in_features, hidden_features)
        self.residual = nn.Linear(num_nodes * in_features, hidden_features)

    def forward(self, x):
        b = x.size(0)
        c = self.num_nodes

        q = self.attn_q(x)
        k = self.attn_k(x)
        attn = torch.bmm(q, k.transpose(1, 2))
        attn = F.softmax(attn / (self.attention_scale_dim ** 0.5), dim=-1)

        eye = torch.eye(c, device=attn.device).unsqueeze(0)
        adj = attn / (attn.sum(dim=-1, keepdim=True) + 1e-5) + eye

        out = self.gcn(x, adj)
        out = out.mean(dim=1)
        return out + self.residual_weight * self.residual(x.view(b, -1))


class Mamba(nn.Module):
    """Mamba block used by ND-EINet."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                 dt_rank=None):
        super().__init__()
        dt_rank = dt_rank or math.ceil(d_model / 16)
        bias = False
        conv_bias = True

        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = expand * d_model
        self.dt_rank = dt_rank

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + d_state * 2, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        a = repeat(torch.arange(1, d_state + 1), 'n -> d n', d=self.d_inner)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        b, length, _ = x.shape
        residual = x
        x = self.norm(x)

        x_and_z = self.in_proj(x)
        x, z = x_and_z.split(self.d_inner, dim=-1)

        x = rearrange(x, 'b l d -> b d l')
        x = self.conv1d(x)[:, :, :length]
        x = rearrange(x, 'b d l -> b l d')
        x = F.silu(x)

        y = self.ssm(x)
        y = y * F.silu(z)
        return self.out_proj(y) + residual

    def ssm(self, x):
        _, n = self.A_log.shape
        a = -torch.exp(self.A_log.float())
        d = self.D.float()

        x_dbl = self.x_proj(x)
        delta, b_state, c_state = x_dbl.split(
            [self.dt_rank, n, n], dim=-1
        )
        delta = F.softplus(self.dt_proj(delta))
        return self.selective_scan(x, delta, a, b_state, c_state, d)

    def selective_scan(self, u, delta, a, b_state, c_state, d):
        batch, length, d_inner = u.shape
        n = a.shape[1]

        delta_a = torch.exp(einsum(delta, a, 'b l d, d n -> b l d n'))
        delta_b_u = einsum(
            delta, b_state, u,
            'b l d, b l n, b l d -> b l d n',
        )

        state = torch.zeros((batch, d_inner, n), device=delta_a.device)
        outputs = []
        for i in range(length):
            state = delta_a[:, i] * state + delta_b_u[:, i]
            outputs.append(einsum(state, c_state[:, i, :], 'b d n, b n -> b d'))
        return torch.stack(outputs, dim=1) + u * d


class PhysicalDecoder(nn.Module):
    def __init__(self, in_features, hidden_dim, out_features, num_layers=1):
        super().__init__()
        self.proj = nn.Linear(in_features, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.extra_layers = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
            for _ in range(num_layers - 1)
        ])
        self.out = nn.Linear(hidden_dim, out_features)

    def forward(self, phys_states):
        x = F.relu(self.norm(self.proj(phys_states)))
        for layer in self.extra_layers:
            x = x + F.relu(layer(x))
        return self.out(x)


class NDEINet(nn.Module):
    def __init__(self, n_classes, num_nodes, in_features, decoder_hidden, dt,
                 attention_scale_dim):
        super().__init__()
        self.c = num_nodes
        self.f = in_features
        self.cf = num_nodes * in_features

        self.gcn = AGSE(
            num_nodes=num_nodes,
            in_features=in_features,
            hidden_features=GCN_HIDDEN_DIM,
            gcn_k=GCN_K,
            attention_dim=ATTENTION_DIM,
            attention_scale_dim=attention_scale_dim,
            residual_weight=GCN_RESIDUAL_WEIGHT,
        )
        self.backbone_projection = (
            nn.Linear(GCN_HIDDEN_DIM, MAMBA_DIM)
            if GCN_HIDDEN_DIM != MAMBA_DIM else nn.Identity()
        )
        self.mamba = nn.Sequential(*[
            Mamba(
                d_model=MAMBA_DIM,
                d_state=MAMBA_D_STATE,
                d_conv=MAMBA_D_CONV,
                expand=MAMBA_EXPAND,
                dt_rank=MAMBA_DT_RANK,
            ) for _ in range(NUM_MAMBA_LAYERS)
        ])

        self.shared_fc1 = nn.Linear(MAMBA_DIM, SHARED_HIDDEN_DIM)
        self.E_head = nn.Sequential(
            nn.Tanh(), nn.Linear(SHARED_HIDDEN_DIM, self.c)
        )
        self.I_head = nn.Sequential(
            nn.Tanh(), nn.Linear(SHARED_HIDDEN_DIM, self.c)
        )

        self.K_couple = nn.Parameter(torch.empty(self.c, self.c))
        nn.init.xavier_normal_(self.K_couple, gain=0.1)
        self.I_ext = nn.Parameter(torch.full((1, 1, self.c), 0.5))
        self.dt = nn.Parameter(torch.tensor(float(dt)))

        self.decoder = PhysicalDecoder(
            in_features=self.c * 2,
            hidden_dim=decoder_hidden,
            out_features=self.cf,
            num_layers=DECODER_LAYERS,
        )

        self.dropout = nn.Dropout(DROPOUT)
        self.cls = nn.Linear(self.c * 2, n_classes)

    def forward(self, x, sub_idx=None):
        batch, length, channels, features = x.shape
        x_flat = x.reshape(batch, length, self.cf)

        x_nodes = x.reshape(batch * length, channels, features)
        spatial_features = self.gcn(x_nodes)
        feat_seq = spatial_features.reshape(batch, length, -1)
        feat_seq = self.backbone_projection(feat_seq)
        feat_seq = self.mamba(feat_seq)

        shared_h = self.shared_fc1(feat_seq)
        e = self.E_head(shared_h)
        i = self.I_head(shared_h)

        phys_states = torch.cat([e, i], dim=-1)
        x_pred = self.decoder(phys_states)

        phys_features = torch.cat([e.mean(dim=1), i.mean(dim=1)], dim=-1)
        logits = self.cls(self.dropout(phys_features))
        return logits, e, i, x_pred, x_flat


class NDEINetLoss(nn.Module):
    def __init__(self, model_refs, config):
        super().__init__()
        self.K_couple = model_refs['K_couple']
        self.I_ext = model_refs['I_ext']
        self.dt = model_refs['dt']

        self.ce = nn.CrossEntropyLoss()
        self.mse = nn.MSELoss()
        self.lambda_recon = LAMBDA_RECON
        self._lambda_phys = config.LAMBDA_PHYS
        self._lambda_smooth = config.LAMBDA_SMOOTH
        self.phys_delay_epochs = config.PHYS_DELAY_EPOCHS
        self.warmup_epochs = config.WARMUP_EPOCHS
        self.phys_denom_min = config.PHYS_DENOM_MIN

        self.TAU_E = config.TAU_E
        self.TAU_I = config.TAU_I
        self.W_EE = config.W_EE
        self.W_EI = config.W_EI
        self.W_IE = config.W_IE
        self.W_II = config.W_II
        self.A_SIGMA = config.A_SIGMA

        initial_multiplier = (
            PHYS_INITIAL_RATIO if self.phys_delay_epochs > 0 else 1.0
        )
        self.lambda_phys = self._lambda_phys * initial_multiplier
        self.lambda_smooth = self._lambda_smooth * initial_multiplier

    def wc_sigma(self, x):
        x = torch.clamp(x, min=-8.0, max=8.0)
        return 1.0 / (1.0 + torch.exp(-self.A_SIGMA * x))

    def set_train_progress(self, epoch, batch_idx, num_batches):
        """Delay, then linearly warm auxiliary weights from exactly zero."""
        epoch_progress = epoch + batch_idx / max(num_batches, 1)
        if epoch_progress < self.phys_delay_epochs:
            multiplier = PHYS_INITIAL_RATIO
        elif self.warmup_epochs <= 0:
            multiplier = 1.0
        else:
            progress = min(max(
                (epoch_progress - self.phys_delay_epochs) / self.warmup_epochs,
                0.0,
            ), 1.0)
            multiplier = PHYS_INITIAL_RATIO + (
                1.0 - PHYS_INITIAL_RATIO
            ) * progress
        self.lambda_phys = self._lambda_phys * multiplier
        self.lambda_smooth = self._lambda_smooth * multiplier

    def compute_smoothness_loss(self, e, i):
        d_e_dt = torch.diff(e, dim=1) / self.dt
        d_i_dt = torch.diff(i, dim=1) / self.dt
        e_t = e[:, :-1, :]
        i_t = i[:, :-1, :]
        return (
            torch.mean(d_e_dt ** 2) / (torch.mean(e_t ** 2) + 1e-5)
            + torch.mean(d_i_dt ** 2) / (torch.mean(i_t ** 2) + 1e-5)
        )

    def compute_physics_loss(self, e, i):
        d_e_dt = torch.diff(e, dim=1) / self.dt
        d_i_dt = torch.diff(i, dim=1) / self.dt

        e_t = e[:, :-1, :]
        i_t = i[:, :-1, :]
        k_couple = self.K_couple

        term1 = torch.matmul(e_t, k_couple.T)
        term2 = e_t * k_couple.sum(dim=1)
        coupling = term1 - term2

        input_e = self.W_EE * e_t - self.W_EI * i_t + self.I_ext + coupling
        res_e = self.TAU_E * d_e_dt + e_t - self.wc_sigma(input_e)

        input_i = self.W_IE * e_t - self.W_II * i_t + coupling
        res_i = self.TAU_I * d_i_dt + i_t - self.wc_sigma(input_i)

        if self.phys_denom_min is None:
            energy_e = torch.mean(e_t ** 2) + 1e-5
            energy_i = torch.mean(i_t ** 2) + 1e-5
        else:
            energy_e = torch.mean(e_t ** 2).detach().clamp_min(self.phys_denom_min)
            energy_i = torch.mean(i_t ** 2).detach().clamp_min(self.phys_denom_min)
        return torch.mean(res_e ** 2) / energy_e + torch.mean(res_i ** 2) / energy_i

    def forward(self, outputs, targets):
        y, _sub_idx = targets
        logits, e, i, x_pred, x_input = outputs

        loss_ce = self.ce(logits, y)
        loss_recon = self.mse(x_pred, x_input)
        loss_phys = self.compute_physics_loss(e, i)
        loss_smooth = self.compute_smoothness_loss(e, i)
        base_loss = loss_ce + self.lambda_recon * loss_recon
        weighted_phys = self.lambda_phys * loss_phys
        total_loss = base_loss + weighted_phys + self.lambda_smooth * loss_smooth

        return total_loss, {
            'ce_loss': loss_ce.item(),
            'recon_loss': loss_recon.item(),
            'phys_loss': loss_phys.item(),
            'weighted_phys_loss': weighted_phys.item(),
            'lambda_phys': self.lambda_phys,
            'smooth_loss': loss_smooth.item(),
            'total_loss': total_loss.item(),
        }


def create_model(n_classes, ds_name, epochs=10):
    """Build the model, loss, optimizer and scheduler for a dataset.

    Model / loss settings come from ``research.config_<ds_name>``; the epoch
    count is supplied by the caller (``run.py --epochs``).
    """
    import research.config as config

    config.load(ds_name)
    model = NDEINet(
        n_classes=n_classes,
        num_nodes=config.NUM_NODES,
        in_features=config.IN_FEATURES,
        decoder_hidden=config.DECODER_HIDDEN,
        dt=config.DT,
        attention_scale_dim=config.ATTENTION_SCALE_DIM,
    )
    model_refs = {
        'K_couple': model.K_couple,
        'I_ext': model.I_ext,
        'dt': model.dt,
    }
    criterion = NDEINetLoss(model_refs=model_refs, config=config)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )

    from torch.optim.lr_scheduler import CosineAnnealingLR
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=1e-5,
    )
    config_snapshot = {
        key: copy.deepcopy(getattr(config, key))
        for key in dir(config)
        if key.isupper() and not key.startswith('_')
    }
    return ModelBundle(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        config=config_snapshot,
        scheduler=scheduler,
    )

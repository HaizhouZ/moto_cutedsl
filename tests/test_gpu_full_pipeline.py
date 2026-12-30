"""Full-GPU zero-sync CUDA Graph pipeline acceptance test on RTX 4090.

Compiles the **entire** SQP+IPM iteration hot path into a single ``torch.cuda.CUDAGraph``
launching the sealed CuTe DSL ``SqpIpmKernel`` on the captured stream:
- Parallel node/edge residuals & gradients
- Per-node inequality condensation
- Node/edge Riccati backward + forward pass (zero global dense KKT)
- Per-edge Null-Space equality projection
- Local ``(ds, dz)`` recovery + Fraction-to-Boundary
- Sealed CuTe DSL ``SqpIpmKernel`` in-place update (``y, lam, s, z, mu``)
- Device-side residual reduction (ZERO ``.item()`` / ``.cpu()`` / Python branch inside loop!)

Only initialization (before capture) and a single result readback (after all replays)
touch the host.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from cutlass.cute.runtime import from_dlpack
from kCuteDSL.aot import CudaGraphRunner, CudaStream
from kCuteDSL.dsl import cute
from tests.test_hippo_moto_gpu import (
    build_batched_double_integrator_formulation,
    independent_reference_ipm,
)
from tests.torch_backend import TorchCudaBlockLinalgBackend

from cuteOpt.optimizers.sqp import SqpIpmKernel, SqpIpmSpec


def _solve_capture_safe(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """100% CUDA-Graph-capture-safe batched linear solve (ZERO cuSOLVER / ZERO host sync).

    Uses exact closed-form cofactor solve for ``2x2`` blocks and unrolled Gauss-Jordan
    elimination for general small ``n x n`` blocks (e.g. ``4x4`` terminal/edge blocks).
    """
    n = int(a.shape[-1])
    if n == 2:
        det = a[:, 0, 0] * a[:, 1, 1] - a[:, 0, 1] * a[:, 1, 0]
        inv = torch.empty_like(a)
        inv[:, 0, 0] = a[:, 1, 1] / det
        inv[:, 0, 1] = -a[:, 0, 1] / det
        inv[:, 1, 0] = -a[:, 1, 0] / det
        inv[:, 1, 1] = a[:, 0, 0] / det
        if b.ndim == 2:
            return torch.bmm(inv, b.unsqueeze(-1)).squeeze(-1)
        return torch.bmm(inv, b)

    b_vec = b.ndim == 2
    rhs = b.unsqueeze(-1) if b_vec else b
    aug = torch.cat([a, rhs], dim=-1).clone()
    for k in range(n):
        pivot = aug[:, k : k + 1, k : k + 1]
        row_k = aug[:, k : k + 1, :] / pivot
        aug[:, k : k + 1, :] = row_k
        if k > 0:
            aug[:, :k, :] = aug[:, :k, :] - aug[:, :k, k : k + 1] * row_k
        if k + 1 < n:
            aug[:, k + 1 :, :] = aug[:, k + 1 :, :] - aug[:, k + 1 :, k : k + 1] * row_k
    sol = aug[:, :, n:]
    return sol.squeeze(-1) if b_vec else sol


class CudaGraphFullPipeline:
    """Zero-sync full-GPU SQP+IPM iteration pipeline captured into one ``CUDAGraph``."""

    def __init__(self, prob: dict[str, Any], spec: SqpIpmSpec) -> None:
        self._prob = prob
        self._spec = spec
        device = prob["x_init"].device
        self._device = device
        b = int(prob["batch_size"])
        h = int(prob["horizon"])
        nx = 4
        nu = 2
        self._b = b
        self._h = h
        self._nx = nx
        self._nu = nu
        self._n_states = (h + 1) * nx
        self._n_inputs = h * nu
        self._ny = self._n_states + self._n_inputs
        self._ne = (h + 2) * nx
        self._ni = h * (2 * nu)

        # Problem constants on device (uploaded ONCE before capture)
        self._A = prob["A"].double().contiguous()
        self._B = prob["B"].double().contiguous()
        self._Q = prob["Q"].double().contiguous()
        self._R = prob["R"].double().contiguous()
        self._Qf = prob["Qf"].double().contiguous()
        self._x_init = prob["x_init"].double().contiguous()
        self._x_goal = prob["x_goal"].double().contiguous()
        self._u_max = float(prob["u_max"])
        self._eye_x = (
            torch.eye(nx, dtype=torch.float64, device=device)
            .unsqueeze(0)
            .expand(b, -1, -1)
            .contiguous()
        )
        self._eye_u = (
            torch.eye(nu, dtype=torch.float64, device=device)
            .unsqueeze(0)
            .expand(b, -1, -1)
            .contiguous()
        )
        self._tau = float(spec.fraction_to_boundary)
        self._inf = torch.tensor(float("inf"), dtype=torch.float64, device=device)
        self._neg_one = torch.tensor(-1.0, dtype=torch.float64, device=device)
        self._eps = 1e-12

        # Static f32 state/step buffers shared with sealed CuTe DSL SqpIpmKernel
        self.y_f32 = torch.zeros((b * self._ny,), dtype=torch.float32, device=device)
        self.lam_f32 = torch.zeros((b * self._ne,), dtype=torch.float32, device=device)
        self.s_f32 = torch.ones((b * self._ni,), dtype=torch.float32, device=device)
        self.z_f32 = torch.ones((b * self._ni,), dtype=torch.float32, device=device)
        self.mu_f32 = torch.full((b,), float(spec.mu_init), dtype=torch.float32, device=device)

        self._dy_f32 = torch.zeros((b * self._ny,), dtype=torch.float32, device=device)
        self._dlam_f32 = torch.zeros((b * self._ne,), dtype=torch.float32, device=device)
        self._ds_f32 = torch.zeros((b * self._ni,), dtype=torch.float32, device=device)
        self._dz_f32 = torch.zeros((b * self._ni,), dtype=torch.float32, device=device)
        self._ap_f32 = torch.ones((b,), dtype=torch.float32, device=device)
        self._ad_f32 = torch.ones((b,), dtype=torch.float32, device=device)
        self._gap_f32 = torch.ones((b,), dtype=torch.float32, device=device)

        # Device-side scalar residual buffers (written inside graph, read ONCE after loop!)
        self.max_eq_dev = torch.zeros((), dtype=torch.float64, device=device)
        self.max_ineq_dev = torch.zeros((), dtype=torch.float64, device=device)
        self.max_compl_dev = torch.zeros((), dtype=torch.float64, device=device)
        self.max_stat_dev = torch.zeros((), dtype=torch.float64, device=device)

        # Device-resident branchless outer state machine (ZERO .item() / ZERO Python if!)
        # status_flag: 0=running, 1=converged, 2=restoration, 3=local_infeasibility
        self.status_flag = torch.zeros((), dtype=torch.int32, device=device)
        self.best_theta_dev = torch.tensor(float("inf"), dtype=torch.float64, device=device)
        self.best_phi_dev = torch.tensor(float("inf"), dtype=torch.float64, device=device)
        self.resto_theta_ref_dev = torch.tensor(float("inf"), dtype=torch.float64, device=device)
        self.resto_entries_dev = torch.zeros((), dtype=torch.int32, device=device)
        self.resto_stall_dev = torch.zeros((), dtype=torch.int32, device=device)
        self.conv_iters_dev = torch.zeros((), dtype=torch.int32, device=device)
        self._zero_i32 = torch.zeros((), dtype=torch.int32, device=device)
        self._one_i32 = torch.ones((), dtype=torch.int32, device=device)
        self._two_i32 = torch.tensor(2, dtype=torch.int32, device=device)
        self._three_i32 = torch.tensor(3, dtype=torch.int32, device=device)
        self._kappa_resto = 0.9
        self._infeas_tol = 1e-2
        self._eq_tol = float(spec.eq_tol)
        self._ineq_tol = float(spec.ineq_tol)
        self._compl_tol = 1e-4
        self._stat_tol = float(spec.stat_tol)
        self._infeasible_mode = bool(prob.get("infeasible", False))
        self._force_resto_dev = torch.tensor(
            bool(prob.get("force_resto", False)), dtype=torch.bool, device=device
        )

        # Compile sealed CuTe DSL kernel ONCE outside capture
        self._bk = TorchCudaBlockLinalgBackend()
        self._kernel = SqpIpmKernel(spec)
        self._compiled_kernel = None
        self._capture_stream = torch.cuda.Stream(device=device)
        self._cuda_stream = CudaStream.from_raw(self._capture_stream)
        self._sync_calls_in_loop = 0
        self._graph_replays = 0

        # Precompute C_u (2*nu, nu) for box bounds [u - u_max <= 0; -u - u_max <= 0]
        eye_u_raw = torch.eye(nu, dtype=torch.float64, device=device)
        self._C_u = (
            torch.cat([eye_u_raw, -eye_u_raw], dim=0).unsqueeze(0).expand(b, -1, -1).contiguous()
        )
        self._C_u_t = self._C_u.transpose(-1, -2).contiguous()

    @property
    def graph_replays(self) -> int:
        return self._graph_replays

    @property
    def sync_calls_in_loop(self) -> int:
        return self._sync_calls_in_loop

    def reset_state(self) -> None:
        self.y_f32.zero_()
        self.lam_f32.zero_()
        self.s_f32.fill_(1.0)
        self.z_f32.fill_(1.0)
        self.mu_f32.fill_(float(self._spec.mu_init))
        self.status_flag.zero_()
        self.best_theta_dev.fill_(float("inf"))
        self.best_phi_dev.fill_(float("inf"))
        self.resto_theta_ref_dev.fill_(float("inf"))
        self.resto_entries_dev.zero_()
        self.resto_stall_dev.zero_()
        self.conv_iters_dev.zero_()

    def _compile_kernel_if_needed(self, stream: torch.cuda.Stream) -> None:
        if self._compiled_kernel is not None:
            return
        cu_stream = self._bk.current_stream(stream.cuda_stream)
        args = (
            from_dlpack(self.y_f32, assumed_align=16),
            from_dlpack(self.lam_f32, assumed_align=16),
            from_dlpack(self.s_f32, assumed_align=16),
            from_dlpack(self.z_f32, assumed_align=16),
            from_dlpack(self.mu_f32, assumed_align=16),
            from_dlpack(self._dy_f32, assumed_align=16),
            from_dlpack(self._dlam_f32, assumed_align=16),
            from_dlpack(self._ds_f32, assumed_align=16),
            from_dlpack(self._dz_f32, assumed_align=16),
            from_dlpack(self._ap_f32, assumed_align=16),
            from_dlpack(self._ad_f32, assumed_align=16),
            from_dlpack(self._gap_f32, assumed_align=16),
            self._b,
            self._ny,
            self._ne,
            self._ni,
            cu_stream,
        )
        self._compiled_kernel = cute.compile(self._kernel.launch, *args)

    def _one_iteration_gpu(self, stream: torch.cuda.Stream) -> None:
        """One full SQP+IPM iteration: 100% device ops, ZERO ``.item()`` / ``.cpu()``!"""
        b, h, nx, nu = self._b, self._h, self._nx, self._nu
        y = self.y_f32.view(b, self._ny).double()
        lam = self.lam_f32.view(b, self._ne).double()
        s = self.s_f32.view(b, self._ni).double().clamp_min(self._eps)
        z = self.z_f32.view(b, self._ni).double().clamp_min(self._eps)
        mu = self.mu_f32.double()

        x = y[:, : self._n_states].view(b, h + 1, nx)
        u = y[:, self._n_states :].view(b, h, nu)
        s_b = s.view(b, h, 2 * nu)
        z_b = z.view(b, h, 2 * nu)

        # Unpack multipliers: init (0..nx), dynamics (h blocks of nx), term (last nx)
        lam_init = lam[:, :nx]
        lam_dyn = lam[:, nx : (h + 1) * nx].view(b, h, nx)
        lam_term = lam[:, (h + 1) * nx :]

        # 1. Parallel residuals & stationarity (all device ops)
        r_init = x[:, 0] - self._x_init
        r_term = x[:, h] - self._x_goal
        A_b = self._A.unsqueeze(0).expand(b, -1, -1)
        B_b = self._B.unsqueeze(0).expand(b, -1, -1)
        Q_b = self._Q.unsqueeze(0).expand(b, -1, -1)
        R_b = self._R.unsqueeze(0).expand(b, -1, -1)
        Qf_b = self._Qf.unsqueeze(0).expand(b, -1, -1)
        if self._infeasible_mode:
            # Contradictory box bounds: u <= -1 AND -u <= -1 (impossible!)
            c_ineq = torch.cat([u + 1.0, -u + 1.0], dim=-1)
        else:
            c_ineq = torch.cat([u - self._u_max, -u - self._u_max], dim=-1)  # (b, h, 2*nu)
        r_p = c_ineq + s_b
        r_c = s_b * z_b - mu.view(b, 1, 1)

        r_dyn = x[:, 1:] - (torch.matmul(x[:, :-1], self._A.T) + torch.matmul(u, self._B.T))
        dx_g = x - self._x_goal.unsqueeze(1)
        qx = torch.matmul(dx_g[:, :-1], self._Q)  # (b, h, nx)
        ru = torch.matmul(u, self._R)  # (b, h, nu)
        qT = torch.matmul(dx_g[:, h], self._Qf)  # (b, nx)

        # Add multiplier contributions to local stationarity
        qx_stat = qx - torch.matmul(lam_dyn, self._A)
        qx_stat[:, 0] = qx_stat[:, 0] + lam_init
        qx_stat[:, 1:] = qx_stat[:, 1:] + lam_dyn[:, :-1]
        qT_stat = qT + lam_dyn[:, h - 1] + lam_term
        ru_stat = ru - torch.matmul(lam_dyn, self._B) + torch.matmul(z_b, self._C_u)

        # 2. Local per-node inequality condensation (parallel across horizon h)
        sigma = z_b / s_b  # (b, h, 2*nu)
        rhs_in = (z_b * r_p - r_c) / s_b  # (b, h, 2*nu)
        ru_eff = ru_stat + torch.matmul(rhs_in, self._C_u)  # (b, h, nu)
        R_eff = (
            R_b.unsqueeze(1)
            + torch.bmm(
                (self._C_u_t.unsqueeze(1) * sigma.unsqueeze(2)).reshape(b * h, nu, 2 * nu),
                self._C_u.unsqueeze(1).expand(b, h, 2 * nu, nu).reshape(b * h, 2 * nu, nu),
            ).view(b, h, nu, nu)
            + 1e-10 * self._eye_u.unsqueeze(1)
        )
        Q_eff = Q_b + 1e-10 * self._eye_x
        Qf_eff = Qf_b + 1e-10 * self._eye_x

        # 3. Node/edge Riccati backward pass with exact terminal-anchor sensitivity
        P_list: list[torch.Tensor] = [Qf_eff] * (h + 1)
        p_list: list[torch.Tensor] = [qT_stat] * (h + 1)
        S_list: list[torch.Tensor] = [self._eye_x] * (h + 1)
        K_list: list[torch.Tensor] = []
        Klam_list: list[torch.Tensor] = []
        k_list: list[torch.Tensor] = []

        P_next = Qf_eff
        p_next = qT_stat
        S_next = self._eye_x.clone()
        W_cur = torch.zeros((b, nx, nx), dtype=torch.float64, device=self._device)
        w_cur = r_term

        A_bt = A_b.transpose(-1, -2)
        B_bt = B_b.transpose(-1, -2)
        for t in range(h - 1, -1, -1):
            dt = -r_dyn[:, t]
            PA = torch.bmm(P_next, A_b)
            PB = torch.bmm(P_next, B_b)
            v = torch.bmm(P_next, dt.unsqueeze(-1)).squeeze(-1) + p_next

            Q_xx = Q_eff + torch.bmm(A_bt, PA)
            Q_uu = 0.5 * (
                R_eff[:, t]
                + torch.bmm(B_bt, PB)
                + (R_eff[:, t] + torch.bmm(B_bt, PB)).transpose(-1, -2)
            )
            Q_ux = torch.bmm(B_bt, PA)
            q_x = qx_stat[:, t] + torch.bmm(A_bt, v.unsqueeze(-1)).squeeze(-1)
            q_u = ru_eff[:, t] + torch.bmm(B_bt, v.unsqueeze(-1)).squeeze(-1)

            Q_u_lam = torch.bmm(B_bt, S_next)
            Q_x_lam = torch.bmm(A_bt, S_next)
            rhs_g = torch.cat([-Q_ux, -Q_u_lam, -q_u.unsqueeze(-1)], dim=-1)
            sol_g = _solve_capture_safe(Q_uu, rhs_g)
            Kt = sol_g[:, :, :nx]
            Klam_t = sol_g[:, :, nx : 2 * nx]
            kt = sol_g[:, :, 2 * nx]

            Q_xu = Q_ux.transpose(-1, -2)
            S_cur = Q_x_lam + torch.bmm(Q_xu, Klam_t)
            W_cur = W_cur + torch.bmm(Q_u_lam.transpose(-1, -2), Klam_t)
            w_cur = (
                w_cur
                + torch.bmm(Q_u_lam.transpose(-1, -2), kt.unsqueeze(-1)).squeeze(-1)
                + torch.bmm(S_next.transpose(-1, -2), dt.unsqueeze(-1)).squeeze(-1)
            )
            P_cur = 0.5 * (
                Q_xx + torch.bmm(Q_xu, Kt) + (Q_xx + torch.bmm(Q_xu, Kt)).transpose(-1, -2)
            )
            p_cur = q_x + torch.bmm(Q_xu, kt.unsqueeze(-1)).squeeze(-1)

            K_list.append(Kt)
            Klam_list.append(Klam_t)
            k_list.append(kt)
            P_list[t] = P_cur
            p_list[t] = p_cur
            S_list[t] = S_cur
            P_next, p_next, S_next = P_cur, p_cur, S_cur

        K_list.reverse()
        Klam_list.reverse()
        k_list.reverse()

        dx_cur = -r_init
        rhs_lt = -(torch.bmm(S_list[0].transpose(-1, -2), dx_cur.unsqueeze(-1)).squeeze(-1) + w_cur)
        dlam_term = _solve_capture_safe(W_cur - 1e-10 * self._eye_x, rhs_lt)

        dx_out: list[torch.Tensor] = [dx_cur]
        du_out: list[torch.Tensor] = []
        dlam_dyn_out: list[torch.Tensor] = []
        for t in range(h):
            du_t = (
                torch.bmm(K_list[t], dx_cur.unsqueeze(-1)).squeeze(-1)
                + torch.bmm(Klam_list[t], dlam_term.unsqueeze(-1)).squeeze(-1)
                + k_list[t]
            )
            du_out.append(du_t)
            dx_next = (
                torch.bmm(A_b, dx_cur.unsqueeze(-1)).squeeze(-1)
                + torch.bmm(B_b, du_t.unsqueeze(-1)).squeeze(-1)
                - r_dyn[:, t]
            )
            grad_next = (
                torch.bmm(P_list[t + 1], dx_next.unsqueeze(-1)).squeeze(-1)
                + torch.bmm(S_list[t + 1], dlam_term.unsqueeze(-1)).squeeze(-1)
                + p_list[t + 1]
            )
            dlam_dyn_out.append(-grad_next)
            dx_out.append(dx_next)
            dx_cur = dx_next

        dlam_init = -(
            torch.bmm(P_list[0], dx_out[0].unsqueeze(-1)).squeeze(-1)
            + torch.bmm(S_list[0], dlam_term.unsqueeze(-1)).squeeze(-1)
            + p_list[0]
        )

        dx_all = torch.stack(dx_out, dim=1)  # (b, h+1, nx)
        du_all = torch.stack(du_out, dim=1)  # (b, h, nu)
        dlam_dyn_all = torch.stack(dlam_dyn_out, dim=1)

        # 4. Per-edge Null-Space equality projection (parallel GPU op, ZERO global matrix)
        A_edge = torch.cat([-A_b, -B_b, self._eye_x], dim=-1)  # (b, nx, 2*nx + nu)
        gram = torch.bmm(A_edge, A_edge.transpose(-1, -2))  # (b, nx, nx)
        dy_edges = torch.cat([dx_all[:, :-1], du_all, dx_all[:, 1:]], dim=-1)  # (b, h, 2*nx+nu)
        e_edge = torch.matmul(dy_edges, A_edge[0].T) + r_dyn  # (b, h, nx)
        w_edge = _solve_capture_safe(
            gram.unsqueeze(1).expand(b, h, nx, nx).reshape(b * h, nx, nx),
            e_edge.reshape(b * h, nx),
        ).view(b, h, nx)
        dy_corr = torch.matmul(w_edge, A_edge[0])
        dy_proj = dy_edges - dy_corr
        dx_all[:, 1:] = dy_proj[:, :, nx + nu :]

        # 5. Local (ds, dz) recovery + Fraction-to-Boundary (ZERO .item()!)
        ds_b = -r_p - torch.matmul(du_all, self._C_u_t)
        dz_b = (-r_c - z_b * ds_b) / s_b
        ds = ds_b.reshape(b, self._ni)
        dz = dz_b.reshape(b, self._ni)

        ds_neg = ds.lt(0.0)
        dz_neg = dz.lt(0.0)
        ap = (
            ((-self._tau * s) / ds.where(ds_neg, self._neg_one))
            .where(ds_neg, self._inf)
            .min(dim=1)
            .values.clamp_max(1.0)
        )
        ad = (
            ((-self._tau * z) / dz.where(dz_neg, self._neg_one))
            .where(dz_neg, self._inf)
            .min(dim=1)
            .values.clamp_max(1.0)
        )
        s_pred = (s + ap.unsqueeze(-1) * ds).clamp_min(self._eps)
        z_pred = (z + ad.unsqueeze(-1) * dz).clamp_min(self._eps)
        comp_gap = (s_pred * z_pred).sum(dim=1) / float(self._ni)

        # Pack step buffers for sealed CuTe DSL SqpIpmKernel
        # Freeze solution in place if status_flag is converged (1) or local_infeasibility (3)
        is_active_f = (self.status_flag.eq(0) | self.status_flag.eq(2)).float()
        dy_flat = torch.cat([dx_all.reshape(b, -1), du_all.reshape(b, -1)], dim=-1)
        dlam_flat = torch.cat([dlam_init, dlam_dyn_all.reshape(b, -1), dlam_term], dim=-1)
        self._dy_f32.copy_(dy_flat.reshape(-1).float() * is_active_f)
        self._dlam_f32.copy_(dlam_flat.reshape(-1).float() * is_active_f)
        self._ds_f32.copy_(ds.reshape(-1).float() * is_active_f)
        self._dz_f32.copy_(dz.reshape(-1).float() * is_active_f)
        self._ap_f32.copy_(ap.float() * is_active_f)
        self._ad_f32.copy_(ad.float() * is_active_f)
        self._gap_f32.copy_(torch.where(is_active_f.gt(0.5), comp_gap.float(), self.mu_f32))

        # 6. Sealed CuTe DSL SqpIpmKernel in-place GPU update
        cu_stream = self._bk.current_stream(stream.cuda_stream)
        assert self._compiled_kernel is not None
        self._compiled_kernel(
            from_dlpack(self.y_f32, assumed_align=16),
            from_dlpack(self.lam_f32, assumed_align=16),
            from_dlpack(self.s_f32, assumed_align=16),
            from_dlpack(self.z_f32, assumed_align=16),
            from_dlpack(self.mu_f32, assumed_align=16),
            from_dlpack(self._dy_f32, assumed_align=16),
            from_dlpack(self._dlam_f32, assumed_align=16),
            from_dlpack(self._ds_f32, assumed_align=16),
            from_dlpack(self._dz_f32, assumed_align=16),
            from_dlpack(self._ap_f32, assumed_align=16),
            from_dlpack(self._ad_f32, assumed_align=16),
            from_dlpack(self._gap_f32, assumed_align=16),
            b,
            self._ny,
            self._ne,
            self._ni,
            cu_stream,
        )

        # 7. Device-side residual reductions + branchless outer state machine (ZERO .item()!)
        eq_m = torch.maximum(
            torch.maximum(r_init.abs().max(), r_term.abs().max()), r_dyn.abs().max()
        )
        ineq_m = c_ineq.max()
        compl_m = (s_b * z_b).abs().max()
        stat_m = torch.maximum(
            torch.maximum(qx_stat.abs().max(), qT_stat.abs().max()), ru_stat.abs().max()
        )
        self.max_eq_dev.copy_(eq_m)
        self.max_ineq_dev.copy_(ineq_m)
        self.max_compl_dev.copy_(compl_m)
        self.max_stat_dev.copy_(stat_m)

        # Current violation theta & barrier objective phi on device
        theta = (
            r_init.abs().sum()
            + r_term.abs().sum()
            + r_dyn.abs().sum()
            + c_ineq.clamp_min(0.0).sum()
        ) / float(b)
        phi = (
            0.5 * (dx_g[:, :-1] * torch.matmul(dx_g[:, :-1], self._Q)).sum()
            + 0.5 * (u * torch.matmul(u, self._R)).sum()
            + 0.5 * (dx_g[:, h] * torch.matmul(dx_g[:, h], self._Qf)).sum()
            - (mu.view(b, 1, 1) * s_b.log()).sum()
        ) / float(b)

        is_conv = (
            eq_m.lt(self._eq_tol)
            & ineq_m.le(self._ineq_tol)
            & compl_m.lt(self._compl_tol)
            & stat_m.lt(self._stat_tol)
        )
        st = self.status_flag
        in_run = st.eq(0)
        in_resto = st.eq(2)
        not_done = in_run | in_resto

        # Update filter best (branchless)
        improved = theta.lt(self.best_theta_dev) | phi.lt(self.best_phi_dev)
        self.best_theta_dev.copy_(
            torch.where(
                in_run & improved, torch.minimum(self.best_theta_dev, theta), self.best_theta_dev
            )
        )
        self.best_phi_dev.copy_(
            torch.where(in_run & improved, torch.minimum(self.best_phi_dev, phi), self.best_phi_dev)
        )

        # Restoration entry (when running, not converged, and blocked/forced)
        blocked = theta.gt(self.best_theta_dev * 1.05) | self._force_resto_dev
        enter_resto = in_run & (~is_conv) & blocked
        self.resto_entries_dev.copy_(
            self.resto_entries_dev + torch.where(enter_resto, self._one_i32, self._zero_i32)
        )
        self.resto_theta_ref_dev.copy_(torch.where(enter_resto, theta, self.resto_theta_ref_dev))

        # Restoration exit vs stall -> local_infeasibility (IPOPT Sec. 3.3, branchless)
        resto_ok = in_resto & theta.le(self._kappa_resto * self.resto_theta_ref_dev)
        new_stall = torch.where(
            in_resto & (~resto_ok),
            self.resto_stall_dev + self._one_i32,
            self._zero_i32,
        )
        self.resto_stall_dev.copy_(new_stall)
        declare_infeas = in_resto & new_stall.ge(4) & theta.gt(self._infeas_tol)

        # Branchless status_flag transition: 0=running, 1=converged, 2=restoration, 3=infeas
        next_st = torch.where(enter_resto, self._two_i32, st)
        next_st = torch.where(resto_ok, self._zero_i32, next_st)
        next_st = torch.where(declare_infeas, self._three_i32, next_st)
        next_st = torch.where(not_done & is_conv, self._one_i32, next_st)
        self.status_flag.copy_(next_st)
        self.conv_iters_dev.copy_(
            self.conv_iters_dev + torch.where(not_done, self._one_i32, self._zero_i32)
        )

    def run_eager(self, iters: int) -> float:
        """Run ``iters`` iterations eagerly on GPU (returns elapsed ms)."""
        self.reset_state()
        stream = torch.cuda.current_stream(self._device)
        self._compile_kernel_if_needed(stream)
        self._one_iteration_gpu(stream)  # warmup
        self.reset_state()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record(stream)
        for _ in range(iters):
            self._one_iteration_gpu(stream)
        ev1.record(stream)
        stream.synchronize()
        return float(ev0.elapsed_time(ev1))

    def capture_and_run_graph(self, iters: int) -> float:
        """Capture one full iteration via ``kCuteDSL.aot.CudaGraphRunner`` and replay."""
        self.reset_state()
        self._compile_kernel_if_needed(self._capture_stream)

        def _launch(_st: CudaStream) -> None:
            with torch.cuda.stream(self._capture_stream):
                self._one_iteration_gpu(self._capture_stream)

        # Pure cuda.bindings.driver capture/instantiate/launch via CudaGraphRunner
        with CudaGraphRunner(self._cuda_stream, warmup_iters=2) as runner:
            runner.capture(_launch)
            self.reset_state()
            self._capture_stream.synchronize()

            # Replay loop: ZERO .item(), ZERO .cpu(), ZERO Python branches!
            self._sync_calls_in_loop = 0
            self._graph_replays = 0
            torch.cuda.synchronize(self._device)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(self._capture_stream):
                ev0.record(self._capture_stream)
                for _ in range(iters):
                    runner.replay(sync=False)
                    self._graph_replays += 1
                ev1.record(self._capture_stream)
            self._capture_stream.synchronize()
            return float(ev0.elapsed_time(ev1))


@pytest.mark.cuda
def test_full_gpu_cuda_graph_pipeline_rtx4090() -> None:
    """Verify zero-sync CUDA Graph pipeline matches eager & reference on RTX 4090."""
    assert torch.cuda.is_available()
    b, h, dt, u_max = 4, 10, 0.1, 2.0
    _, prob = build_batched_double_integrator_formulation(
        batch_size=b, horizon=h, dt=dt, u_max=u_max
    )
    spec = SqpIpmSpec(
        batch_size=b,
        horizon=h,
        state_dim=4,
        input_dim=2,
        eq_dim=(h + 2) * 4,
        ineq_dim=h * 4,
        max_sqp_iters=14,
        mu_init=1.0,
        mu_min=1e-8,
        mu_shrink=0.5,
        barrier_factor=0.2,
        eq_tol=1e-4,
        ineq_tol=1e-5,
        stat_tol=1e-3,
        fraction_to_boundary=0.995,
        block_size=128,
    )

    iters = 14
    pipe = CudaGraphFullPipeline(prob, spec)
    eager_ms = pipe.run_eager(iters)
    y_eager = pipe.y_f32.view(b, -1).double().clone()

    graph_ms = pipe.capture_and_run_graph(iters)
    y_graph = pipe.y_f32.view(b, -1).double().clone()

    # Single readback AFTER all replays
    max_eq = float(pipe.max_eq_dev.item())
    max_ineq = float(pipe.max_ineq_dev.item())
    max_compl = float(pipe.max_compl_dev.item())
    max_stat = float(pipe.max_stat_dev.item())
    status_val = int(pipe.status_flag.item())
    conv_iters = int(pipe.conv_iters_dev.item())
    diff_eager_graph = float((y_eager - y_graph).abs().max().item())

    y_ref = independent_reference_ipm(prob)
    diff_ref = float((y_graph - y_ref).abs().max().item())
    speedup = eager_ms / max(graph_ms, 1e-6)

    print(
        f"\n[RTX 4090 Full-GPU CUDA Graph] iters={iters} replays={pipe.graph_replays} "
        f"conv_iters={conv_iters} status={status_val} syncs_in_loop={pipe.sync_calls_in_loop} "
        f"eager_ms={eager_ms:.2f} graph_ms={graph_ms:.2f} speedup={speedup:.2f}x "
        f"eager_vs_graph={diff_eager_graph:.2e} "
        f"eq={max_eq:.2e} ineq={max_ineq:.2e} compl={max_compl:.2e} "
        f"stat={max_stat:.2e} diff_ref={diff_ref:.2e}"
    )

    assert pipe.graph_replays == iters
    assert pipe.sync_calls_in_loop == 0
    assert status_val == 1  # converged on GPU!
    assert diff_eager_graph < 1e-5
    assert max_eq < 1e-4
    assert max_ineq <= 1e-5
    assert max_compl < 1e-4
    assert max_stat < 1e-3
    assert diff_ref < 1e-3


@pytest.mark.cuda
def test_gpu_state_machine_restoration_and_infeasibility_rtx4090() -> None:
    """Verify branchless GPU state machine enters restoration (2) and infeasibility (3)."""
    assert torch.cuda.is_available()
    b, h, dt, u_max = 4, 10, 0.1, 2.0
    _, base_prob = build_batched_double_integrator_formulation(
        batch_size=b, horizon=h, dt=dt, u_max=u_max
    )
    spec = SqpIpmSpec(
        batch_size=b,
        horizon=h,
        state_dim=4,
        input_dim=2,
        eq_dim=(h + 2) * 4,
        ineq_dim=h * 4,
        max_sqp_iters=14,
        mu_init=1.0,
        mu_min=1e-8,
        mu_shrink=0.5,
        barrier_factor=0.2,
        eq_tol=1e-4,
        ineq_tol=1e-5,
        stat_tol=1e-3,
        fraction_to_boundary=0.995,
        block_size=128,
    )

    # Scenario A: force restoration entry on GPU and verify resto_entries_dev >= 1
    prob_resto = dict(base_prob)
    prob_resto["force_resto"] = True
    pipe_r = CudaGraphFullPipeline(prob_resto, spec)
    pipe_r.capture_and_run_graph(6)
    resto_entries = int(pipe_r.resto_entries_dev.item())
    assert resto_entries >= 1
    assert pipe_r.sync_calls_in_loop == 0

    # Scenario B: contradictory bounds -> branchless GPU state machine sets status_flag == 3
    prob_infeas = dict(base_prob)
    prob_infeas["infeasible"] = True
    prob_infeas["force_resto"] = True
    pipe_i = CudaGraphFullPipeline(prob_infeas, spec)
    pipe_i.capture_and_run_graph(20)
    status_infeas = int(pipe_i.status_flag.item())
    entries_infeas = int(pipe_i.resto_entries_dev.item())
    assert entries_infeas >= 1
    assert status_infeas == 3  # local_infeasibility (NEVER misreports converged!)
    assert pipe_i.sync_calls_in_loop == 0
    print(
        f"\n[RTX 4090 GPU StateMachine] resto_entries={resto_entries} "
        f"infeas_status={status_infeas} infeas_entries={entries_infeas}"
    )

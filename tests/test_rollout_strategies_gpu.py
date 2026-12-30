"""Live RTX 4090 GPU tests for all 5 ``ForwardRollout`` / primal recovery strategies."""

from __future__ import annotations

import math

import pytest
import torch
from kCuteDSL.contracts import ViolationError
from tests.torch_backend import TensorHandle, TorchCudaBlockLinalgBackend, unwrap_tensor

from moto_cutedsl.rollout import (
    NonlinearClosedLoopRollout,
    NonlinearOpenLoopRollout,
    PlainLinearRollout,
    ProjectedLinearRollout,
    SimultaneousStepRollout,
)


def test_rollout_compatibility_matrix_fail_closed() -> None:
    sim = SimultaneousStepRollout()
    plain = PlainLinearRollout()
    proj = ProjectedLinearRollout()
    open_nl = NonlinearOpenLoopRollout()
    closed_nl = NonlinearClosedLoopRollout()

    for s in (sim, plain, proj):
        for bp in ("riccati", "block_cyclic"):
            for dyn in ("explicit", "implicit"):
                s.validate_compatibility(backward_pass_kind=bp, dynamics_kind=dyn)

    open_nl.validate_compatibility(backward_pass_kind="riccati", dynamics_kind="explicit")
    open_nl.validate_compatibility(backward_pass_kind="block_cyclic", dynamics_kind="explicit")
    closed_nl.validate_compatibility(backward_pass_kind="riccati", dynamics_kind="explicit")

    # Forbidden pairs MUST raise ViolationError (zero silent fallback)
    with pytest.raises(ViolationError):
        closed_nl.validate_compatibility(
            backward_pass_kind="block_cyclic", dynamics_kind="explicit"
        )
    with pytest.raises(ViolationError):
        open_nl.validate_compatibility(backward_pass_kind="riccati", dynamics_kind="implicit")
    with pytest.raises(ViolationError):
        open_nl.validate_compatibility(backward_pass_kind="block_cyclic", dynamics_kind="implicit")
    with pytest.raises(ViolationError):
        closed_nl.validate_compatibility(backward_pass_kind="riccati", dynamics_kind="implicit")
    with pytest.raises(ViolationError):
        closed_nl.validate_compatibility(
            backward_pass_kind="block_cyclic", dynamics_kind="implicit"
        )


@pytest.mark.cuda
def test_projected_linear_rollout_null_space_orthogonality_rtx4090() -> None:
    """Verify Hippo ``ProjectedLinearRollout`` performs exact null-space projection."""
    assert torch.cuda.is_available()
    torch.manual_seed(7)
    device = torch.device("cuda")
    b, ne, ny = 4, 12, 28

    # Full row-rank linearized equality constraint matrix A_eq and defect residual r_eq
    A_eq = torch.randn((b, ne, ny), dtype=torch.float64, device=device)
    r_eq = torch.randn((b, ne), dtype=torch.float64, device=device) * 0.5
    # Arbitrary perturbed trial step violating A_eq dy_raw + r_eq = 0
    dy_raw = torch.randn((b, ny), dtype=torch.float64, device=device)

    raw_res = float((torch.bmm(A_eq, dy_raw.unsqueeze(-1)).squeeze(-1) + r_eq).abs().max().item())
    assert raw_res > 1.0

    bk = TorchCudaBlockLinalgBackend()
    proj = ProjectedLinearRollout(backend=bk)
    dy_proj = unwrap_tensor(
        proj.project_null_space(
            dy_raw=TensorHandle(dy_raw),
            A_eq=TensorHandle(A_eq),
            res_eq=TensorHandle(r_eq),
        )
    )

    # 1. Exact feasibility: ||A_eq dy_proj + r_eq||_inf < 1e-10
    proj_res = float((torch.bmm(A_eq, dy_proj.unsqueeze(-1)).squeeze(-1) + r_eq).abs().max().item())

    # 2. Exact null-space orthogonality: correction delta = dy_proj - dy_raw lies in row(A_eq),
    #    so P_N @ delta = 0 (orthogonal to the null space of A_eq).
    delta = dy_proj - dy_raw
    gram = torch.bmm(A_eq, A_eq.transpose(-1, -2))
    pinv_delta = torch.bmm(
        A_eq.transpose(-1, -2),
        torch.linalg.solve(gram, torch.bmm(A_eq, delta.unsqueeze(-1))),
    ).squeeze(-1)
    null_component = float((delta - pinv_delta).abs().max().item())

    # 3. Also verify Simultaneous and PlainLinear execute cleanly on GPU
    x = torch.zeros((b, 5, 4), dtype=torch.float64, device=device)
    u = torch.zeros((b, 4, 2), dtype=torch.float64, device=device)
    dx = torch.randn_like(x) * 0.1
    du = torch.randn_like(u) * 0.1
    x_sim, u_sim = SimultaneousStepRollout().recover(x=x, u=u, dx=dx, du=du, alpha=1.0)
    assert torch.allclose(x_sim, x + dx)
    assert torch.allclose(u_sim, u + du)

    dt = 0.1
    A_s = torch.eye(4, dtype=torch.float64, device=device).view(1, 1, 4, 4).expand(b, 4, -1, -1)
    B_s = (
        torch.tensor(
            [[0.0, 0.0], [0.0, 0.0], [dt, 0.0], [0.0, dt]],
            dtype=torch.float64,
            device=device,
        )
        .view(1, 1, 4, 2)
        .expand(b, 4, -1, -1)
    )
    x_lin, _u_lin = PlainLinearRollout().recover(x=x, u=u, dx=dx, du=du, alpha=1.0, A=A_s, B=B_s)
    assert tuple(x_lin.shape) == tuple(x.shape)

    print(
        f"\n[RTX 4090 Null-Space Projection] "
        f"raw_res={raw_res:.3e} -> proj_res={proj_res:.3e} "
        f"null_orthogonality_err={null_component:.3e}"
    )
    assert proj_res < 1e-10
    assert null_component < 1e-10


@pytest.mark.cuda
def test_nonlinear_open_vs_closed_loop_pendulum_rtx4090() -> None:
    """Compare open-loop vs iLQR closed-loop rollout on a nonlinear damped pendulum."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    b, horizon, nx, nu = 4, 20, 2, 1
    dt = 0.08
    g_over_l = 9.81
    damp = 0.3

    def pendulum_step(x_t: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        theta = x_t[:, 0]
        omega = x_t[:, 1]
        torque = u_t[:, 0]
        omega_next = omega + dt * (-g_over_l * torch.sin(theta) - damp * omega + torque)
        theta_next = theta + dt * omega_next
        return torch.stack([theta_next, omega_next], dim=-1)

    x = torch.zeros((b, horizon + 1, nx), dtype=torch.float64, device=device)
    x[:, 0, 0] = math.pi - 0.15
    u = torch.zeros((b, horizon, nu), dtype=torch.float64, device=device)
    for t in range(horizon):
        x[:, t + 1] = pendulum_step(x[:, t], u[:, t])

    K = torch.zeros((b, horizon, nu, nx), dtype=torch.float64, device=device)
    k = torch.zeros((b, horizon, nu), dtype=torch.float64, device=device)
    K[:, :, 0, 0] = -12.0
    K[:, :, 0, 1] = -4.0
    k[:, :, 0] = 0.5

    x_perturbed = x.clone()
    x_perturbed[:, 0, 0] = x[:, 0, 0] + 0.08
    dx_dummy = torch.zeros_like(x_perturbed)
    du_dummy = k.clone()

    x_ol, u_ol = NonlinearOpenLoopRollout().recover(
        x=x_perturbed, u=u, dx=dx_dummy, du=du_dummy, alpha=1.0, dynamics_fn=pendulum_step
    )
    x_cl, u_cl = NonlinearClosedLoopRollout().recover(
        x=x_perturbed,
        u=u,
        dx=dx_dummy,
        du=du_dummy,
        alpha=1.0,
        gains_K=K,
        gains_k=k,
        dynamics_fn=pendulum_step,
    )

    err_ol = float((x_ol[:, -1] - x[:, -1]).norm(dim=-1).mean().item())
    err_cl = float((x_cl[:, -1] - x[:, -1]).norm(dim=-1).mean().item())
    ol_defect = max(
        float((x_ol[:, t + 1] - pendulum_step(x_ol[:, t], u_ol[:, t])).abs().max().item())
        for t in range(horizon)
    )
    cl_defect = max(
        float((x_cl[:, t + 1] - pendulum_step(x_cl[:, t], u_cl[:, t])).abs().max().item())
        for t in range(horizon)
    )

    print(
        f"\n[RTX 4090 Nonlinear Pendulum Rollout] "
        f"ol_defect={ol_defect:.2e} cl_defect={cl_defect:.2e} "
        f"final_err=(open_loop:{err_ol:.3f}, closed_loop:{err_cl:.3f})"
    )

    assert ol_defect < 1e-12
    assert cl_defect < 1e-12
    assert err_cl < err_ol

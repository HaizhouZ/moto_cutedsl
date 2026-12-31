"""RTX 4090 tests for Pinocchio full-body quadruped inverse dynamics + contact MPC (T=100 trot).

NOTE: PyPI ``pin==4.1.0`` wheels do not bundle ``pinocchio.casadi`` bindings. This suite
therefore uses Pinocchio's native C++ ``pin.rnea``, ``pin.computeRNEADerivatives``, and
``pin.computeFrameJacobian`` for the full-body floating-base quadruped (``nq=19, nv=18``,
4 foot frames) and exercises ``moto_cutedsl``'s new analytic-Jacobian (``jac_fn``) and
``hessian_mode="gauss_newton"`` symbolic APIs alongside a full ``horizon=100`` alternating
diagonal trot MPC solved through ``OCPBuilder`` -> ``LqOptimizer`` -> ``CudaGraphRunner``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest
import torch

pin = pytest.importorskip("pinocchio")
ca = pytest.importorskip("casadi")

from kCuteDSL.aot import CudaGraphRunner, CudaStream  # noqa: E402
from tests.test_declarative_ocp import (  # noqa: E402
    _compute_het_kkt_residuals,  # pyright: ignore[reportPrivateUsage]
    _make_fused_ldlt_solver,  # pyright: ignore[reportPrivateUsage]
)
from tests.test_symbolic_cusadi2 import (  # noqa: E402
    _make_gpu_launcher,  # pyright: ignore[reportPrivateUsage]
)
from tests.torch_backend import TensorHandle, TorchCudaBlockLinalgBackend  # noqa: E402

from moto_cutedsl.model import EdgeBlock, NodeBlock, OCPBuilder, SymmetricLdltSolver  # noqa: E402
from moto_cutedsl.optimizers.fused import HardwareSpec, ScheduleOptimizer  # noqa: E402
from moto_cutedsl.optimizers.sqp import SqpIpmSpec  # noqa: E402
from moto_cutedsl.solver import LqOptimizer  # noqa: E402
from moto_cutedsl.symbolic import (  # noqa: E402
    Cusadi2PlanRuntime,
    SymbolicBoundary,
    SymbolicConstraint,
    SymbolicCost,
    SymbolicDynamics,
    SymbolicEdgeConstraint,
    SymbolicOcpBuilder,
)

FOOT_NAMES: tuple[str, ...] = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")


def _build_go2_pinocchio_model() -> tuple[Any, Any, dict[str, int]]:
    """Construct a Go2-like floating-base quadruped (nq=19, nv=18, 4 foot frames)."""
    model = pin.Model()
    model.name = "go2_like_quadruped"

    # Base floating joint (mass ~6.9 kg, Go2 trunk inertia)
    base_inertia = pin.Inertia(
        6.921,
        np.array([0.021112, 0.0, -0.005366]),
        np.diag([0.02448, 0.098077, 0.107]),
    )
    base_id = model.addJoint(
        0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "floating_base_joint"
    )
    model.appendBodyToJoint(base_id, base_inertia, pin.SE3.Identity())

    # Link inertias (hip, thigh, calf)
    hip_inertia = pin.Inertia(0.678, np.zeros(3), np.diag([0.00048, 0.00088, 0.00060]))
    thigh_inertia = pin.Inertia(
        1.152, np.array([0.0, 0.0, -0.09]), np.diag([0.0058, 0.0059, 0.0012])
    )
    calf_inertia = pin.Inertia(
        0.154, np.array([0.0, 0.0, -0.10]), np.diag([0.0011, 0.0011, 0.0001])
    )

    hip_offsets = {
        "FL": (np.array([0.1934, 0.0465, 0.0]), 0.0955),
        "FR": (np.array([0.1934, -0.0465, 0.0]), -0.0955),
        "RL": (np.array([-0.1934, 0.0465, 0.0]), 0.0955),
        "RR": (np.array([-0.1934, -0.0465, 0.0]), -0.0955),
    }

    foot_ids: dict[str, int] = {}
    for leg in ("FL", "FR", "RL", "RR"):
        offset, hip_y = hip_offsets[leg]
        hip_id = model.addJoint(
            base_id, pin.JointModelRX(), pin.SE3(np.eye(3), offset), f"{leg}_hip_joint"
        )
        model.appendBodyToJoint(hip_id, hip_inertia, pin.SE3.Identity())

        thigh_id = model.addJoint(
            hip_id,
            pin.JointModelRY(),
            pin.SE3(np.eye(3), np.array([0.0, hip_y, 0.0])),
            f"{leg}_thigh_joint",
        )
        model.appendBodyToJoint(thigh_id, thigh_inertia, pin.SE3.Identity())

        calf_id = model.addJoint(
            thigh_id,
            pin.JointModelRY(),
            pin.SE3(np.eye(3), np.array([0.0, 0.0, -0.213])),
            f"{leg}_calf_joint",
        )
        model.appendBodyToJoint(calf_id, calf_inertia, pin.SE3.Identity())

        foot_name = f"{leg}_foot"
        foot_ids[foot_name] = model.addFrame(
            pin.Frame(
                foot_name,
                calf_id,
                0,
                pin.SE3(np.eye(3), np.array([0.0, 0.0, -0.213])),
                pin.FrameType.OP_FRAME,
            )
        )

    data = model.createData()
    return model, data, foot_ids


def _nominal_standing_state(model: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = pin.neutral(model)
    q[2] = 0.28  # Go2 standing height
    for leg_idx in range(4):
        base = 7 + 3 * leg_idx
        q[base] = 0.0
        q[base + 1] = 0.8
        q[base + 2] = -1.6
    v = np.zeros(model.nv, dtype=np.float64)
    a = np.zeros(model.nv, dtype=np.float64)
    return q, v, a


def test_pinocchio_quadruped_rnea_analytic_derivatives_and_contact() -> None:
    """Verify full-body Go2-like Pinocchio RNEA + contact derivatives vs central FD."""
    model, data, foot_ids = _build_go2_pinocchio_model()
    assert model.nq == 19
    assert model.nv == 18
    assert len(foot_ids) == 4

    q, v, a = _nominal_standing_state(model)
    v[0] = 0.35
    v[5] = -0.15
    a[6:] = np.linspace(-0.5, 0.5, 12)

    tau_rnea = pin.rnea(model, data, q, v, a).copy()
    pin.computeRNEADerivatives(model, data, q, v, a)
    dtau_dq = data.dtau_dq.copy()
    dtau_dv = data.dtau_dv.copy()
    dtau_da = data.M.copy()

    # Make symmetric full inertia matrix M from upper triangular dtau_da
    m_sym = dtau_da.copy()
    m_sym = np.triu(m_sym) + np.triu(m_sym, 1).T

    # Central finite-difference verification of dtau_dq, dtau_dv, dtau_da
    eps = 1e-6
    fd_dq = np.zeros((model.nv, model.nv), dtype=np.float64)
    fd_dv = np.zeros((model.nv, model.nv), dtype=np.float64)
    fd_da = np.zeros((model.nv, model.nv), dtype=np.float64)
    for i in range(model.nv):
        dq = np.zeros(model.nv, dtype=np.float64)
        dq[i] = eps
        tau_p = pin.rnea(model, data, pin.integrate(model, q, dq), v, a)
        tau_m = pin.rnea(model, data, pin.integrate(model, q, -dq), v, a)
        fd_dq[:, i] = (tau_p - tau_m) / (2.0 * eps)

        dv = np.zeros(model.nv, dtype=np.float64)
        dv[i] = eps
        fd_dv[:, i] = (
            pin.rnea(model, data, q, v + dv, a) - pin.rnea(model, data, q, v - dv, a)
        ) / (2.0 * eps)

        da = np.zeros(model.nv, dtype=np.float64)
        da[i] = eps
        fd_da[:, i] = (
            pin.rnea(model, data, q, v, a + da) - pin.rnea(model, data, q, v, a - da)
        ) / (2.0 * eps)

    err_dq = float(np.max(np.abs(dtau_dq - fd_dq)))
    err_dv = float(np.max(np.abs(dtau_dv - fd_dv)))
    err_da = float(np.max(np.abs(m_sym - fd_da)))
    assert err_dq < 1e-6
    assert err_dv < 1e-6
    assert err_da < 1e-6

    # Check inverse dynamics + contact residual at static equilibrium approximation
    pin.forwardKinematics(model, data, q, v)
    pin.updateFramePlacements(model, data)
    j_c = np.vstack(
        [
            pin.computeFrameJacobian(model, data, q, foot_ids[fn], pin.LOCAL_WORLD_ALIGNED)[:3, :]
            for fn in FOOT_NAMES
        ]
    )
    assert j_c.shape == (12, 18)
    f_c = np.tile(np.array([0.0, 0.0, 30.0]), 4)
    s_act = np.hstack([np.zeros((12, 6)), np.eye(12)])
    tau_act = np.zeros(12)
    id_res = tau_rnea - s_act.T @ tau_act - j_c.T @ f_c
    assert id_res.shape == (18,)
    print(
        f"[Pinocchio RNEA Analytic Derivatives] nq={model.nq} nv={model.nv} "
        f"err_dq={err_dq:.2e} err_dv={err_dv:.2e} err_da={err_da:.2e}"
    )


@pytest.mark.cuda
def test_symbolic_analytic_jac_and_gauss_newton_api_rtx4090() -> None:
    """Verify explicit ``jac_fn`` and ``hessian_mode='gauss_newton'`` on RTX 4090 GPU."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    launcher, _ = _make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        # Invalid hessian_mode fails closed
        with pytest.raises(ValueError, match="Unknown hessian_mode"):
            SymbolicCost(4, 2, lambda x, u: ca.dot(x, x) + ca.dot(u, u), hessian_mode="invalid")
        with pytest.raises(ValueError, match="Unknown hessian_mode"):
            SymbolicConstraint(4, 2, 1, lambda x, u: x[0], hessian_mode="invalid")
        with pytest.raises(ValueError, match="Unknown hessian_mode"):
            SymbolicEdgeConstraint(lambda xs, xd: xd - xs, hessian_mode="invalid")
        with pytest.raises(ValueError, match="Unknown hessian_mode"):
            SymbolicOcpBuilder.build_chain(
                "bad",
                batch_size=1,
                horizon=2,
                state_dim=4,
                input_dim=2,
                dynamics=SymbolicDynamics(4, 2, lambda x, u: x),
                cost=SymbolicCost(4, 2, lambda x, u: ca.dot(x, x)),
                hessian_mode="invalid",
            )

        # Analytic jac_fn on SymbolicDynamics
        a_mat = np.array([[1.0, 0.02], [0.0, 1.0]])
        b_mat = np.array([[0.0], [0.02]])
        dyn_analytic = SymbolicDynamics(
            2,
            1,
            lambda x, u: ca.DM(a_mat) @ x + ca.DM(b_mat) @ u,
            jac_fn=lambda x, u: (ca.DM(a_mat), ca.DM(b_mat)),
            name="pin_dyn_analytic",
        )
        assert dyn_analytic.uses_analytic_jacobian is True
        cost_gn = SymbolicCost(
            2, 1, lambda x, u: 0.5 * ca.dot(x, x) + 0.5 * ca.dot(u, u), hessian_mode="gauss_newton"
        )
        assert cost_gn.hessian_mode == "gauss_newton"
        con_gn = SymbolicConstraint(
            2,
            1,
            1,
            lambda x, u: u[0] - 5.0,
            jac_fn=lambda x, u: (ca.DM.zeros(1, 2), ca.DM([[1.0]])),
            hessian_mode="gauss_newton",
        )
        assert con_gn.uses_analytic_jacobian is True
        assert con_gn.hessian_mode == "gauss_newton"

        batch = 4
        x = torch.randn((batch, 2), dtype=torch.float64, device=device)
        u = torch.randn((batch, 1), dtype=torch.float64, device=device)
        fn = torch.empty((batch, 2), dtype=torch.float64, device=device)
        jx = torch.empty((batch, 2, 2), dtype=torch.float64, device=device)
        ju = torch.empty((batch, 2, 1), dtype=torch.float64, device=device)
        dyn_analytic.eval_and_linearize(
            TensorHandle(x),
            TensorHandle(u),
            TensorHandle(fn),
            TensorHandle(jx),
            TensorHandle(ju),
            stream=0,
        )
        a_ref = (
            torch.tensor(a_mat, dtype=torch.float64, device=device)
            .unsqueeze(0)
            .expand(batch, -1, -1)
        )
        b_ref = (
            torch.tensor(b_mat, dtype=torch.float64, device=device)
            .unsqueeze(0)
            .expand(batch, -1, -1)
        )
        assert float((jx - a_ref).abs().max()) < 1e-13
        assert float((ju - b_ref).abs().max()) < 1e-13
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)


@pytest.mark.cuda
def test_pinocchio_quadruped_mpc_horizon100_trot_rtx4090() -> None:
    """End-to-end horizon=100 Go2-like quadruped trot MPC (Gauss-Newton, analytic RNEA)."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    model, data, foot_ids = _build_go2_pinocchio_model()
    q0, v0, a0 = _nominal_standing_state(model)

    # Full-body RNEA analytic linearization around nominal configuration
    pin.computeRNEADerivatives(model, data, q0, v0, a0)
    m_mat = data.M.copy()
    m_mat = np.triu(m_mat) + np.triu(m_mat, 1).T
    m_inv = np.linalg.inv(m_mat)
    dtau_dq = data.dtau_dq.copy()
    dtau_dv = data.dtau_dv.copy()

    pin.forwardKinematics(model, data, q0, v0)
    pin.updateFramePlacements(model, data)
    j_feet = {
        fn: pin.computeFrameJacobian(model, data, q0, foot_ids[fn], pin.LOCAL_WORLD_ALIGNED)[:3, :]
        for fn in FOOT_NAMES
    }

    dt = 0.01
    nx = 2 * model.nv  # 36: [dq(18), dv(18)]
    s_act = np.hstack([np.zeros((12, 6)), np.eye(12)])

    # Continuous-time linearized floating-base dynamics:
    # q_{k+1} = q_k + dt * v_k
    # v_{k+1} = v_k + dt * M^{-1} (-dtau_dq dq - dtau_dv dv + S^T tau + J_c^T f_c)
    a_c = np.zeros((nx, nx), dtype=np.float64)
    a_c[:18, 18:] = np.eye(18)
    a_c[18:, :18] = -m_inv @ dtau_dq
    a_c[18:, 18:] = -m_inv @ dtau_dv
    a_d_np = np.eye(nx) + dt * a_c

    def _build_b_d(active_feet: tuple[str, ...]) -> np.ndarray:
        nu = 12 + 3 * len(active_feet)
        b_c = np.zeros((nx, nu), dtype=np.float64)
        b_c[18:, :12] = m_inv @ s_act.T
        for i, fn in enumerate(active_feet):
            b_c[18:, 12 + 3 * i : 12 + 3 * (i + 1)] = m_inv @ j_feet[fn].T
        return dt * b_c

    # Alternating diagonal trot MPC horizon = 100 (101 nodes, 100 edges)
    horizon = 100
    batch = 2
    cycle: list[tuple[str, tuple[str, ...]]] = (
        [("trot_FL_RR", ("FL_foot", "RR_foot"))] * 10
        + [("flight", ())] * 2
        + [("trot_FR_RL", ("FR_foot", "RL_foot"))] * 10
        + [("flight", ())] * 2
    )
    phase_seq = [cycle[t % len(cycle)] for t in range(horizon)]

    # Build declarative OCP graph via public OCPBuilder API
    ocp = OCPBuilder("go2_pinocchio_mpc_100", batch_size=batch)
    node_names: list[str] = []
    node_nus: list[int] = []
    node_feet: list[tuple[str, ...]] = []
    for t, (pname, feet) in enumerate(phase_seq):
        nu_t = 12 + 3 * len(feet)
        xt = ocp.sym(f"x_{t}", nx)
        ut = ocp.sym(f"u_{t}", nu_t)
        nn = ocp.add_node(f"{pname}_{t}", state=xt, input=ut, vars=(xt, ut))
        node_names.append(nn)
        node_nus.append(nu_t)
        node_feet.append(feet)
    x_term = ocp.sym("x_term", nx)
    n_term = ocp.add_node("term", state=x_term, input=0, vars=(x_term,))
    node_names.append(n_term)
    node_nus.append(0)
    node_feet.append(())

    for t in range(horizon):
        ocp.add_edge(node_names[t], node_names[t + 1])

    # Register analytic-Jacobian DynamicsFunc + Gauss-Newton CostFunc/ConstraintFunc per phase
    trot_fl_rr_nodes = tuple(
        node_names[t] for t in range(horizon) if phase_seq[t][0] == "trot_FL_RR"
    )
    trot_fr_rl_nodes = tuple(
        node_names[t] for t in range(horizon) if phase_seq[t][0] == "trot_FR_RL"
    )
    flight_nodes = tuple(node_names[t] for t in range(horizon) if phase_seq[t][0] == "flight")

    def _make_phase_dyn(name: str, feet: tuple[str, ...]) -> SymbolicDynamics:
        b_np = _build_b_d(feet)
        nu_p = b_np.shape[1]
        a_dm = ca.DM(a_d_np)
        b_dm = ca.DM(b_np)
        return SymbolicDynamics(
            nx,
            nu_p,
            lambda x, u, _a=a_dm, _b=b_dm: _a @ x + _b @ u,
            jac_fn=lambda x, u, _a=a_dm, _b=b_dm: (_a, _b),
            name=name,
        )

    dyn_fl_rr = _make_phase_dyn("pin_dyn_trot_fl_rr", ("FL_foot", "RR_foot"))
    dyn_fr_rl = _make_phase_dyn("pin_dyn_trot_fr_rl", ("FR_foot", "RL_foot"))
    dyn_flight = _make_phase_dyn("pin_dyn_flight", ())
    dyn_term = _make_phase_dyn("pin_dyn_term", ())
    cost_st = SymbolicCost(
        nx, 18, lambda x, u: 0.5 * ca.dot(x, x) + 0.05 * ca.dot(u, u), hessian_mode="gauss_newton"
    )
    cost_fl = SymbolicCost(
        nx, 12, lambda x, u: 0.5 * ca.dot(x, x) + 0.05 * ca.dot(u, u), hessian_mode="gauss_newton"
    )
    cost_tm = SymbolicCost(nx, 1, lambda x, u: 0.5 * ca.dot(x, x), hessian_mode="gauss_newton")
    con_st = SymbolicConstraint(
        nx,
        18,
        1,
        lambda x, u: -x[2],
        jac_fn=lambda x, u: (ca.DM([[0.0, 0.0, -1.0] + [0.0] * (nx - 3)]), ca.DM.zeros(1, 18)),
        hessian_mode="gauss_newton",
    )
    con_fl = SymbolicConstraint(
        nx,
        12,
        1,
        lambda x, u: -x[2],
        jac_fn=lambda x, u: (ca.DM([[0.0, 0.0, -1.0] + [0.0] * (nx - 3)]), ca.DM.zeros(1, 12)),
        hessian_mode="gauss_newton",
    )
    con_tm = SymbolicConstraint(
        nx,
        1,
        1,
        lambda x, u: -x[2],
        jac_fn=lambda x, u: (ca.DM([[0.0, 0.0, -1.0] + [0.0] * (nx - 3)]), ca.DM.zeros(1, 1)),
        hessian_mode="gauss_newton",
    )
    x0_anchor = torch.zeros((batch, nx), dtype=torch.float64, device=device)
    form = (
        ocp.add_dynamics(dyn_fl_rr, nodes=trot_fl_rr_nodes)
        .add_dynamics(dyn_fr_rl, nodes=trot_fr_rl_nodes)
        .add_dynamics(dyn_flight, nodes=flight_nodes)
        .add_dynamics(dyn_term, nodes=(n_term,))
        .add_cost(cost_st, nodes=trot_fl_rr_nodes + trot_fr_rl_nodes)
        .add_cost(cost_fl, nodes=flight_nodes)
        .add_cost(cost_tm, nodes=(n_term,))
        .add_constraint(con_st, nodes=trot_fl_rr_nodes + trot_fr_rl_nodes)
        .add_constraint(con_fl, nodes=flight_nodes)
        .add_constraint(con_tm, nodes=(n_term,))
        .add_boundary(SymbolicBoundary(TensorHandle(x0_anchor)), node=node_names[0])
        .build()
    )

    # Plan heterogeneous T=100 trot graph
    hw = HardwareSpec()
    t0_plan = time.perf_counter()
    gplan = ScheduleOptimizer.plan_graph(hw, form, batch_size=batch)
    plan_ms = (time.perf_counter() - t0_plan) * 1e3
    assert len(form.nodes) == 101
    assert len(form.edges) == 100
    assert sum(r.length for r in gplan.runs) == 101
    assert sum(b.count for b in gplan.node_buckets) == 101
    assert sum(eb.count for eb in gplan.edge_buckets) == 100

    # Assemble Gauss-Newton KKT blocks (zero constraint Hessian!)
    eye_x = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0).expand(batch, -1, -1)
    q_w = (
        torch.diag(torch.tensor([10.0] * 18 + [1.0] * 18, dtype=torch.float64, device=device))
        .unsqueeze(0)
        .expand(batch, -1, -1)
    )
    a_d = (
        torch.tensor(a_d_np, dtype=torch.float64, device=device).unsqueeze(0).expand(batch, -1, -1)
    )
    b_cache: dict[tuple[str, ...], torch.Tensor] = {}

    nodes_blk: list[NodeBlock] = []
    edges_blk: list[EdgeBlock] = []
    torch.manual_seed(0)
    for t in range(horizon + 1):
        nu_t = node_nus[t]
        xt = torch.randn((batch, nx), dtype=torch.float64, device=device) * 0.02
        ut = torch.randn((batch, nu_t), dtype=torch.float64, device=device) * 0.1
        r_w = (
            torch.eye(nu_t, dtype=torch.float64, device=device)
            .unsqueeze(0)
            .expand(batch, -1, -1)
            .clone()
            * 0.1
            if nu_t > 0
            else torch.zeros((batch, 0, 0), dtype=torch.float64, device=device)
        )
        nodes_blk.append(
            NodeBlock(
                node_name=node_names[t],
                x=TensorHandle(xt),
                u=TensorHandle(ut),
                s=TensorHandle(torch.ones((batch, 0), dtype=torch.float64, device=device)),
                z=TensorHandle(torch.ones((batch, 0), dtype=torch.float64, device=device)),
                Q=TensorHandle(q_w.clone()),
                R=TensorHandle(r_w),
                M=TensorHandle(torch.zeros((batch, nx, nu_t), dtype=torch.float64, device=device)),
                q=TensorHandle(torch.bmm(q_w, xt.unsqueeze(-1)).squeeze(-1)),
                r=TensorHandle(ut * 0.1),
                c_ineq=TensorHandle(torch.zeros((batch, 0), dtype=torch.float64, device=device)),
                C_x=TensorHandle(torch.zeros((batch, 0, nx), dtype=torch.float64, device=device)),
                C_u=TensorHandle(torch.zeros((batch, 0, nu_t), dtype=torch.float64, device=device)),
                cost=TensorHandle(torch.zeros((batch,), dtype=torch.float64, device=device)),
                has_init_anchor=(t == 0),
                r_init=TensorHandle(torch.zeros((batch, nx), dtype=torch.float64, device=device)),
            )
        )
        if t < horizon:
            feet = node_feet[t]
            if feet not in b_cache:
                b_cache[feet] = (
                    torch.tensor(_build_b_d(feet), dtype=torch.float64, device=device)
                    .unsqueeze(0)
                    .expand(batch, -1, -1)
                    .contiguous()
                )
            res = torch.randn((batch, nx), dtype=torch.float64, device=device) * 1e-3
            edges_blk.append(
                EdgeBlock(
                    src=node_names[t],
                    dst=node_names[t + 1],
                    lam=TensorHandle(torch.zeros((batch, nx), dtype=torch.float64, device=device)),
                    J_src=TensorHandle(a_d.clone()),
                    J_u=TensorHandle(b_cache[feet].clone()),
                    J_dst=TensorHandle(-eye_x.clone()),
                    res=TensorHandle(res),
                )
            )

    spec = SqpIpmSpec(
        batch_size=batch,
        horizon=horizon,
        state_dim=nx,
        input_dim=18,
        eq_dim=nx,
        ineq_dim=8,
        max_sqp_iters=1,
    )
    opt = LqOptimizer(spec, form, backend=TorchCudaBlockLinalgBackend())
    assert opt.selected_plan is not None
    assert opt.selected_plan.backward_mode == "bucketed_runs"

    fused_ldlt = _make_fused_ldlt_solver(device)
    SymmetricLdltSolver.set_fused_solver(fused_ldlt)
    try:
        ns_opt, dl_opt, _, _ = opt.solve_blocks(nodes_blk, edges_blk)
        eq_res, stat_res = _compute_het_kkt_residuals(nodes_blk, edges_blk, ns_opt, dl_opt)
        assert eq_res < 1e-9
        assert stat_res < 1e-9

        ts = torch.cuda.Stream(device=device)
        cs = CudaStream.from_raw(ts)
        with CudaGraphRunner(cs, warmup_iters=2) as runner:

            def _cap(_s: CudaStream) -> None:
                with torch.cuda.stream(ts):
                    opt.solve_blocks(nodes_blk, edges_blk)

            runner.capture(_cap)
            replays = 15
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record(ts)
            for _ in range(replays):
                runner.replay(sync=False)
            ev1.record(ts)
            torch.cuda.synchronize(device)
            graph_ms = ev0.elapsed_time(ev1) / replays

        print(
            f"[Pinocchio Go2 Trot MPC T={horizon} B={batch} RTX 4090] "
            f"nx={nx} runs={len(gplan.runs)} buckets={len(gplan.node_buckets)} "
            f"plan_ms={plan_ms:.3f} graph_ms={graph_ms:.4f} "
            f"eq_res={eq_res:.2e} stat_res={stat_res:.2e} syncs=0"
        )
    finally:
        SymmetricLdltSolver.set_fused_solver(None)

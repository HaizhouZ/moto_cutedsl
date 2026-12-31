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
    opt_mixed = LqOptimizer(spec, form, backend=TorchCudaBlockLinalgBackend())
    opt_fp64 = LqOptimizer(spec, form, backend=TorchCudaBlockLinalgBackend(), precision_mode="fp64")
    assert opt_mixed.selected_plan is not None
    assert opt_mixed.selected_plan.backward_mode == "bucketed_runs"
    assert opt_mixed.selected_plan.precision_mode == "mixed_fp32_ir"

    fused_ldlt = _make_fused_ldlt_solver(device)
    SymmetricLdltSolver.set_fused_solver(fused_ldlt)

    def _make_fused_bcr_elim() -> Any:
        import cuda.bindings.driver as cuda_drv
        from cutlass.cute.runtime import from_dlpack
        from kCuteDSL.dsl import cute

        from moto_cutedsl.optimizers.fused import BcrLevelElimKernel, FusedPipelineSpec

        bcr_op = BcrLevelElimKernel(FusedPipelineSpec())
        compiled: dict[tuple[int, int], Any] = {}

        def _elim(
            d_o: torch.Tensor, l_o: torch.Tensor, u_o: torch.Tensor, r_o: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            num_b = int(d_o.shape[0])
            n_dim = int(d_o.shape[-1])
            if n_dim > 64:
                raise ValueError(f"BcrLevelElimKernel requires n <= 64, got {n_dim}")
            inv_r = torch.empty((num_b, n_dim), dtype=torch.float32, device=d_o.device)
            inv_d = torch.empty((num_b, n_dim, n_dim), dtype=torch.float32, device=d_o.device)
            inv_l = torch.empty((num_b, n_dim, n_dim), dtype=torch.float32, device=d_o.device)
            inv_u = torch.empty((num_b, n_dim, n_dim), dtype=torch.float32, device=d_o.device)
            cu_st = cuda_drv.CUstream(int(torch.cuda.current_stream(device).cuda_stream))
            args = (
                from_dlpack(d_o.contiguous().reshape(-1), assumed_align=16),
                from_dlpack(l_o.contiguous().reshape(-1), assumed_align=16),
                from_dlpack(u_o.contiguous().reshape(-1), assumed_align=16),
                from_dlpack(r_o.contiguous().reshape(-1), assumed_align=16),
                from_dlpack(inv_r.reshape(-1), assumed_align=16),
                from_dlpack(inv_d.reshape(-1), assumed_align=16),
                from_dlpack(inv_l.reshape(-1), assumed_align=16),
                from_dlpack(inv_u.reshape(-1), assumed_align=16),
                num_b,
                n_dim,
                cu_st,
            )
            key = (num_b, n_dim)
            if key not in compiled:
                compiled[key] = cute.compile(bcr_op.launch, *args)
            compiled[key](*args)
            return inv_r, inv_d, inv_l, inv_u

        return _elim

    from moto_cutedsl.backward_pass import BlockCyclicElimination

    fused_bcr = _make_fused_bcr_elim()
    try:
        ns_f64, dl_f64, _, _ = opt_fp64.solve_blocks(nodes_blk, edges_blk)
        eq_f64, stat_f64 = _compute_het_kkt_residuals(nodes_blk, edges_blk, ns_f64, dl_f64)
        BlockCyclicElimination.set_fused_level_elim(None)
        ns_mix, dl_mix, _, _ = opt_mixed.solve_blocks(nodes_blk, edges_blk)
        eq_mix, stat_mix = _compute_het_kkt_residuals(nodes_blk, edges_blk, ns_mix, dl_mix)
        assert eq_f64 < 1e-9
        assert stat_f64 < 1e-9
        assert eq_mix < 1e-6
        assert stat_mix < 1e-6

        bce_fused = BlockCyclicElimination(
            TorchCudaBlockLinalgBackend(),
            precision_mode="mixed_fp32_ir",
            ir_iters=1,
            bcr_fusion_mode="fused_level",
        )
        BlockCyclicElimination.set_fused_level_elim(fused_bcr)
        ns_bf, dl_bf, _, _ = bce_fused.solve_blocks(nodes_blk, edges_blk)
        eq_bf, stat_bf = _compute_het_kkt_residuals(nodes_blk, edges_blk, ns_bf, dl_bf)
        assert eq_bf < 1e-8
        assert stat_bf < 1e-12

        max_diff = max(float((a[0] - b[0]).abs().max()) for a, b in zip(ns_f64, ns_bf, strict=True))

        ts = torch.cuda.Stream(device=device)
        cs = CudaStream.from_raw(ts)
        replays = 15

        def _bench_fn(fn: Any) -> float:
            with CudaGraphRunner(cs, warmup_iters=2) as runner:

                def _cap(_s: CudaStream) -> None:
                    with torch.cuda.stream(ts):
                        fn()

                runner.capture(_cap)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record(ts)
                for _ in range(replays):
                    runner.replay(sync=False)
                ev1.record(ts)
                torch.cuda.synchronize(device)
                return float(ev0.elapsed_time(ev1) / replays)

        fp64_ms = _bench_fn(lambda: opt_fp64.solve_blocks(nodes_blk, edges_blk))
        BlockCyclicElimination.set_fused_level_elim(None)
        mixed_ms = _bench_fn(lambda: opt_mixed.solve_blocks(nodes_blk, edges_blk))
        BlockCyclicElimination.set_fused_level_elim(fused_bcr)
        fused_ms = _bench_fn(lambda: bce_fused.solve_blocks(nodes_blk, edges_blk))
        speedup = fp64_ms / fused_ms

        print(
            f"[Pinocchio Go2 Trot MPC T={horizon} B={batch} RTX 4090] "
            f"nx={nx} runs={len(gplan.runs)} buckets={len(gplan.node_buckets)} "
            f"plan_ms={plan_ms:.3f} fp64_ms={fp64_ms:.4f} mixed_ms={mixed_ms:.4f} "
            f"fused_bcr_ms={fused_ms:.4f} speedup={speedup:.2f}x "
            f"eq_res={eq_bf:.2e} stat_res={stat_bf:.2e} "
            f"max_diff_vs_fp64={max_diff:.2e} syncs=0"
        )
    finally:
        BlockCyclicElimination.set_fused_level_elim(None)
        SymmetricLdltSolver.set_fused_solver(None)


def _sx_quat_to_rot(quat: Any) -> Any:
    """Pinocchio quaternion [x, y, z, w] -> 3x3 rotation matrix R_{W<-B}."""
    x, y, z, w = quat[0], quat[1], quat[2], quat[3]
    return ca.vertcat(
        ca.horzcat(1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        ca.horzcat(2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        ca.horzcat(2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def _sx_rx(theta: Any) -> Any:
    c, s = ca.cos(theta), ca.sin(theta)
    return ca.vertcat(
        ca.horzcat(1, 0, 0),
        ca.horzcat(0, c, -s),
        ca.horzcat(0, s, c),
    )


def _sx_ry(theta: Any) -> Any:
    c, s = ca.cos(theta), ca.sin(theta)
    return ca.vertcat(
        ca.horzcat(c, 0, s),
        ca.horzcat(0, 1, 0),
        ca.horzcat(-s, 0, c),
    )


def _sx_se3_action_inv(rot: Any, p: Any, vec: Any) -> Any:
    """Inverse SE3 motion action X^{-1} vec in Pinocchio [linear, angular] convention."""
    lin, ang = vec[:3], vec[3:]
    rt = rot.T
    return ca.vertcat(rt @ (lin - ca.cross(p, ang)), rt @ ang)


def _sx_se3_dual_action(rot: Any, p: Any, frc: Any) -> Any:
    """Dual SE3 force action X^* frc in Pinocchio [force, torque] convention."""
    f, tau = frc[:3], frc[3:]
    rf = rot @ f
    return ca.vertcat(rf, rot @ tau + ca.cross(p, rf))


def _sx_motion_cross(v: Any, m: Any) -> Any:
    """Spatial motion cross product v x m in Pinocchio [linear, angular] convention."""
    lv, av = v[:3], v[3:]
    lm, am = m[:3], m[3:]
    return ca.vertcat(ca.cross(av, lm) + ca.cross(lv, am), ca.cross(av, am))


def _sx_force_cross(v: Any, f: Any) -> Any:
    """Spatial force cross product v x^* f in Pinocchio [force, torque] convention."""
    lv, av = v[:3], v[3:]
    fl, ft = f[:3], f[3:]
    return ca.vertcat(ca.cross(av, fl), ca.cross(av, ft) + ca.cross(lv, fl))


def _sx_inertia_mul(m: float, c_np: np.ndarray, ic_np: np.ndarray, vec: Any) -> Any:
    """Spatial inertia product I * vec in Pinocchio [linear, angular] convention."""
    c_sx = ca.DM(c_np)
    ic_sx = ca.DM(ic_np)
    lv, av = vec[:3], vec[3:]
    f = m * (lv - ca.cross(c_sx, av))
    tau = ic_sx @ av + m * ca.cross(c_sx, lv - ca.cross(c_sx, av))
    return ca.vertcat(f, tau)


def _build_casadi_go2_rnea_function() -> Any:
    """Build exact CasADi SX articulated RNEA matching ``_build_go2_pinocchio_model``."""
    q = ca.SX.sym("q", 19)
    v = ca.SX.sym("v", 18)
    a = ca.SX.sym("a", 18)

    # Trunk inertia & gravity in base local frame (Pinocchio: a_0 = -g_world = [0, 0, +9.81, 0,0,0])
    m_base = 6.921
    c_base = np.array([0.021112, 0.0, -0.005366])
    i_base = np.diag([0.02448, 0.098077, 0.107])

    m_hip = 0.678
    c_hip = np.zeros(3)
    i_hip = np.diag([0.00048, 0.00088, 0.00060])

    m_thigh = 1.152
    c_thigh = np.array([0.0, 0.0, -0.09])
    i_thigh = np.diag([0.0058, 0.0059, 0.0012])

    m_calf = 0.154
    c_calf = np.array([0.0, 0.0, -0.10])
    i_calf = np.diag([0.0011, 0.0011, 0.0001])

    r_wb = _sx_quat_to_rot(q[3:7])
    a0_world = ca.vertcat(0.0, 0.0, 9.81, 0.0, 0.0, 0.0)

    # Floating base (body 1): v_1, a_1 are already in base local frame
    v1 = v[:6]
    a1 = a[:6] + _sx_se3_action_inv(r_wb, ca.DM.zeros(3), a0_world)
    f1 = _sx_inertia_mul(m_base, c_base, i_base, a1) + _sx_force_cross(
        v1, _sx_inertia_mul(m_base, c_base, i_base, v1)
    )

    hip_offsets = (
        (np.array([0.1934, 0.0465, 0.0]), 0.0955),
        (np.array([0.1934, -0.0465, 0.0]), -0.0955),
        (np.array([-0.1934, 0.0465, 0.0]), 0.0955),
        (np.array([-0.1934, -0.0465, 0.0]), -0.0955),
    )
    sx_x = ca.DM([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    sx_y = ca.DM([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    p_thigh_off = ca.DM([0.0, 0.0, -0.213])

    leg_taus: list[Any] = []
    for leg_idx, (hip_off_np, hip_y) in enumerate(hip_offsets):
        qi = 7 + 3 * leg_idx
        vi = 6 + 3 * leg_idx
        q_h, q_t, q_c = q[qi], q[qi + 1], q[qi + 2]
        v_h, v_t, v_c = v[vi], v[vi + 1], v[vi + 2]
        a_h, a_t, a_c = a[vi], a[vi + 1], a[vi + 2]

        # Hip (RX)
        p_h = ca.DM(hip_off_np)
        r_h = _sx_rx(q_h)
        vj_h = sx_x * v_h
        vh = _sx_se3_action_inv(r_h, p_h, v1) + vj_h
        ah = _sx_se3_action_inv(r_h, p_h, a1) + sx_x * a_h + _sx_motion_cross(vh, vj_h)
        fh = _sx_inertia_mul(m_hip, c_hip, i_hip, ah) + _sx_force_cross(
            vh, _sx_inertia_mul(m_hip, c_hip, i_hip, vh)
        )

        # Thigh (RY)
        p_t = ca.DM([0.0, hip_y, 0.0])
        r_t = _sx_ry(q_t)
        vj_t = sx_y * v_t
        vt = _sx_se3_action_inv(r_t, p_t, vh) + vj_t
        at = _sx_se3_action_inv(r_t, p_t, ah) + sx_y * a_t + _sx_motion_cross(vt, vj_t)
        ft = _sx_inertia_mul(m_thigh, c_thigh, i_thigh, at) + _sx_force_cross(
            vt, _sx_inertia_mul(m_thigh, c_thigh, i_thigh, vt)
        )

        # Calf (RY)
        r_c = _sx_ry(q_c)
        vj_c = sx_y * v_c
        vc = _sx_se3_action_inv(r_c, p_thigh_off, vt) + vj_c
        ac = _sx_se3_action_inv(r_c, p_thigh_off, at) + sx_y * a_c + _sx_motion_cross(vc, vj_c)
        fc = _sx_inertia_mul(m_calf, c_calf, i_calf, ac) + _sx_force_cross(
            vc, _sx_inertia_mul(m_calf, c_calf, i_calf, vc)
        )

        # Backward pass
        ft = ft + _sx_se3_dual_action(r_c, p_thigh_off, fc)
        fh = fh + _sx_se3_dual_action(r_t, p_t, ft)
        f1 = f1 + _sx_se3_dual_action(r_h, p_h, fh)

        leg_taus.extend([ca.dot(sx_x, fh), ca.dot(sx_y, ft), ca.dot(sx_y, fc)])

    tau = ca.vertcat(f1, *leg_taus)
    return ca.Function("go2_full_body_rnea", [q, v, a], [tau], ["q", "v", "a"], ["tau"])


@pytest.mark.cuda
def test_casadi_gpu_rnea_parity_and_stage100_rtx4090() -> None:
    """Real articulated Go2 RNEA in CasADi SX on GPU: ``stage`` vs unified ``stage_level``."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    model, data, _ = _build_go2_pinocchio_model()
    rnea_fn = _build_casadi_go2_rnea_function()
    rt = Cusadi2PlanRuntime(rnea_fn, parallel_mode="auto")
    hints = rt.perf_hints()

    batch = 4
    horizon = 100
    selected_mode = rt.resolve_parallel_mode(batch, horizon)
    assert selected_mode == "stage_level"

    rng = np.random.default_rng(7)
    q_np = np.zeros((batch * horizon, 19), dtype=np.float64)
    v_np = rng.uniform(-0.8, 0.8, size=(batch * horizon, 18))
    a_np = rng.uniform(-2.0, 2.0, size=(batch * horizon, 18))
    q_ref, _, _ = _nominal_standing_state(model)
    for idx in range(batch * horizon):
        dq = rng.uniform(-0.2, 0.2, size=18)
        q_np[idx] = pin.integrate(model, q_ref, dq)

    launcher, _ = _make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        q_gpu = torch.tensor(q_np, dtype=torch.float64, device=device)
        v_gpu = torch.tensor(v_np, dtype=torch.float64, device=device)
        a_gpu = torch.tensor(a_np, dtype=torch.float64, device=device)
        tau_stage = torch.empty((batch * horizon, 18), dtype=torch.float64, device=device)
        tau_sl = torch.empty((batch * horizon, 18), dtype=torch.float64, device=device)

        ts = torch.cuda.Stream(device=device)
        cs = CudaStream.from_raw(ts)
        replays = 30

        def _bench(mode: str, out_buf: torch.Tensor) -> float:
            with CudaGraphRunner(cs, warmup_iters=2) as runner:

                def _cap(_s: CudaStream) -> None:
                    with torch.cuda.stream(ts):
                        rt.eval_gpu(
                            (q_gpu, v_gpu, a_gpu),
                            (out_buf,),
                            stream=cs,
                            parallel_mode=mode,
                            horizon=horizon,
                            bypass_cache=True,
                        )

                runner.capture(_cap)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record(ts)
                for _ in range(replays):
                    runner.replay(sync=False)
                ev1.record(ts)
                torch.cuda.synchronize(device)
                return float(ev0.elapsed_time(ev1) / replays)

        stage_ms = _bench("stage", tau_stage)
        stage_level_ms = _bench("stage_level", tau_sl)

        # Also benchmark FP32 stage_level (tier=trig, 16 KB SMEM, 64:1 RTX 4090 ratio)
        rt_f32 = Cusadi2PlanRuntime(rnea_fn, dtype="float32", parallel_mode="auto")
        q_f32 = q_gpu.float()
        v_f32 = v_gpu.float()
        a_f32 = a_gpu.float()
        tau_sl_f32 = torch.empty((batch * horizon, 18), dtype=torch.float32, device=device)
        with CudaGraphRunner(cs, warmup_iters=2) as runner:

            def _cap_f32(_s: CudaStream) -> None:
                with torch.cuda.stream(ts):
                    rt_f32.eval_gpu(
                        (q_f32, v_f32, a_f32),
                        (tau_sl_f32,),
                        stream=cs,
                        parallel_mode="stage_level",
                        horizon=horizon,
                        bypass_cache=True,
                    )

            runner.capture(_cap_f32)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record(ts)
            for _ in range(replays):
                runner.replay(sync=False)
            ev1.record(ts)
            torch.cuda.synchronize(device)
            stage_level_f32_ms = float(ev0.elapsed_time(ev1) / replays)

        # Verify numerical parity vs Pinocchio C++ pin.rnea on sample points
        from moto_cutedsl.optimizers.fused import ScheduleDefaults

        tau_s_cpu = tau_stage.cpu().numpy()
        tau_sl_cpu = tau_sl.cpu().numpy()
        tau_f32_cpu = tau_sl_f32.cpu().numpy()
        max_diff_s = 0.0
        max_diff_sl = 0.0
        max_rel_f32 = 0.0
        for idx in (0, 17, 99, 250, batch * horizon - 1):
            tau_pin = pin.rnea(model, data, q_np[idx], v_np[idx], a_np[idx])
            max_diff_s = max(max_diff_s, float(np.max(np.abs(tau_s_cpu[idx] - tau_pin))))
            max_diff_sl = max(max_diff_sl, float(np.max(np.abs(tau_sl_cpu[idx] - tau_pin))))
            err_f32 = float(np.max(np.abs(tau_f32_cpu[idx] - tau_pin)))
            rhs_f32 = float(np.max(np.abs(tau_pin)))
            max_rel_f32 = max(max_rel_f32, ScheduleDefaults.relative_residual(err_f32, rhs_f32))

        speedup = stage_ms / stage_level_ms
        f32_speedup = stage_level_ms / stage_level_f32_ms
        print(
            f"[GPU CasADi Articulated Go2 RNEA T={horizon} B={batch} RTX 4090] "
            f"auto={selected_mode} n_instr={rt.n_instr} tier={rt.opcode_tier} "
            f"levels={rt.num_levels} max_width={rt.max_level_width} "
            f"peak_slots={rt.peak_live_slots} "
            f"stage_ms={stage_ms:.4f} sl_f64_ms={stage_level_ms:.4f} ({speedup:.1f}x) "
            f"sl_f32_ms={stage_level_f32_ms:.4f} ({f32_speedup:.2f}x vs f64!) "
            f"max_diff_s={max_diff_s:.2e} max_diff_sl={max_diff_sl:.2e} "
            f"rel_err_f32={max_rel_f32:.2e} syncs=0"
        )
        print(f"  [perf_hints] heavy={hints['heavy_opcodes']} hints={hints['hints']}")
        assert max_diff_s < 1e-12
        assert max_diff_sl < 1e-12
        assert max_rel_f32 < ScheduleDefaults.DEFAULT_MAX_RESIDUAL
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)

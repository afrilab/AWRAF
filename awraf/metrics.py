"""
awraf/metrics.py
----------------
Pure-function metric calculations implementing the AWRAF paper equations.

Section III mapping
-------------------
compute_latency  → Eq. (6):  L_i,j = (D_up + D_down)/R_i,j + D_i/(C_j/α)
compute_energy   → Eq. (7):  E_i,j = P_tx * D_up/R_i,j  +  β * D_i
compute_security → Section III-C (security score, enhanced by FL and IRS)
compute_utility  → Eq. (1):  U_i,j = w_l·U_l + w_e·U_e + w_s·S - λ·(C^load/C^total)

Constants
---------
PROCESSING_BETA : β  [mJ/MB] — energy per MB of computation, Eq. (7)
PROC_EFFICIENCY : α  [dimensionless] — server processing efficiency, Eq. (6)
"""

from typing import Tuple

import numpy as np

from awraf.enums import ScenarioType
from awraf.models import EdgeServer, IoTDevice

# ── Paper constants ────────────────────────────────────────────────────────────
PROCESSING_BETA: float = 20.0   # β  [mJ/MB]  — energy coefficient, Eq. (7)
PROC_EFFICIENCY: float = 0.05   # α  [dimensionless] — server efficiency, Eq. (6)


# ── Eq. (6) latency ────────────────────────────────────────────────────────────

def compute_latency(device: IoTDevice, server: EdgeServer) -> Tuple[float, float]:
    """
    Eq. (6): L_i,j = (D_up,i + D_down,i) / R_i,j  +  D_i / (C_j / α)

    R_i,j is approximated from the THz link bandwidth (server.bandwidth [Mbps]),
    converted to MBps for consistent units with data sizes in MB.

    IRS gain modelled as a multiplicative rate improvement (captures the SNR
    improvement described by Eqs. 2–5):
        effective_rate = base_rate × (1 + min(1.0, N_irs/1000))

    Mobility adds a Doppler-based latency degradation factor.

    Returns
    -------
    (total_latency_ms, comm_delay_ms)
    """
    base_rate_mbps = max(1.0, server.bandwidth)   # Mbps; floor at 1 avoids /0

    # IRS rate gain (bounded to avoid unphysical 2× cap overflows)
    if server.irs_elements > 0:
        irs_gain = 1.0 + min(1.0, server.irs_elements / 1000.0)
        effective_rate_mbps = base_rate_mbps * irs_gain
    else:
        effective_rate_mbps = base_rate_mbps

    rate_mbytes = effective_rate_mbps / 8.0      # Mbps → MBps

    # Communication latency [ms]: (D_up + D_down) / R
    comm_delay_ms = (
        (device.data_to_upload + device.model_size_downlink) / rate_mbytes * 1000.0
        if rate_mbytes > 0 else 0.0
    )

    # Computation latency [ms]: D_i / (C_j · α)
    comp_delay_ms = (
        device.task_size / (server.computational_capacity * PROC_EFFICIENCY)
        if server.computational_capacity > 0 else 0.0
    )

    total_latency_ms = comm_delay_ms + comp_delay_ms

    # Mobility penalty (Doppler degradation)
    if device.mobility_speed > 0:
        total_latency_ms *= 1.0 + (device.mobility_speed / 100.0)

    return float(total_latency_ms), float(comm_delay_ms)


# ── Eq. (7) energy ─────────────────────────────────────────────────────────────

def compute_energy(device: IoTDevice, server: EdgeServer) -> float:
    """
    Eq. (7): E_i,j = P_tx · D_up,i / R_i,j  +  β · D_i

    Term 1 — Transmit energy [mJ]: P_tx [mW] × t_tx [s]
        t_tx = D_up [MB] × 8 / R [Mbps]   →   mW × s = mJ

    Term 2 — Processing energy [mJ]: β [mJ/MB] × D_i [MB]

    FL overhead adds 20 % to total energy (model upload/aggregation cost).

    Returns
    -------
    energy_mj : float   (same units as IoTDevice.energy_constraint [mJ])
    """
    rate_mbps = max(1.0, server.bandwidth)

    # Term 1: transmit energy
    tx_time_s = (device.data_to_upload * 8.0) / rate_mbps
    transmit_energy_mj = device.tx_power_mw * tx_time_s

    # Term 2: processing energy
    processing_energy_mj = PROCESSING_BETA * device.task_size

    energy_mj = transmit_energy_mj + processing_energy_mj

    if device.federated_learning_capable:
        energy_mj *= 1.2

    return float(energy_mj)


# ── Security score ─────────────────────────────────────────────────────────────

def compute_security(
    device: IoTDevice,
    server: EdgeServer,
    scenario: ScenarioType,
) -> float:
    """
    Security score S_i,j ∈ [0, 1].

    Healthcare data (PHI) demands a higher security floor (≥ 0.85).
    Mutual FL support and dense IRS deployments improve physical-layer security.

    Note: randomness here means `compute_utility` is stochastic.  In the paper's
    simulation, each iteration independently samples a security score — matching
    the behaviour of this function.
    """
    if scenario == ScenarioType.SMART_HEALTHCARE:
        base = np.random.uniform(0.85, 1.0)
    else:
        base = np.random.uniform(0.70, 1.0)

    bonus = 0.0
    if device.federated_learning_capable and server.supports_federated_learning:
        bonus += 0.10
    if server.irs_elements > 256:
        bonus += 0.05

    return float(min(1.0, base + bonus))


# ── Eq. (1) utility ────────────────────────────────────────────────────────────

def compute_utility(
    device: IoTDevice,
    server: EdgeServer,
    weights: Tuple[float, float, float],
    scenario: ScenarioType,
    lambda_penalty: float = 0.1,
) -> float:
    """
    Eq. (1): U_i,j = (w_l·U_l + w_e·U_e + w_s·S_i,j) − λ·(C^load_j / C^total_j)

    Parameters
    ----------
    weights         : (w_latency, w_energy, w_security) — should sum to 1.0
    lambda_penalty  : λ, load-congestion penalty factor (paper: tunable, default 0.1)

    Returns
    -------
    utility : float  (can be negative when server is heavily loaded)
    """
    w_latency, w_energy, w_security = weights

    latency_ms = compute_latency(device, server)[0]
    energy_mj  = compute_energy(device, server)
    security   = compute_security(device, server, scenario)

    # Normalised latency utility:  U_l = max(0, 1 − L / L_max)
    lat_util = (
        max(0.0, 1.0 - latency_ms / device.latency_tolerance)
        if device.latency_tolerance > 0 else 0.0
    )

    # Normalised energy utility:   U_e = max(0, 1 − E / E_max)
    eng_util = (
        max(0.0, 1.0 - energy_mj / device.energy_constraint)
        if device.energy_constraint > 0 else 0.0
    )

    # Load ratio for congestion penalty
    load_ratio = (
        server.current_load / server.computational_capacity
        if server.computational_capacity > 0 else 0.0
    )

    return float(
        w_latency * lat_util
        + w_energy * eng_util
        + w_security * security
        - lambda_penalty * load_ratio
    )

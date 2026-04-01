"""
tests/test_metrics.py
---------------------
Unit tests for the pure metric functions in awraf/metrics.py.
Each test exercises paper equations in isolation.
"""

import numpy as np
import pytest

from awraf.enums import ScenarioType
from awraf.metrics import (
    PROCESSING_BETA,
    compute_energy,
    compute_latency,
    compute_security,
    compute_utility,
)
from awraf.models import EdgeServer, IoTDevice


# ── Fixtures ────────────────────────────────────────────────────────────────────

@pytest.fixture
def basic_device():
    return IoTDevice(
        device_id=0,
        task_size=2.0,
        latency_tolerance=500.0,
        energy_constraint=200.0,
        device_type="generic",
        scenario=ScenarioType.BASELINE_IOT,
        mobility_speed=0.0,
        federated_learning_capable=False,
        thz_frequency=275.0,
        data_to_upload=0.4,
        model_size_downlink=0.0,
        tx_power_mw=1.0,
    )


@pytest.fixture
def basic_server():
    return EdgeServer(
        server_id=0,
        computational_capacity=300.0,
        bandwidth=1000.0,
        energy_capacity=2000.0,
        server_type="generic",
        irs_elements=0,
        current_load=0.0,
    )


# ── compute_latency ─────────────────────────────────────────────────────────────

class TestComputeLatency:
    def test_returns_two_floats(self, basic_device, basic_server):
        total, comm = compute_latency(basic_device, basic_server)
        assert isinstance(total, float) and isinstance(comm, float)

    def test_both_non_negative(self, basic_device, basic_server):
        total, comm = compute_latency(basic_device, basic_server)
        assert total >= 0.0 and comm >= 0.0

    def test_irs_reduces_latency(self, basic_device, basic_server):
        total_no_irs, _ = compute_latency(basic_device, basic_server)
        basic_server.irs_elements = 256
        total_irs, _ = compute_latency(basic_device, basic_server)
        assert total_irs < total_no_irs

    def test_extreme_irs_does_not_give_negative(self, basic_device, basic_server):
        basic_server.irs_elements = 100_000
        total, _ = compute_latency(basic_device, basic_server)
        assert total >= 0.0

    def test_mobility_increases_latency(self, basic_device, basic_server):
        t_static, _ = compute_latency(basic_device, basic_server)
        basic_device.mobility_speed = 30.0
        t_mobile, _ = compute_latency(basic_device, basic_server)
        assert t_mobile > t_static

    def test_zero_bandwidth_clamps_to_minimum(self, basic_device, basic_server):
        """bandwidth=0 is clamped to 1 Mbps to avoid div-by-zero — delay is finite, not 0."""
        basic_device.data_to_upload = 0.4
        basic_server.bandwidth = 0.0
        _, comm = compute_latency(basic_device, basic_server)
        assert comm > 0.0 and np.isfinite(comm)


# ── compute_energy (paper Eq. 7) ────────────────────────────────────────────────

class TestComputeEnergy:
    def test_energy_two_terms(self, basic_device, basic_server):
        """Paper Eq.(7): E = transmit_term + β*D_i.  No FL ⟹ at least β*D_i."""
        energy = compute_energy(basic_device, basic_server)
        min_expected = PROCESSING_BETA * basic_device.task_size
        assert energy >= min_expected

    def test_fl_overhead_increases_energy(self, basic_device, basic_server):
        e_no_fl = compute_energy(basic_device, basic_server)
        basic_device.federated_learning_capable = True
        e_fl = compute_energy(basic_device, basic_server)
        assert e_fl == pytest.approx(e_no_fl * 1.2, rel=1e-6)

    def test_higher_tx_power_more_energy(self, basic_device, basic_server):
        e_low = compute_energy(basic_device, basic_server)
        basic_device.tx_power_mw = 100.0
        e_high = compute_energy(basic_device, basic_server)
        assert e_high > e_low

    def test_zero_data_to_upload_no_transmit_term(self, basic_device, basic_server):
        basic_device.data_to_upload = 0.0
        basic_device.federated_learning_capable = False
        energy = compute_energy(basic_device, basic_server)
        expected = PROCESSING_BETA * basic_device.task_size
        assert energy == pytest.approx(expected, rel=1e-6)


# ── compute_security ────────────────────────────────────────────────────────────

class TestComputeSecurity:
    def test_in_range(self, basic_device, basic_server):
        for _ in range(50):
            s = compute_security(basic_device, basic_server, ScenarioType.BASELINE_IOT)
            assert 0.0 <= s <= 1.0

    def test_healthcare_floor(self, basic_device, basic_server):
        for _ in range(100):
            s = compute_security(basic_device, basic_server, ScenarioType.SMART_HEALTHCARE)
            assert s >= 0.85


# ── compute_utility (paper Eq. 1) ───────────────────────────────────────────────

class TestComputeUtility:
    def test_load_penalty_reduces_utility(self, basic_device, basic_server):
        """Eq.(1): λ·load_ratio term must reduce utility as server fills."""
        u_empty = compute_utility(
            basic_device, basic_server, (0.4, 0.3, 0.3),
            ScenarioType.BASELINE_IOT, lambda_penalty=0.1
        )
        basic_server.current_load = basic_server.computational_capacity * 0.8
        u_loaded = compute_utility(
            basic_device, basic_server, (0.4, 0.3, 0.3),
            ScenarioType.BASELINE_IOT, lambda_penalty=0.1
        )
        assert u_empty > u_loaded

    def test_lambda_zero_no_penalty(self, basic_device, basic_server):
        basic_server.current_load = basic_server.computational_capacity
        u = compute_utility(
            basic_device, basic_server, (0.4, 0.3, 0.3),
            ScenarioType.BASELINE_IOT, lambda_penalty=0.0
        )
        # No penalty → must still be ≥ 0
        assert u >= 0.0

    def test_full_load_with_penalty_can_be_negative(self, basic_device, basic_server):
        basic_server.current_load = basic_server.computational_capacity
        u = compute_utility(
            basic_device, basic_server, (0.0, 0.0, 0.0),
            ScenarioType.BASELINE_IOT, lambda_penalty=1.0
        )
        assert u == pytest.approx(-1.0, rel=1e-6)

    def test_zero_latency_tolerance_gives_zero_lat_component(self, basic_device, basic_server):
        basic_device.latency_tolerance = 0.0
        u = compute_utility(
            basic_device, basic_server, (1.0, 0.0, 0.0),
            ScenarioType.BASELINE_IOT, lambda_penalty=0.0
        )
        assert u == 0.0

    def test_zero_energy_constraint(self, basic_device, basic_server):
        basic_device.energy_constraint = 0.0
        u = compute_utility(
            basic_device, basic_server, (0.0, 1.0, 0.0),
            ScenarioType.BASELINE_IOT, lambda_penalty=0.0
        )
        assert u == 0.0

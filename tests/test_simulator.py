"""
tests/test_simulator.py
-----------------------
Tests for AWRAFSimulator, covering Algorithm 1, weight formula, and history.
"""

import random
import numpy as np
import pytest

from awraf.enums import AlgorithmType, ScenarioType
from awraf.simulator import AWRAFSimulator, jains_fairness_index
from awraf.models import EdgeServer


# ── helpers ─────────────────────────────────────────────────────────────────────

def make_sim(algo=AlgorithmType.AWRAF_DYNAMIC, n_dev=10, n_serv=3,
             scenario=ScenarioType.BASELINE_IOT):
    np.random.seed(0);  random.seed(0)
    return AWRAFSimulator(scenario, algo, n_dev, n_serv)


# ── Initialisation ───────────────────────────────────────────────────────────────

class TestInitialisation:
    def test_basic_init(self):
        sim = make_sim()
        assert len(sim.devices) == 10
        assert len(sim.servers) == 3

    def test_rl_agent_created_only_for_rl(self):
        sim_rl = make_sim(AlgorithmType.RL_BASED)
        assert sim_rl.rl_agent is not None
        sim_dyn = make_sim(AlgorithmType.AWRAF_DYNAMIC)
        assert sim_dyn.rl_agent is None

    def test_zero_devices_raises(self):
        with pytest.raises(ValueError):
            AWRAFSimulator(ScenarioType.BASELINE_IOT, AlgorithmType.AWRAF_DYNAMIC, 0, 3)

    def test_zero_servers_raises(self):
        with pytest.raises(ValueError):
            AWRAFSimulator(ScenarioType.BASELINE_IOT, AlgorithmType.AWRAF_DYNAMIC, 5, 0)


# ── Weight formula (paper Eqs. 2–4) ─────────────────────────────────────────────

class TestWeightBehaviour:
    """Load-driven weight update: w_l = 0.5-0.25ρ, w_e = 0.25+0.25ρ, w_s = 0.25."""

    def _weights(self, rho):
        sim = make_sim()
        return sim._update_weights(rho)

    def test_sum_to_one_at_zero_load(self):
        w = self._weights(0.0)
        assert abs(sum(w) - 1.0) < 1e-9

    def test_sum_to_one_at_half_load(self):
        w = self._weights(0.5)
        assert abs(sum(w) - 1.0) < 1e-9

    def test_sum_to_one_at_full_load(self):
        w = self._weights(1.0)
        assert abs(sum(w) - 1.0) < 1e-9

    def test_low_load_latency_prioritised(self):
        w_l, w_e, _ = self._weights(0.0)
        assert abs(w_l - 0.50) < 1e-9
        assert abs(w_e - 0.25) < 1e-9

    def test_high_load_energy_prioritised(self):
        w_l, w_e, _ = self._weights(1.0)
        assert abs(w_l - 0.25) < 1e-9
        assert abs(w_e - 0.50) < 1e-9

    def test_security_weight_always_025(self):
        for rho in [0.0, 0.25, 0.5, 0.75, 1.0]:
            _, _, w_s = self._weights(rho)
            assert abs(w_s - 0.25) < 1e-9

    def test_static_weights_unaffected_by_load(self):
        np.random.seed(0); random.seed(0)
        sim = AWRAFSimulator(ScenarioType.BASELINE_IOT, AlgorithmType.AWRAF_STATIC, 5, 2)
        w0 = sim._update_weights(0.0)
        w1 = sim._update_weights(1.0)
        assert w0 == w1


# ── History structure ────────────────────────────────────────────────────────────

class TestHistoryStructure:
    @pytest.fixture
    def history(self):
        sim = make_sim(n_dev=5, n_serv=2)
        return sim.run_simulation(max_iterations=10)

    def test_all_keys_present(self, history):
        for key in ["device_utility", "server_load", "allocation_success_rate",
                    "communication_delay", "jains_fairness", "energy_efficiency"]:
            assert key in history, f"Missing key: {key}"

    def test_length_matches_iterations(self, history):
        assert len(history["device_utility"]) == 10

    def test_success_rate_in_range(self, history):
        assert all(0.0 <= v <= 1.0 for v in history["allocation_success_rate"])

    def test_server_load_non_negative(self, history):
        assert all(v >= 0.0 for v in history["server_load"])

    def test_jains_fairness_in_range(self, history):
        assert all(0.0 <= v <= 1.0 for v in history["jains_fairness"])

    def test_energy_efficiency_non_negative(self, history):
        assert all(v >= 0.0 for v in history["energy_efficiency"])


# ── All four algorithms ──────────────────────────────────────────────────────────

class TestAlgorithms:
    @pytest.mark.parametrize("algo", list(AlgorithmType))
    def test_algorithm_runs(self, algo):
        np.random.seed(42); random.seed(42)
        sim = AWRAFSimulator(ScenarioType.BASELINE_IOT, algo, 8, 2)
        h = sim.run_simulation(max_iterations=5)
        assert len(h["device_utility"]) == 5

    def test_rl_single_server(self):
        np.random.seed(0); random.seed(0)
        sim = AWRAFSimulator(ScenarioType.BASELINE_IOT, AlgorithmType.RL_BASED, 5, 1)
        h = sim.run_simulation(max_iterations=5)
        assert len(h["device_utility"]) == 5


# ── Jain's Fairness Index ────────────────────────────────────────────────────────

class TestJainsFairness:
    def _make_servers(self, loads, capacity=100.0):
        servers = []
        for i, load in enumerate(loads):
            s = EdgeServer(i, capacity, 1000, 5000, "test")
            s.current_load = load
            servers.append(s)
        return servers

    def test_equal_loads_gives_one(self):
        servers = self._make_servers([50, 50, 50])
        assert abs(jains_fairness_index(servers) - 1.0) < 1e-6

    def test_single_server_gives_one(self):
        servers = self._make_servers([70])
        assert abs(jains_fairness_index(servers) - 1.0) < 1e-6

    def test_all_load_on_one_server(self):
        servers = self._make_servers([100, 0, 0])
        jfi = jains_fairness_index(servers)
        # For [1, 0, 0]: JFI = 1/3
        assert abs(jfi - 1.0 / 3.0) < 1e-6

    def test_zero_loads_gives_one(self):
        servers = self._make_servers([0, 0, 0])
        assert jains_fairness_index(servers) == 1.0


# ── Reproducibility ──────────────────────────────────────────────────────────────

class TestReproducibility:
    def test_same_seed_same_output(self):
        results = []
        for _ in range(2):
            np.random.seed(7); random.seed(7)
            sim = AWRAFSimulator(ScenarioType.BASELINE_IOT, AlgorithmType.AWRAF_DYNAMIC, 8, 2)
            h = sim.run_simulation(max_iterations=5)
            results.append(h["device_utility"])
        assert results[0] == results[1]

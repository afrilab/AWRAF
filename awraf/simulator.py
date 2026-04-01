"""
awraf/simulator.py
------------------
Core simulation engine implementing Algorithm 1 from the AWRAF paper.

Algorithm 1 mapping
--------------------
Line 2  : initialise ρ̄₀ ← 0
Line 3  : for each iteration k
Line 4  : update weights using ρ̄_{k-1}   → _update_weights(prev_avg_load)
Line 5  : reset server loads
Line 6-16: for each device, find best feasible server by utility
Line 23 : compute ρ̄_k for next iteration
"""

import random
from typing import Dict, List, Tuple

import numpy as np

from awraf.algorithm import RLAgent
from awraf.enums import AlgorithmType, ScenarioType
from awraf.metrics import compute_energy, compute_latency, compute_utility
from awraf.models import EdgeServer, IoTDevice
from awraf.scenario import ScenarioGenerator


def jains_fairness_index(servers: List[EdgeServer]) -> float:
    """
    Jain's Fairness Index over server load ratios.

    JFI = (Σ x_i)² / (n · Σ x_i²)   where x_i = C^load_j / C^total_j

    JFI = 1.0  → perfect load balance
    JFI = 1/n  → all load on one server
    """
    loads = [
        s.current_load / s.computational_capacity
        for s in servers
        if s.computational_capacity > 0
    ]
    if not loads:
        return 1.0
    n = len(loads)
    sum_x = sum(loads)
    sum_x2 = sum(x * x for x in loads)
    if sum_x2 == 0:
        return 1.0
    return (sum_x ** 2) / (n * sum_x2)


class AWRAFSimulator:
    """Adaptive Weight-Based Resource Allocation Framework Simulator."""

    def __init__(
        self,
        scenario_type: ScenarioType,
        algorithm: AlgorithmType,
        num_devices: int,
        num_servers: int,
        rl_training_episodes: int = 500,
        rl_epsilon: float = 0.1,
        rl_learning_rate: float = 0.1,
        rl_discount_factor: float = 0.9,
        lambda_penalty: float = 0.1,
    ):
        """
        Parameters
        ----------
        lambda_penalty : λ in Eq. (1) — load congestion penalty (paper: tunable)
        """
        if num_devices <= 0:
            raise ValueError("num_devices must be > 0")
        if num_servers <= 0:
            raise ValueError("num_servers must be > 0")

        self.scenario_type = scenario_type
        self.algorithm = algorithm
        self.num_devices = num_devices
        self.num_servers = num_servers
        self.lambda_penalty = lambda_penalty
        self.rl_training_episodes = rl_training_episodes

        self.devices: List[IoTDevice] = []
        self.servers: List[EdgeServer] = []
        self.rl_agent = None

        self._scenario_map = {
            ScenarioType.SMART_HEALTHCARE: 0,
            ScenarioType.SMART_TRANSPORTATION: 1,
            ScenarioType.BASELINE_IOT: 2,
        }
        self._rl_epsilon = rl_epsilon
        self._rl_lr = rl_learning_rate
        self._rl_gamma = rl_discount_factor

        self._initialize_scenario()

    # ── Internal helpers ────────────────────────────────────────────────────────

    def _get_state_for_rl(self, device: IoTDevice) -> int:
        """
        Map a device to a discrete Q-table row.

        Bins task_size into 5 bands scaled to the device's scenario range:
          - Healthcare:     0.1–5 MB  → bin ∈ {0,1,2,3,4} at 1 MB intervals
          - Transportation: 5–50 MB   → bin ∈ {0,1,2,3,4} at 10 MB intervals
          - Baseline:       1–50 MB   → bin ∈ {0,1,2,3,4} at 10 MB intervals

        latency_tolerance is binned into 5 bands at 200 ms intervals
        (meaningful spread for the 10–1000 ms Baseline range).
        """
        from awraf.enums import ScenarioType
        if device.scenario == ScenarioType.SMART_HEALTHCARE:
            # 0.1–5 MB → bin 0-4 at 1 MB boundaries
            task_bin = int(min(4, device.task_size // 1))
        else:
            # 5–50 MB or 1–50 MB → bin 0-4 at 10 MB boundaries
            task_bin = int(min(4, device.task_size // 10))

        latency_bin = int(min(4, device.latency_tolerance // 200))
        scenario_idx = self._scenario_map[device.scenario]
        return scenario_idx * 25 + task_bin * 5 + latency_bin

    def _initialize_scenario(self):
        gen = ScenarioGenerator(self.num_devices, self.num_servers, self.scenario_type)
        self.devices, self.servers = gen.generate_scenario()

        if self.algorithm == AlgorithmType.RL_BASED:
            state_space_size = 3 * 5 * 5
            self.rl_agent = RLAgent(
                state_space_size=state_space_size,
                action_space_size=self.num_servers,
                learning_rate=self._rl_lr,
                discount_factor=self._rl_gamma,
                epsilon=self._rl_epsilon,
            )

    def _update_weights(self, prev_avg_load: float) -> Tuple[float, float, float]:
        """
        Paper Eqs. (2)–(4): load-driven adaptive weight update.

          w_l(k) = 0.5  − 0.25 · ρ̄_{k-1}
          w_e(k) = 0.25 + 0.25 · ρ̄_{k-1}
          w_s(k) = 1 − w_l(k) − w_e(k)   (always 0.25)

        At low load (ρ̄→0): latency prioritised  (w_l=0.50, w_e=0.25)
        At high load (ρ̄→1): energy prioritised   (w_l=0.25, w_e=0.50)

        AWRAF_STATIC uses fixed weights, unaffected by load.
        """
        if self.algorithm == AlgorithmType.AWRAF_STATIC:
            return (0.4, 0.3, 0.3)

        rho = float(np.clip(prev_avg_load, 0.0, 1.0))
        w_l = 0.5  - 0.25 * rho
        w_e = 0.25 + 0.25 * rho
        w_s = 1.0  - w_l - w_e          # always 0.25; computed for safety
        return (w_l, w_e, w_s)

    # ── Public API ──────────────────────────────────────────────────────────────

    def run_simulation(self, max_iterations: int = 100) -> Dict:
        """
        Algorithm 1: iterative resource-allocation loop.

        Returns
        -------
        history : dict
            device_utility          — avg normalised utility per iteration
            server_load             — avg load ratio ρ̄_k per iteration
            allocation_success_rate — fraction of devices successfully allocated
            communication_delay     — avg comm delay [ms] per successful allocation
            jains_fairness          — Jain's Fairness Index over server loads
            energy_efficiency       — total allocated MB / total energy [MB/mJ]
        """
        history: Dict[str, List[float]] = {
            "device_utility": [],
            "server_load": [],
            "allocation_success_rate": [],
            "communication_delay": [],
            "jains_fairness": [],
            "energy_efficiency": [],
        }

        # Algorithm 1, Line 2: initialise ρ̄₀ ← 0
        prev_avg_load: float = 0.0

        # RL pre-training — use iteration-0 weights for consistent reward signal
        if self.algorithm == AlgorithmType.RL_BASED:
            train_weights = self._update_weights(0.0)
            for _ in range(self.rl_training_episodes):
                device = random.choice(self.devices)
                state = self._get_state_for_rl(device)
                action = self.rl_agent.choose_action(state)
                server = self.servers[action]

                reward = compute_utility(
                    device, server, train_weights,
                    self.scenario_type, self.lambda_penalty
                )
                if server.current_load + device.task_size > server.computational_capacity:
                    reward = -1.0

                next_state = self._get_state_for_rl(random.choice(self.devices))
                self.rl_agent.update_q_table(state, action, reward, next_state)

        # ── Main allocation loop ─────────────────────────────────────────────
        for _iteration in range(max_iterations):

            # Algorithm 1, Line 5: reset server loads
            for server in self.servers:
                server.current_load = 0.0
                server.allocated_devices = []

            # Algorithm 1, Line 4: update weights using ρ̄_{k-1}
            weights = self._update_weights(prev_avg_load)

            successful_allocations = 0
            total_utility   = 0.0
            total_comm_ms   = 0.0
            total_energy_mj = 0.0
            total_task_mb   = 0.0

            # Algorithm 1, Lines 6–21: allocate each device
            for device in self.devices:
                best_server  = None
                best_utility = float("-inf")        # allows negative utilities

                if self.algorithm == AlgorithmType.RL_BASED:
                    state  = self._get_state_for_rl(device)
                    action = self.rl_agent.choose_action(state)
                    server = self.servers[action]
                    # Capacity is the hard feasibility gate (Algorithm 1, line 10)
                    if server.current_load + device.task_size <= server.computational_capacity:
                        best_server  = server
                        best_utility = compute_utility(
                            device, server, weights,
                            self.scenario_type, self.lambda_penalty
                        )

                elif self.algorithm == AlgorithmType.GREEDY:
                    # Greedy: latency-first, ties broken by server index
                    best_latency = float("inf")
                    for server in self.servers:
                        if server.current_load + device.task_size <= server.computational_capacity:
                            latency, _ = compute_latency(device, server)
                            if latency < best_latency:
                                best_latency = latency
                                best_server  = server
                    if best_server is not None:
                        best_utility = compute_utility(
                            device, best_server, weights,
                            self.scenario_type, self.lambda_penalty
                        )

                else:  # AWRAF_DYNAMIC or AWRAF_STATIC — utility maximisation
                    for server in self.servers:
                        if server.current_load + device.task_size <= server.computational_capacity:
                            u = compute_utility(
                                device, server, weights,
                                self.scenario_type, self.lambda_penalty
                            )
                            if u > best_utility:
                                best_utility = u
                                best_server  = server

                if best_server is not None:
                    best_server.current_load += device.task_size
                    best_server.allocated_devices.append(device.device_id)
                    total_utility += best_utility
                    successful_allocations += 1

                    # Cache latency to avoid double computation
                    _, comm_ms = compute_latency(device, best_server)
                    total_comm_ms   += comm_ms
                    total_energy_mj += compute_energy(device, best_server)
                    total_task_mb   += device.task_size

            n_dev = len(self.devices)

            # Algorithm 1, Line 23: ρ̄_k = (1/|M|) Σ C^load_j / C^total_j
            load_ratios = [
                s.current_load / s.computational_capacity
                for s in self.servers
                if s.computational_capacity > 0
            ]
            avg_load = float(np.mean(load_ratios)) if load_ratios else 0.0

            history["device_utility"].append(
                total_utility / n_dev if n_dev > 0 else 0.0
            )
            history["server_load"].append(float(avg_load))
            history["allocation_success_rate"].append(
                successful_allocations / n_dev if n_dev > 0 else 0.0
            )
            history["communication_delay"].append(
                total_comm_ms / successful_allocations if successful_allocations > 0 else 0.0
            )
            history["jains_fairness"].append(jains_fairness_index(self.servers))
            history["energy_efficiency"].append(
                total_task_mb / total_energy_mj if total_energy_mj > 0 else 0.0
            )

            # Carry ρ̄_k forward as ρ̄_{k-1} for next iteration
            prev_avg_load = float(avg_load)

        return history

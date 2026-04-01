"""
tests/conftest.py
-----------------
Shared pytest fixtures and global configuration for the AWRAF test suite.
"""

import random

import numpy as np
import pytest

from awraf.enums import AlgorithmType, ScenarioType
from awraf.models import EdgeServer, IoTDevice
from awraf.simulator import AWRAFSimulator


# ---------------------------------------------------------------------------
# Global: suppress matplotlib GUI windows during tests
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def no_matplotlib_show(monkeypatch):
    """Replace plt.show() with a no-op so tests never open GUI windows."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)


# ---------------------------------------------------------------------------
# Deterministic seeds
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def fixed_seed():
    """Pin NumPy and Python random seeds before every test."""
    np.random.seed(0)
    random.seed(0)


# ---------------------------------------------------------------------------
# Reusable small device/server sets
# ---------------------------------------------------------------------------
@pytest.fixture
def healthcare_device():
    return IoTDevice(
        device_id=0,
        task_size=2.0,
        latency_tolerance=30.0,
        energy_constraint=100.0,
        device_type="wearable_sensor",
        scenario=ScenarioType.SMART_HEALTHCARE,
        mobility_speed=1.0,
        federated_learning_capable=True,
        thz_frequency=275.0,
        data_to_upload=0.4,
        model_size_downlink=10.0,
        tx_power_mw=1.0,           # Required field added in v1.0.0 (Eq. 7)
    )


@pytest.fixture
def healthcare_server():
    return EdgeServer(
        server_id=0,
        computational_capacity=200.0,
        bandwidth=7000.0,
        energy_capacity=3000.0,
        server_type="healthcare_edge",
        irs_elements=256,
        thz_bandwidth=10000.0,
        supports_federated_learning=True,
    )


@pytest.fixture
def small_simulator_dynamic():
    """Tiny AWRAF_DYNAMIC simulator for fast unit tests."""
    return AWRAFSimulator(
        ScenarioType.BASELINE_IOT, AlgorithmType.AWRAF_DYNAMIC, num_devices=5, num_servers=2
    )


@pytest.fixture
def small_simulator_rl():
    """Tiny RL simulator with reduced training episodes for speed."""
    return AWRAFSimulator(
        ScenarioType.BASELINE_IOT,
        AlgorithmType.RL_BASED,
        num_devices=5,
        num_servers=2,
        rl_training_episodes=10,
    )

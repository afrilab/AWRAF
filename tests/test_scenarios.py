"""
tests/test_scenarios.py
-----------------------
Tests for ScenarioGenerator: device counts, types, parameter constraints,
and the new tx_power_mw field introduced by the energy model (Eq. 7).
"""

import pytest
import numpy as np
import random

from awraf.enums import ScenarioType
from awraf.models import IoTDevice, EdgeServer
from awraf.scenario import ScenarioGenerator


class TestScenarioGenerator:

    # ── Device / server counts ────────────────────────────────────────────────

    def test_healthcare_device_count(self):
        gen = ScenarioGenerator(5, 2, ScenarioType.SMART_HEALTHCARE)
        devs, srvs = gen.generate_scenario()
        assert len(devs) == 5
        assert len(srvs) == 2

    def test_transportation_device_count(self):
        gen = ScenarioGenerator(8, 3, ScenarioType.SMART_TRANSPORTATION)
        devs, srvs = gen.generate_scenario()
        assert len(devs) == 8
        assert len(srvs) == 3

    def test_baseline_device_count(self):
        gen = ScenarioGenerator(6, 2, ScenarioType.BASELINE_IOT)
        devs, srvs = gen.generate_scenario()
        assert len(devs) == 6
        assert len(srvs) == 2

    # ── Device types ──────────────────────────────────────────────────────────

    def test_healthcare_device_types(self):
        gen = ScenarioGenerator(5, 2, ScenarioType.SMART_HEALTHCARE)
        devs, srvs = gen.generate_scenario()
        assert all(d.device_type == "wearable_sensor" for d in devs)
        assert all(s.server_type == "healthcare_edge" for s in srvs)

    def test_transportation_device_types(self):
        gen = ScenarioGenerator(5, 2, ScenarioType.SMART_TRANSPORTATION)
        devs, srvs = gen.generate_scenario()
        assert all(d.device_type == "vehicle" for d in devs)
        assert all(s.server_type == "roadside_unit" for s in srvs)

    def test_baseline_device_types(self):
        gen = ScenarioGenerator(5, 2, ScenarioType.BASELINE_IOT)
        devs, srvs = gen.generate_scenario()
        assert all(d.device_type == "generic" for d in devs)
        assert all(s.server_type == "generic" for s in srvs)

    # ── Parameter ranges (paper Table I) ─────────────────────────────────────

    def test_healthcare_task_size_range(self):
        gen = ScenarioGenerator(50, 5, ScenarioType.SMART_HEALTHCARE)
        devs, _ = gen.generate_scenario()
        for d in devs:
            assert 0.1 <= d.task_size <= 5.0, f"task_size {d.task_size} out of range"

    def test_healthcare_latency_tolerance_range(self):
        gen = ScenarioGenerator(50, 5, ScenarioType.SMART_HEALTHCARE)
        devs, _ = gen.generate_scenario()
        for d in devs:
            assert 1.0 <= d.latency_tolerance <= 50.0

    def test_healthcare_energy_constraint_range(self):
        gen = ScenarioGenerator(50, 5, ScenarioType.SMART_HEALTHCARE)
        devs, _ = gen.generate_scenario()
        for d in devs:
            assert 50.0 <= d.energy_constraint <= 200.0

    def test_transportation_task_size_range(self):
        gen = ScenarioGenerator(50, 5, ScenarioType.SMART_TRANSPORTATION)
        devs, _ = gen.generate_scenario()
        for d in devs:
            assert 5.0 <= d.task_size <= 50.0

    def test_transportation_mobility_range(self):
        gen = ScenarioGenerator(20, 4, ScenarioType.SMART_TRANSPORTATION)
        devs, _ = gen.generate_scenario()
        for d in devs:
            assert 20.0 <= d.mobility_speed <= 35.0

    # ── tx_power_mw field (Eq. 7, added in v1.0.0) ───────────────────────────

    def test_healthcare_tx_power(self):
        """Wearables: 1 mW low-power transmitter."""
        gen = ScenarioGenerator(10, 2, ScenarioType.SMART_HEALTHCARE)
        devs, _ = gen.generate_scenario()
        for d in devs:
            assert d.tx_power_mw == 1.0

    def test_transportation_tx_power(self):
        """Vehicles: 10 mW transmitter."""
        gen = ScenarioGenerator(10, 2, ScenarioType.SMART_TRANSPORTATION)
        devs, _ = gen.generate_scenario()
        for d in devs:
            assert d.tx_power_mw == 10.0

    def test_baseline_tx_power(self):
        """Generic IoT: 5 mW transmitter."""
        gen = ScenarioGenerator(10, 2, ScenarioType.BASELINE_IOT)
        devs, _ = gen.generate_scenario()
        for d in devs:
            assert d.tx_power_mw == 5.0

    # ── FL and IRS ────────────────────────────────────────────────────────────

    def test_healthcare_fl_capable(self):
        gen = ScenarioGenerator(10, 2, ScenarioType.SMART_HEALTHCARE)
        devs, srvs = gen.generate_scenario()
        assert all(d.federated_learning_capable for d in devs)
        assert all(s.supports_federated_learning for s in srvs)

    def test_healthcare_irs_elements_positive(self):
        gen = ScenarioGenerator(5, 4, ScenarioType.SMART_HEALTHCARE)
        _, srvs = gen.generate_scenario()
        for s in srvs:
            assert s.irs_elements >= 128

    def test_baseline_devices_have_data_to_upload(self):
        gen = ScenarioGenerator(10, 2, ScenarioType.BASELINE_IOT)
        devs, _ = gen.generate_scenario()
        for d in devs:
            assert d.data_to_upload > 0.0

import numpy as np
import random
from typing import List
from awraf.models import IoTDevice, EdgeServer
from awraf.enums import ScenarioType


class ScenarioGenerator:
    def __init__(self, num_devices: int, num_servers: int, scenario_type: ScenarioType):
        self.num_devices = num_devices
        self.num_servers = num_servers
        self.scenario_type = scenario_type
        self.devices: List[IoTDevice] = []
        self.servers: List[EdgeServer] = []

    def generate_scenario(self):
        if self.scenario_type == ScenarioType.SMART_HEALTHCARE:
            self._generate_healthcare_scenario()
        elif self.scenario_type == ScenarioType.SMART_TRANSPORTATION:
            self._generate_transportation_scenario()
        else:
            self._generate_baseline_scenario()
        return self.devices, self.servers

    def _generate_healthcare_scenario(self):
        """
        Wearable sensors offloading to IRS-THz edge servers.
        Paper: latency 1-50 ms, energy 50-200 mJ, low-mobility FL devices.
        """
        for i in range(self.num_devices):
            task_size = np.random.uniform(0.1, 5.0)
            self.devices.append(IoTDevice(
                device_id=i,
                task_size=task_size,
                latency_tolerance=np.random.uniform(1, 50),
                energy_constraint=np.random.uniform(50, 200),
                device_type="wearable_sensor",
                scenario=self.scenario_type,
                mobility_speed=np.random.uniform(0, 2),
                federated_learning_capable=True,
                thz_frequency=275.0,
                data_to_upload=task_size * 0.2,
                model_size_downlink=10.0,
                tx_power_mw=1.0,          # 1 mW — low-power wearable
            ))
        for j in range(self.num_servers):
            self.servers.append(EdgeServer(
                server_id=j,
                computational_capacity=np.random.uniform(100, 300),
                bandwidth=np.random.uniform(5000, 10000),
                energy_capacity=np.random.uniform(2000, 5000),
                server_type="healthcare_edge",
                irs_elements=np.random.randint(128, 513),
                thz_bandwidth=10000.0,
                supports_federated_learning=True,
            ))

    def _generate_transportation_scenario(self):
        """
        High-mobility vehicular nodes (V2X-THz) offloading to roadside units.
        Paper: latency 5-100 ms, mobility 20-35 m/s.
        """
        for i in range(self.num_devices):
            task_size = np.random.uniform(5, 50)
            self.devices.append(IoTDevice(
                device_id=i,
                task_size=task_size,
                latency_tolerance=np.random.uniform(5, 100),
                energy_constraint=np.random.uniform(500, 2000),
                device_type="vehicle",
                scenario=self.scenario_type,
                mobility_speed=np.random.uniform(20, 35),
                federated_learning_capable=True,
                thz_frequency=275.0,
                data_to_upload=task_size * 0.5,
                model_size_downlink=20.0,
                tx_power_mw=10.0,         # 10 mW — vehicle transmitter
            ))
        for j in range(self.num_servers):
            self.servers.append(EdgeServer(
                server_id=j,
                computational_capacity=np.random.uniform(200, 450),
                bandwidth=np.random.uniform(3000, 8000),
                energy_capacity=np.random.uniform(3000, 6000),
                server_type="roadside_unit",
                irs_elements=np.random.randint(64, 257),
                thz_bandwidth=8000.0,
                supports_federated_learning=True,
            ))

    def _generate_baseline_scenario(self):
        """
        Generic scalable IoT environment for benchmarking.
        """
        for i in range(self.num_devices):
            task_size = np.random.uniform(1, 50)
            self.devices.append(IoTDevice(
                device_id=i,
                task_size=task_size,
                latency_tolerance=np.random.uniform(10, 1000),
                energy_constraint=np.random.uniform(100, 1000),
                device_type="generic",
                scenario=self.scenario_type,
                data_to_upload=np.random.uniform(1, 5),
                tx_power_mw=5.0,          # 5 mW — generic IoT
            ))
        for j in range(self.num_servers):
            self.servers.append(EdgeServer(
                server_id=j,
                computational_capacity=np.random.uniform(250, 500),
                bandwidth=np.random.uniform(500, 1000),
                energy_capacity=np.random.uniform(1000, 2000),
                server_type="generic",
            ))

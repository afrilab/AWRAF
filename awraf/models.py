import numpy as np
from dataclasses import dataclass, field
from typing import List
from awraf.enums import ScenarioType

@dataclass
class IoTDevice:
    """Represents an IoT device with realistic 6G characteristics."""
    device_id: int
    task_size: float           # MB
    latency_tolerance: float   # ms
    energy_constraint: float   # mJ
    device_type: str
    scenario: ScenarioType
    mobility_speed: float = 0.0
    federated_learning_capable: bool = False
    thz_frequency: float = 275.0
    data_to_upload: float = 0.0    # MB, uplink
    model_size_downlink: float = 0.0  # MB, downlink (FL model)
    tx_power_mw: float = 1.0      # mW, transmit power (paper Eq. 7)

@dataclass
class EdgeServer:
    """Represents an edge server with 6G capabilities."""
    server_id: int
    computational_capacity: float  # MB/s
    bandwidth: float               # Mbps (achievable THz link rate)
    energy_capacity: float
    server_type: str
    irs_elements: int = 0
    thz_bandwidth: float = 10000.0
    supports_federated_learning: bool = False
    current_load: float = 0.0
    allocated_devices: List[int] = field(default_factory=list)

"""
examples/reproduce_single_scenario.py
======================================
A step-by-step, heavily annotated example of running ONE allocation
scenario and inspecting the results.

Intended for readers of the AWRAF paper who want to understand what
happens at each step — no machine-learning background required.

Run it:
    python examples/reproduce_single_scenario.py
"""

import random
import numpy as np

# -----------------------------------------------------------------------
# Step 0:  Set random seeds so your run gives exactly the same numbers
#          as this script.  Reproducibility is critical in research.
# -----------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
print(f"[SEED] Random seed fixed to {SEED}.\n")

# -----------------------------------------------------------------------
# Step 1:  Choose a scenario.
#
# AWRAF models two 6G-specific environments:
#   SMART_HEALTHCARE      — wearable medical sensors offloading to
#                           hospital edge servers over IRS-THz links.
#   SMART_TRANSPORTATION  — vehicles (V2X) offloading to roadside units.
#   BASELINE_IOT          — generic IoT devices, no special 6G features.
# -----------------------------------------------------------------------
from awraf.enums import ScenarioType, AlgorithmType  # noqa: E402

SCENARIO = ScenarioType.SMART_HEALTHCARE
NUM_DEVICES = 20     # number of IoT/wearable devices
NUM_SERVERS = 4      # number of edge servers in this area

print(f"[SCENARIO] {SCENARIO.value}")
print(f"           {NUM_DEVICES} devices | {NUM_SERVERS} servers\n")

# -----------------------------------------------------------------------
# Step 2:  Generate the scenario (devices + servers).
#
# ScenarioGenerator creates IoTDevice and EdgeServer objects with
# realistic 6G parameters (THz frequency 275 GHz, IRS elements, etc.)
# -----------------------------------------------------------------------
from awraf.scenario import ScenarioGenerator  # noqa: E402

gen = ScenarioGenerator(NUM_DEVICES, NUM_SERVERS, SCENARIO)
devices, servers = gen.generate_scenario()

print("[DEVICES] First 3 devices:")
for d in devices[:3]:
    print(
        f"  ID={d.device_id:2d}  task={d.task_size:.1f} units  "
        f"latency_tol={d.latency_tolerance:.0f} ms  "
        f"energy_lim={d.energy_constraint:.0f} mJ  "
        f"FL={d.federated_learning_capable}"
    )

print("\n[SERVERS] All servers:")
for s in servers:
    print(
        f"  ID={s.server_id}  capacity={s.computational_capacity:.0f} units  "
        f"BW={s.bandwidth:.0f} Mbps  IRS={s.irs_elements} elements  "
        f"FL={s.supports_federated_learning}"
    )

# -----------------------------------------------------------------------
# Step 3:  Inspect how the metric functions work.
#
# These functions are the mathematical core of AWRAF.
# They map directly to the equations in Section III of the paper.
# -----------------------------------------------------------------------
from awraf.metrics import compute_latency, compute_energy, compute_security, compute_utility  # noqa: E402

device = devices[0]
server = servers[0]

latency, comm_delay = compute_latency(device, server)
energy = compute_energy(device, server)
security = compute_security(device, server, SCENARIO)

print(f"\n[METRICS] Device 0 → Server 0:")
print(f"  Total latency    : {latency:.2f} ms")
print(f"  Communication dly: {comm_delay:.2f} ms")
print(f"  Energy consumed  : {energy:.2f} mJ")
print(f"  Security score   : {security:.3f}  (1.0 = perfectly secure)")

# The utility combines all three with adaptive weights.
# w_latency + w_energy + w_security must equal 1.0
weights = (0.6, 0.2, 0.2)   # healthcare prioritises latency
utility = compute_utility(device, server, weights, SCENARIO)
print(f"\n  Weights (lat, eng, sec) = {weights}")
print(f"  Utility score           = {utility:.4f}  (higher is better)")

# -----------------------------------------------------------------------
# Step 4:  Run the full simulator with AWRAF_DYNAMIC.
#
# The simulator iterates 100 rounds, re-allocating all devices to
# servers each round.  It returns a history dict of metrics.
# -----------------------------------------------------------------------
from awraf.simulator import AWRAFSimulator  # noqa: E402

# Reset seeds before simulation so this part is also reproducible
np.random.seed(SEED)
random.seed(SEED)

sim = AWRAFSimulator(
    scenario_type=SCENARIO,
    algorithm=AlgorithmType.AWRAF_DYNAMIC,
    num_devices=NUM_DEVICES,
    num_servers=NUM_SERVERS,
)

print("\n[SIM] Running AWRAF_DYNAMIC for 100 iterations...")
history = sim.run_simulation(max_iterations=100)

avg_utility    = np.mean(history["device_utility"])
final_success  = history["allocation_success_rate"][-1]
avg_load       = np.mean(history["server_load"])
avg_comm_delay = np.mean(history["communication_delay"])

print(f"\n[RESULTS]")
print(f"  Average device utility    : {avg_utility:.4f}")
print(f"  Final allocation success  : {final_success*100:.1f}%")
print(f"  Average server load ratio : {avg_load:.3f}")
print(f"  Average communication dly : {avg_comm_delay:.2f} ms")

# -----------------------------------------------------------------------
# Step 5:  Compare AWRAF_DYNAMIC against Greedy on the same scenario.
# -----------------------------------------------------------------------
np.random.seed(SEED)
random.seed(SEED)

sim_greedy = AWRAFSimulator(SCENARIO, AlgorithmType.GREEDY, NUM_DEVICES, NUM_SERVERS)
history_greedy = sim_greedy.run_simulation(max_iterations=100)

print("\n[COMPARISON]  AWRAF_DYNAMIC vs GREEDY")
print(f"  {'Metric':<30} {'AWRAF_DYNAMIC':>15}  {'GREEDY':>15}")
print(f"  {'─'*60}")
print(f"  {'Avg Device Utility':<30} {np.mean(history['device_utility']):>15.4f}  {np.mean(history_greedy['device_utility']):>15.4f}")
print(f"  {'Final Success Rate':<30} {history['allocation_success_rate'][-1]*100:>14.1f}%  {history_greedy['allocation_success_rate'][-1]*100:>14.1f}%")
print(f"  {'Avg Server Load':<30} {np.mean(history['server_load']):>15.3f}  {np.mean(history_greedy['server_load']):>15.3f}")
print(f"  {'Avg Comm. Delay (ms)':<30} {np.mean(history['communication_delay']):>15.2f}  {np.mean(history_greedy['communication_delay']):>15.2f}")

print("""
[DONE]

To reproduce all paper figures and tables, run:
    python reproduce_paper.py --seed 42 --output-dir results/

To run the full CLI:
    awraf-sim --scenarios "SMART_HEALTHCARE:50:10,SMART_TRANSPORTATION:60:12" \\
              --algorithms "AWRAF_DYNAMIC,GREEDY" --trials 30
""")

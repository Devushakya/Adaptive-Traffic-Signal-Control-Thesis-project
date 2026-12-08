import csv
import os
import sys
import xml.etree.ElementTree as ET
import sumo
import traci

# 1. Set up SUMO environment
os.environ["SUMO_HOME"] = sumo.SUMO_HOME
sumo_gui = os.path.join(sumo.SUMO_HOME, "bin", "sumo-gui.exe")

# 2. PCU Weights (Indian Road Congress standard for mixed traffic)
# Unit: Passenger Car Units (PCU) where 1 standard Car = 1.0 PCU
PCU_WEIGHTS = {
    "two_wheeler": 0.5,
    "three_wheeler": 1.0,
    "car": 1.0,
    "bus": 3.0,
    "truck": 3.0,
    "ambulance": 1.5,
}

# 3. Read the map file to automatically find Neighbor Intersections!
net_tree = ET.parse("random_indian_city.net.xml")
root = net_tree.getroot()

# Map each road (edge) -> (from_node, to_node)
edge_nodes = {}
for edge in root.findall("edge"):
  eid = edge.attrib["id"]
  if not eid.startswith(":"):
    edge_nodes[eid] = (edge.attrib["from"], edge.attrib["to"])

# 4. Launch SUMO-GUI connected to Python via TraCI
print("Launching SUMO connected to Python...")
traci.start([sumo_gui, "-c", "indian_simulation.sumocfg", "--start"])

# Get all signalized intersections (Traffic Light Signals / TLS)
tls_ids = traci.trafficlight.getIDList()
print(
    f"Connected! Found {len(tls_ids)} Traffic Light Intersections in your city."
)

# Build the Neighbor Map for each Traffic Light Intersection
# For each intersection, find its incoming roads and which Neighbor Node feeds into them
incoming_edges_map = {}
neighbors_map = {}

for tls in tls_ids:
  controlled_lanes = traci.trafficlight.getControlledLanes(tls)
  inc_edges = sorted(
      list({traci.lane.getEdgeID(lane) for lane in controlled_lanes})
  )
  incoming_edges_map[tls] = inc_edges

  # Find the upstream neighbor node for each incoming road
  nbrs = {}
  for eid in inc_edges:
    if eid in edge_nodes:
      upstream_node, _ = edge_nodes[eid]
      nbrs[eid] = upstream_node
  neighbors_map[tls] = nbrs

print("\nSample Neighbor Connections:")
for tls in tls_ids[:5]:
  print(
      f"  Intersection [{tls}] receives traffic from Neighbor Nodes:"
      f" {list(neighbors_map[tls].values())}"
  )

# 5. Open a CSV file to record Historical Data for our ML Model!
csv_file = open("historical_traffic_data.csv", mode="w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow([
    "time_sec",
    "intersection_id",
    "num_neighbors",
    "current_halted_pcu",  # Vehicles stopped in queue right now (PCU)
    "moving_approaching_pcu",  # Vehicles moving toward this signal from neighbors (PCU)
    "neighbor_outflow_pcu",  # Vehicles currently entering neighbour roads (Future wave!)
    "avg_wait_time_sec",  # Average waiting time in seconds (s)
    "ambulance_present",  # 1 if Emergency Vehicle is on an approach road, else 0
    "future_pcu_in_30s",  # We will fill/predict this in ML training!
])

print(
    "\nSimulation running! Collecting live intersection & neighbor data...\n"
)

# Store history buffer in memory so we can label what the actual traffic becomes 30 seconds later!
history_buffer = []

try:
  # Run for 1000 simulation seconds (you can increase this anytime!)
  for step in range(1, 1001):
    traci.simulationStep()  # Advance SUMO by 1 second

    # Pre-calculate stats for every road (edge) once per second for fast speed
    edge_halted_pcu = {}
    edge_moving_pcu = {}
    edge_wait_time = {}
    edge_has_ambulance = {}

    for eid in edge_nodes:
      veh_ids = traci.edge.getLastStepVehicleIDs(eid)
      h_pcu = 0.0
      m_pcu = 0.0
      wait_s = 0.0
      amb = 0

      for vid in veh_ids:
        vtype = traci.vehicle.getTypeID(vid)
        speed = traci.vehicle.getSpeed(vid)  # Speed in meters/second (m/s)
        w_pcu = PCU_WEIGHTS.get(vtype, 1.0)

        if vtype == "ambulance":
          amb = 1

        if speed < 0.5:  # Vehicle is stopped/queued at red light (< 0.5 m/s)
          h_pcu += w_pcu
          wait_s += traci.vehicle.getWaitingTime(vid)
        else:  # Vehicle is moving down the road from the neighbor node
          m_pcu += w_pcu

      edge_halted_pcu[eid] = round(h_pcu, 2)
      edge_moving_pcu[eid] = round(m_pcu, 2)
      edge_wait_time[eid] = round(wait_s / max(len(veh_ids), 1), 2)
      edge_has_ambulance[eid] = amb

    # Now let each Intersection calculate its state + talk to its Neighbor Nodes!
    step_snapshot = {}
    for tls in tls_ids:
      inc_edges = incoming_edges_map[tls]

      # 1. Local Density: Stopped queue right at this intersection
      local_queue_pcu = sum(edge_halted_pcu.get(e, 0.0) for e in inc_edges)

      # 2. Approaching Wave: Moving vehicles already on the connecting road from neighbors
      approaching_pcu = sum(edge_moving_pcu.get(e, 0.0) for e in inc_edges)

      # 3. Neighbor-to-Neighbor Communication:
      # Check how much traffic is currently feeding into our upstream neighbors!
      neighbor_nodes = set(neighbors_map[tls].values())
      upstream_wave_pcu = 0.0
      for eid, (u_node, v_node) in edge_nodes.items():
        if v_node in neighbor_nodes and eid not in inc_edges:
          upstream_wave_pcu += edge_moving_pcu.get(
              eid, 0.0
          ) + edge_halted_pcu.get(eid, 0.0)

      avg_wait = round(
          sum(edge_wait_time.get(e, 0.0) for e in inc_edges)
          / max(len(inc_edges), 1),
          2,
      )
      amb_flag = (
          1 if any(edge_has_ambulance.get(e, 0) == 1 for e in inc_edges) else 0
      )

      total_current_pcu = round(local_queue_pcu + approaching_pcu, 2)
      step_snapshot[tls] = total_current_pcu

      # Save every 5 seconds to keep dataset clean and fast
      if step % 5 == 0:
        history_buffer.append({
            "time_sec": step,
            "tls": tls,
            "num_neighbors": len(neighbor_nodes),
            "halted_pcu": round(local_queue_pcu, 2),
            "moving_pcu": round(approaching_pcu, 2),
            "neighbor_wave_pcu": round(upstream_wave_pcu, 2),
            "avg_wait": avg_wait,
            "amb": amb_flag,
        })

      # Alert in terminal if an Ambulance approaches a signal!
      if amb_flag == 1 and step % 10 == 0:
        print(
            f"  [EMERGENCY ALERT @ {step}s] Ambulance approaching Intersection"
            f" [{tls}]! Queue ahead: {local_queue_pcu:.1f} PCU"
        )

    # Every 30 seconds, print a live status report in the terminal
    if step % 30 == 0:
      busiest_tls = max(step_snapshot, key=step_snapshot.get)
      print(
          f"Time: {step:4d}s | Busiest Node: [{busiest_tls}] with"
          f" {step_snapshot[busiest_tls]:5.1f} PCU load | Logging neighbor"
          " data..."
      )

    # Match past records (from 30 seconds ago) with what the actual traffic turned out to be now!
    while history_buffer and (step - history_buffer[0]["time_sec"]) >= 30:
      old_rec = history_buffer.pop(0)
      actual_future_pcu = step_snapshot[old_rec["tls"]]
      csv_writer.writerow([
          old_rec["time_sec"],
          old_rec["tls"],
          old_rec["num_neighbors"],
          old_rec["halted_pcu"],
          old_rec["moving_pcu"],
          old_rec["neighbor_wave_pcu"],
          old_rec["avg_wait"],
          old_rec["amb"],
          actual_future_pcu,
      ])

except traci.exceptions.FatalTraCIError:
  print("\nSUMO window closed by user.")
finally:
  csv_file.close()
  try:
    traci.close()
  except Exception:
    pass
  print(
      "\nSaved historical & neighbor traffic dataset to"
      " 'historical_traffic_data.csv'!"
  )
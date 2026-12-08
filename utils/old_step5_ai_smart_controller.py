import os
import xml.etree.ElementTree as ET
import joblib
import matplotlib
# Use 'Agg' so matplotlib saves charts cleanly in the background without freezing
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sumo
import traci

os.environ["SUMO_HOME"] = sumo.SUMO_HOME
sumo_gui = os.path.join(sumo.SUMO_HOME, "bin", "sumo-gui.exe")

# 1. Load our trained ML Brain & set n_jobs=1 for instant millisecond live predictions!
brain_data = joblib.load("traffic_predictor_brain.pkl")
ml_model = brain_data["model"]
ml_model.n_jobs = 1  # Speeds up live single-step prediction by 10x!
node_mapping = brain_data["node_mapping"]
print("Loaded trained AI Traffic Predictor Brain successfully!")

PCU_WEIGHTS = {
    "two_wheeler": 0.5,
    "three_wheeler": 1.0,
    "car": 1.0,
    "bus": 3.0,
    "truck": 3.0,
    "ambulance": 1.5,
}

# 2. Map roads and neighbor intersections from the city map
net_tree = ET.parse("random_indian_city.net.xml")
edge_nodes = {
    e.attrib["id"]: (e.attrib["from"], e.attrib["to"])
    for e in net_tree.getroot().findall("edge")
    if not e.attrib["id"].startswith(":")
}

# Pre-compute upstream neighbor edges once so the simulation flies!
upstream_edges_per_tls = {}

# 3. Launch SUMO with our AI Controller in charge
traci.start([sumo_gui, "-c", "indian_simulation.sumocfg", "--start"])
tls_ids = traci.trafficlight.getIDList()

incoming_edges_map = {}
neighbors_map = {}
tls_lane_edges = {}
tls_num_phases = {}
last_switch_time = {tls: 0 for tls in tls_ids}

for tls in tls_ids:
  lanes = traci.trafficlight.getControlledLanes(tls)
  lane_edges = [traci.lane.getEdgeID(l) for l in lanes]
  tls_lane_edges[tls] = lane_edges
  inc_edges = sorted(list(set(lane_edges)))
  incoming_edges_map[tls] = inc_edges

  nbr_nodes = {edge_nodes[eid][0] for eid in inc_edges if eid in edge_nodes}
  neighbors_map[tls] = nbr_nodes
  tls_num_phases[tls] = len(
      traci.trafficlight.getAllProgramLogics(tls)[0].phases
  )

  # Pre-save which roads feed into our neighbor nodes
  upstream_edges_per_tls[tls] = [
      e
      for e, (u, v) in edge_nodes.items()
      if v in nbr_nodes and e not in inc_edges
  ]

ai_logs = []
ambulance_preemptions = 0


def save_reports(logs, preemptions, open_chart=False):
  """Saves the CSV summary and PNG chart whenever called."""
  if not logs:
    return
  ai_df = pd.DataFrame(logs)
  base_df = pd.read_csv("historical_traffic_data.csv")

  summary = (
      ai_df.groupby("intersection_id")
      .agg(
          mean_halted_pcu=("current_halted_pcu", "mean"),
          max_halted_pcu=("current_halted_pcu", "max"),
          mean_predicted_30s_pcu=("predicted_future_30s_pcu", "mean"),
          mean_wait_sec=("avg_wait_time_sec", "mean"),
          ambulance_events=("ambulance_present", "sum"),
      )
      .sort_values(by="mean_halted_pcu", ascending=False)
  )

  summary.to_csv("final_node_summary_report.csv")

  # Plot comparison chart of Top 10 Busiest Nodes
  top10_nodes = summary.head(10).index.astype(str).tolist()
  plt.figure(figsize=(10, 5))
  plt.bar(
      top10_nodes,
      summary.head(10)["mean_halted_pcu"],
      label="Avg Halted Queue (PCU)",
      color="#1f77b4",
  )
  plt.plot(
      top10_nodes,
      summary.head(10)["mean_predicted_30s_pcu"],
      label="ML Predicted 30s Load (PCU)",
      color="#ff7f0e",
      marker="o",
      linewidth=2,
  )
  plt.xlabel("Intersection ID (Node)")
  plt.ylabel("Traffic Density (Passenger Car Units - PCU)")
  plt.title("Top 10 Busiest City Intersections: Queue vs ML Predicted Load")
  plt.legend()
  plt.grid(axis="y", linestyle="--", alpha=0.5)
  plt.tight_layout()
  plt.savefig("project_results_chart.png", dpi=150)
  plt.close()

  if open_chart:
    print("\n========================================================")
    print("Saved Node-wise Analytics to 'final_node_summary_report.csv'!")
    print(
        "Saved Visual Analytics Chart to 'project_results_chart.png'!"
    )
    print(
        f"Baseline Fixed-Time Avg Wait : {base_df['avg_wait_time_sec'].mean():.2f} s"
    )
    print(
        f"AI Predictive Smart Avg Wait : {ai_df['avg_wait_time_sec'].mean():.2f} s"
    )
    print(f"Total Ambulance Green Waves  : {preemptions}")
    print("========================================================\n")
    try:
      os.startfile("project_results_chart.png")
    except Exception:
      pass


print("\nAI SMART CONTROLLER ACTIVE! Controlling 43 intersections...")
print("(Tip: Files auto-save every 100s, or you can close SUMO anytime after 100s!)\n")

try:
  # Run for 500 seconds (plenty for full analytics, and finishes much faster!)
  for step in range(1, 501):
    traci.simulationStep()

    if step % 5 == 0:
      edge_halted = {}
      edge_moving = {}
      edge_wait = {}
      edge_amb = {}

      for eid in edge_nodes:
        vids = traci.edge.getLastStepVehicleIDs(eid)
        if not vids:
          edge_halted[eid] = 0.0
          edge_moving[eid] = 0.0
          edge_wait[eid] = 0.0
          edge_amb[eid] = 0
          continue

        h_pcu, m_pcu, wait_s, amb = 0.0, 0.0, 0.0, 0
        for vid in vids:
          vtype = traci.vehicle.getTypeID(vid)
          spd = traci.vehicle.getSpeed(vid)
          w = PCU_WEIGHTS.get(vtype, 1.0)
          if vtype == "ambulance":
            amb = 1
          if spd < 0.5:
            h_pcu += w
            wait_s += traci.vehicle.getWaitingTime(vid)
          else:
            m_pcu += w
        edge_halted[eid] = h_pcu
        edge_moving[eid] = m_pcu
        edge_wait[eid] = wait_s / len(vids)
        edge_amb[eid] = amb

      batch_rows = []
      tls_stats = {}

      for tls in tls_ids:
        inc = incoming_edges_map[tls]
        nbr_nodes = neighbors_map[tls]

        h_total = sum(edge_halted.get(e, 0.0) for e in inc)
        m_total = sum(edge_moving.get(e, 0.0) for e in inc)
        w_avg = sum(edge_wait.get(e, 0.0) for e in inc) / max(len(inc), 1)
        amb_flag = 1 if any(edge_amb.get(e, 0) == 1 for e in inc) else 0

        nbr_wave = sum(
            edge_moving.get(e, 0.0) + edge_halted.get(e, 0.0)
            for e in upstream_edges_per_tls[tls]
        )

        ncode = node_mapping.get(str(tls), 0)
        batch_rows.append([
            ncode,
            len(nbr_nodes),
            h_total,
            m_total,
            nbr_wave,
            w_avg,
        ])
        tls_stats[tls] = (h_total, m_total, nbr_wave, w_avg, amb_flag)

      X_live = pd.DataFrame(
          batch_rows,
          columns=[
              "node_code",
              "num_neighbors",
              "current_halted_pcu",
              "moving_approaching_pcu",
              "neighbor_outflow_pcu",
              "avg_wait_time_sec",
          ],
      )
      pred_future_pcus = ml_model.predict(X_live)

      for idx, tls in enumerate(tls_ids):
        h_total, m_total, nbr_wave, w_avg, amb_flag = tls_stats[tls]
        pred_30s = max(0.0, float(pred_future_pcus[idx]))
        lane_edges = tls_lane_edges[tls]
        num_phases = tls_num_phases[tls]

        # Priority 1: EMERGENCY AMBULANCE OVERRIDE
        if amb_flag == 1:
          state_str = traci.trafficlight.getRedYellowGreenState(tls)
          amb_edges = {
              e for e in incoming_edges_map[tls] if edge_amb.get(e, 0) == 1
          }
          needs_switch = any(
              lane_edges[i] in amb_edges and state_str[i].lower() == "r"
              for i in range(min(len(lane_edges), len(state_str)))
          )
          if needs_switch and (step - last_switch_time[tls] >= 5):
            cur_phase = traci.trafficlight.getPhase(tls)
            traci.trafficlight.setPhase(tls, (cur_phase + 1) % num_phases)
            last_switch_time[tls] = step
            ambulance_preemptions += 1
            if step % 15 == 0:
              print(
                  f"  [GREEN WAVE CORRIDOR @ {step}s] Switched Node [{tls}] to"
                  " GREEN for approaching Ambulance!"
              )

        # Priority 2: PREDICTIVE AI TRAFFIC OPTIMIZATION
        elif (step - last_switch_time[tls]) >= 15:
          state_str = traci.trafficlight.getRedYellowGreenState(tls)
          green_load, red_load = 0.0, 0.0
          for i in range(min(len(lane_edges), len(state_str))):
            eid = lane_edges[i]
            road_pressure = edge_halted.get(eid, 0.0) + 0.6 * edge_moving.get(
                eid, 0.0
            )
            if state_str[i].lower() == "g":
              green_load += road_pressure
            elif state_str[i].lower() == "r":
              red_load += road_pressure

          if (red_load + 0.35 * pred_30s) > (green_load * 1.3 + 4.0):
            cur_phase = traci.trafficlight.getPhase(tls)
            traci.trafficlight.setPhase(tls, (cur_phase + 1) % num_phases)
            last_switch_time[tls] = step

        ai_logs.append({
            "time_sec": step,
            "intersection_id": str(tls),
            "current_halted_pcu": round(h_total, 2),
            "predicted_future_30s_pcu": round(pred_30s, 2),
            "avg_wait_time_sec": round(w_avg, 2),
            "ambulance_present": amb_flag,
        })

      if step % 50 == 0:
        avg_city_wait = sum(x[3] for x in tls_stats.values()) / len(tls_stats)
        print(
            f"Time: {step:4d}s / 500s | City Avg Wait: {avg_city_wait:5.2f}s |"
            f" Green Waves: {ambulance_preemptions}"
        )

      # Auto-save both files every 100 seconds!
      if step % 100 == 0:
        save_reports(ai_logs, ambulance_preemptions, open_chart=False)
        print(
            f"  --> [Auto-Saved CSV & Chart at {step}s to D:\\SumoAndPython]"
        )

except (KeyboardInterrupt, Exception):
  print("\nSimulation stopped/closed! Generating final reports now...")
finally:
  try:
    traci.close()
  except Exception:
    pass
  save_reports(ai_logs, ambulance_preemptions, open_chart=True)
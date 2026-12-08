import math
import os
import xml.etree.ElementTree as ET
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import sumo
import traci

SYSTEM_SUMO_HOME = r"C:\Program Files (x86)\SUMO"
os.environ["SUMO_HOME"] = (
    SYSTEM_SUMO_HOME if os.path.exists(SYSTEM_SUMO_HOME) else sumo.SUMO_HOME
)

BASE_DIR = r"D:\SumoAndPython"
NET_FILE = os.path.join(BASE_DIR, "network", "random_indian_city.net.xml")
CFG_FILE = os.path.join(BASE_DIR, "network", "simulation.sumocfg")
HIST_CSV = os.path.join(BASE_DIR, "data", "historical_time_of_day_data.csv")
MODEL_PKL = os.path.join(BASE_DIR, "models", "st_traffic_predictor.pkl")

# Passenger Car Unit (PCU) weights (Unit: PCU per vehicle)
PCU_WEIGHTS = {
    "two_wheeler": 0.5,
    "three_wheeler": 1.0,
    "car": 1.0,
    "bus": 3.0,
    "truck": 3.0,
    "ambulance": 1.5,
}


def get_tod_regime(time_sec):
  """Maps simulation seconds (s) into 4 Time-of-Day Commute Regimes."""
  t = time_sec % 1200
  if t < 300:
    return 0, "Morning Office Rush (8-11 AM)"
  elif t < 600:
    return 1, "Midday Balanced Lull (11 AM-4 PM)"
  elif t < 900:
    return 2, "Evening Return Rush (4-8 PM)"
  else:
    return 3, "Night Low Traffic (8 PM-12 AM)"


def load_network_topology():
  """Reads edges and upstream-downstream neighbor connections from the map."""
  net_tree = ET.parse(NET_FILE)
  edge_nodes = {}
  for e in net_tree.getroot().findall("edge"):
    eid = e.attrib["id"]
    if not eid.startswith(":"):
      edge_nodes[eid] = (e.attrib["from"], e.attrib["to"])
  return edge_nodes


def collect_historical_and_train_ml(sim_duration=900, use_gui=False):
  """Runs baseline traffic across Time-of-Day regimes to build Road & Node Historical Data & train ML."""
  edge_nodes = load_network_topology()
  active_sumo_home = os.environ.get("SUMO_HOME", sumo.SUMO_HOME)
  sumo_exe = os.path.join(
    active_sumo_home, "bin", "sumo-gui.exe" if use_gui else "sumo.exe"
  )

  try:
    traci.close()
  except Exception:
    pass

  cmd = [
      sumo_exe,
      "-c",
      CFG_FILE,
      "--no-step-log",
      "true",
      "--no-warnings",
      "true",
  ]
  if use_gui:
    cmd.append("--start")
  traci.start(cmd)

  tls_ids = traci.trafficlight.getIDList()
  incoming_edges_map = {}
  upstream_edges_per_tls = {}
  neighbors_count = {}

  for tls in tls_ids:
    lanes = traci.trafficlight.getControlledLanes(tls)
    inc_edges = sorted(list({traci.lane.getEdgeID(l) for l in lanes}))
    incoming_edges_map[tls] = inc_edges
    nbr_nodes = {edge_nodes[eid][0] for eid in inc_edges if eid in edge_nodes}
    neighbors_count[tls] = len(nbr_nodes)
    upstream_edges_per_tls[tls] = [
        e
        for e, (u, v) in edge_nodes.items()
        if v in nbr_nodes and e not in inc_edges
    ]

  history_buffer = []
  completed_rows = []
  edge_tod_accum = {}

  try:
    for step in range(1, sim_duration + 1):
      traci.simulationStep()

      if step % 5 == 0:
        regime_id, _ = get_tod_regime(step)
        t_sin = math.sin(2.0 * math.pi * step / 1200.0)
        t_cos = math.cos(2.0 * math.pi * step / 1200.0)

        edge_halted, edge_moving, edge_wait = {}, {}, {}
        for eid in edge_nodes:
          vids = traci.edge.getLastStepVehicleIDs(eid)
          if not vids:
            edge_halted[eid] = 0.0
            edge_moving[eid] = 0.0
            edge_wait[eid] = 0.0
            edge_tod_accum.setdefault((eid, regime_id), []).append(0.0)
            continue
          h_pcu, m_pcu, w_s = 0.0, 0.0, 0.0
          for vid in vids:
            w = PCU_WEIGHTS.get(traci.vehicle.getTypeID(vid), 1.0)
            if traci.vehicle.getSpeed(vid) < 0.5:
              h_pcu += w
              w_s += traci.vehicle.getWaitingTime(vid)
            else:
              m_pcu += w
          edge_halted[eid] = h_pcu
          edge_moving[eid] = m_pcu
          edge_wait[eid] = w_s / len(vids)
          edge_tod_accum.setdefault((eid, regime_id), []).append(h_pcu + m_pcu)

        step_snapshot = {}
        for tls in tls_ids:
          inc = incoming_edges_map[tls]
          h_tot = sum(edge_halted.get(e, 0.0) for e in inc)
          m_tot = sum(edge_moving.get(e, 0.0) for e in inc)
          w_avg = sum(edge_wait.get(e, 0.0) for e in inc) / max(len(inc), 1)
          nbr_wave = sum(
              edge_moving.get(e, 0.0) + edge_halted.get(e, 0.0)
              for e in upstream_edges_per_tls[tls]
          )
          step_snapshot[tls] = round(h_tot + m_tot, 2)

          history_buffer.append({
              "time_sec": step,
              "intersection_id": str(tls),
              "tod_regime": regime_id,
              "time_sin": round(t_sin, 4),
              "time_cos": round(t_cos, 4),
              "num_neighbors": neighbors_count[tls],
              "current_halted_pcu": round(h_tot, 2),
              "moving_approaching_pcu": round(m_tot, 2),
              "neighbor_outflow_pcu": round(nbr_wave, 2),
              "avg_wait_time_sec": round(w_avg, 2),
          })

        while history_buffer and (step - history_buffer[0]["time_sec"]) >= 30:
          rec = history_buffer.pop(0)
          rec["future_pcu_in_30s"] = step_snapshot[rec["intersection_id"]]
          completed_rows.append(rec)
  finally:
    try:
      traci.close()
    except Exception:
      pass

  df = pd.DataFrame(completed_rows)
  tod_means = (
      df.groupby(["intersection_id", "tod_regime"])["future_pcu_in_30s"]
      .mean()
      .to_dict()
  )
  edge_tod_means = {
      k: float(np.mean(v)) for k, v in edge_tod_accum.items() if v
  }

  df["historical_tod_pcu"] = df.apply(
      lambda r: round(
          tod_means.get((str(r["intersection_id"]), int(r["tod_regime"])), 10.0),
          2,
      ),
      axis=1,
  )
  df.to_csv(HIST_CSV, index=False)

  df["node_code"] = (
      df["intersection_id"].astype(str).astype("category").cat.codes
  )
  node_mapping = dict(zip(df["intersection_id"].astype(str), df["node_code"]))

  feature_cols = [
      "node_code",
      "tod_regime",
      "time_sin",
      "time_cos",
      "historical_tod_pcu",
      "num_neighbors",
      "current_halted_pcu",
      "moving_approaching_pcu",
      "neighbor_outflow_pcu",
      "avg_wait_time_sec",
  ]
  X = df[feature_cols]
  y = df["future_pcu_in_30s"]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42
  )
  model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
  model.fit(X_train, y_train)

  preds = model.predict(X_test)
  r2 = float(r2_score(y_test, preds))
  mae = float(mean_absolute_error(y_test, preds))

  model.n_jobs = 1
  joblib.dump(
      {
          "model": model,
          "node_mapping": node_mapping,
          "tod_means": tod_means,
          "edge_tod_means": edge_tod_means,
          "r2": r2,
          "mae": mae,
          "feature_cols": feature_cols,
      },
      MODEL_PKL,
  )
  return {"r2": r2, "mae": mae, "rows": len(df)}


def run_traffic_algorithm(
    algo_mode="predictive_ml",
    evp_enabled=False,
    sim_duration=600,
    use_gui=False,
    step_callback=None,
):
  """
  Runs one of the 3 Traffic Control Algorithms using INDIAN APPROACH-BASED (ROAD-LEVEL) CONTROL:
    - 'fixed'         : Algo A (Fixed-Time Baseline, rigid 50s cycle)
    - 'reactive'      : Algo B (Isolated Approach Reactive - checks every 20s, halted queue only, sluggish hysteresis)
    - 'predictive_ml' : Algo C (Proposed Approach-Level Neighbor + History + ML + 10s Anti-Starvation)
  """
  if algo_mode == "predictive_ml" and not os.path.exists(MODEL_PKL):
    collect_historical_and_train_ml(sim_duration=600, use_gui=False)

  brain = joblib.load(MODEL_PKL) if os.path.exists(MODEL_PKL) else None
  ml_model = brain["model"] if brain else None
  node_mapping = brain["node_mapping"] if brain else {}
  tod_means = brain["tod_means"] if brain else {}
  edge_tod_means = brain.get("edge_tod_means", {}) if brain else {}
  feature_cols = brain["feature_cols"] if brain else []

  edge_nodes = load_network_topology()
  active_sumo_home = os.environ.get("SUMO_HOME", sumo.SUMO_HOME)
  sumo_exe = os.path.join(
    active_sumo_home, "bin", "sumo-gui.exe" if use_gui else "sumo.exe"
  )

  try:
    traci.close()
  except Exception:
    pass

  cmd = [
      sumo_exe,
      "-c",
      CFG_FILE,
      "--no-step-log",
      "true",
      "--no-warnings",
      "true",
  ]
  if use_gui:
    cmd.append("--start")
  traci.start(cmd)

  tls_ids = traci.trafficlight.getIDList()
  incoming_edges_map = {}
  tls_lanes_list = {}
  tls_green_phases = {}
  tls_all_green_phases = {}
  tls_phase_edge_weights = {}
  upstream_edges_per_tls = {}
  upstream_edge_by_inc = {}
  neighbors_count = {}
  last_switch_time = {tls: 0 for tls in tls_ids}
  current_green_idx = {tls: 0 for tls in tls_ids}

  for tls in tls_ids:
    lanes = traci.trafficlight.getControlledLanes(tls)
    tls_lanes_list[tls] = lanes
    inc_edges = sorted(list({traci.lane.getEdgeID(l) for l in lanes}))
    incoming_edges_map[tls] = inc_edges

    nbr_nodes = {edge_nodes[eid][0] for eid in inc_edges if eid in edge_nodes}
    neighbors_count[tls] = len(nbr_nodes)
    upstream_edges_per_tls[tls] = [
        e
        for e, (u, v) in edge_nodes.items()
        if v in nbr_nodes and e not in inc_edges
    ]

    for eid in inc_edges:
      u_node = edge_nodes.get(eid, (None, None))[0]
      upstream_edge_by_inc[eid] = [
          e for e, (u, v) in edge_nodes.items() if v == u_node and e != eid
      ]

    phases = traci.trafficlight.getAllProgramLogics(tls)[0].phases
    all_g = [
        idx
        for idx, p in enumerate(phases)
        if ("g" in p.state.lower()) and ("y" not in p.state.lower())
    ]
    if not all_g:
      all_g = list(range(len(phases)))
    tls_all_green_phases[tls] = all_g

    major_g = [idx for idx in all_g if phases[idx].duration >= 15]
    if not major_g:
      major_g = all_g
    tls_green_phases[tls] = major_g

    # INDIAN APPROACH-BASED WEIGHTS:
    # A phase's true discharge weight for Road (e_id) is the MEAN green open-fraction across all links of Road (e_id).
    p_edge_weights = {}
    for p_idx in all_g:
      st = phases[p_idx].state
      ew_accum = {}
      for i in range(min(len(lanes), len(st))):
        e_id = lanes[i].rsplit("_", 1)[0]
        ch = st[i]
        w_val = 1.0 if ch == "G" else (0.45 if ch == "g" else 0.0)
        ew_accum.setdefault(e_id, []).append(w_val)
      p_edge_weights[p_idx] = {
          e_id: float(np.mean(vals)) for e_id, vals in ew_accum.items()
      }
    tls_phase_edge_weights[tls] = p_edge_weights

    traci.trafficlight.setPhase(tls, major_g[0])
    traci.trafficlight.setPhaseDuration(tls, 10000)

  timeline_logs = []
  node_logs = []
  cumulative_arrived = 0
  green_wave_switches = 0

  try:
    for step in range(1, sim_duration + 1):
      traci.simulationStep()
      cumulative_arrived += traci.simulation.getArrivedNumber()

      # 1. INDIAN APPROACH-BASED EMERGENCY VEHICLE PREEMPTION (Flushes whole road arm where ambulance is)
      if evp_enabled and step % 2 == 0:
        for tls in tls_ids:
          inc_edges = incoming_edges_map[tls]
          cur_p = traci.trafficlight.getPhase(tls)
          p_edge_weights = tls_phase_edge_weights[tls]

          amb_edges = set()
          max_amb_wait = 0.0
          for e_id in inc_edges:
            for vid in traci.edge.getLastStepVehicleIDs(e_id):
              if traci.vehicle.getTypeID(vid) == "ambulance":
                amb_edges.add(e_id)
                vw = traci.vehicle.getWaitingTime(vid)
                if vw > max_amb_wait:
                  max_amb_wait = vw

          if amb_edges:
            best_p = cur_p
            best_amb_score = -1.0
            cur_amb_score = 0.0

            for p_idx in tls_all_green_phases[tls]:
              ew_map = p_edge_weights[p_idx]
              score = sum(100.0 * ew_map.get(e_id, 0.0) for e_id in amb_edges)
              if p_idx == cur_p:
                cur_amb_score = score
              if score > best_amb_score:
                best_amb_score = score
                best_p = p_idx

            if best_p != cur_p and best_amb_score > cur_amb_score:
              traci.trafficlight.setPhase(tls, best_p)
              traci.trafficlight.setPhaseDuration(tls, 10000)
              if best_p in tls_green_phases[tls]:
                current_green_idx[tls] = tls_green_phases[tls].index(best_p)
              last_switch_time[tls] = step
              green_wave_switches += 1
            elif max_amb_wait >= 8.0 and (step - last_switch_time[tls] >= 6):
              cand_phases = [
                  p_idx
                  for p_idx in tls_all_green_phases[tls]
                  if p_idx != cur_p
                  and any(
                      p_edge_weights[p_idx].get(e_id, 0.0) > 0.0
                      for e_id in amb_edges
                  )
              ]
              if cand_phases:
                nxt_p = cand_phases[0]
                traci.trafficlight.setPhase(tls, nxt_p)
                traci.trafficlight.setPhaseDuration(tls, 10000)
                last_switch_time[tls] = step
                green_wave_switches += 1

      # 2. EVERY 5 SECONDS: COLLECT ROAD-LEVEL (EDGE-LEVEL) METRICS & RUN SIGNAL CONTROLLERS
      if step % 5 == 0:
        active_veh_count = traci.vehicle.getIDCount()
        regime_id, regime_name = get_tod_regime(step)
        t_sin = math.sin(2.0 * math.pi * step / 1200.0)
        t_cos = math.cos(2.0 * math.pi * step / 1200.0)

        edge_halted, edge_moving, edge_wait, edge_max_wait, edge_amb = (
            {},
            {},
            {},
            {},
            {},
        )
        amb_wait_list = []

        # Collect all traffic metrics strictly at the Road/Approach (Edge) level
        for eid in edge_nodes:
          vids = traci.edge.getLastStepVehicleIDs(eid)
          if not vids:
            edge_halted[eid] = 0.0
            edge_moving[eid] = 0.0
            edge_wait[eid] = 0.0
            edge_max_wait[eid] = 0.0
            edge_amb[eid] = 0
            continue
          h_pcu, m_pcu, w_s, max_w, amb = 0.0, 0.0, 0.0, 0.0, 0
          halted_count = 0
          for vid in vids:
            vtype = traci.vehicle.getTypeID(vid)
            w = PCU_WEIGHTS.get(vtype, 1.0)
            vw = traci.vehicle.getWaitingTime(vid)
            if vw > max_w:
              max_w = vw
            if vtype == "ambulance":
              amb = 1
              amb_wait_list.append(vw)
            if traci.vehicle.getSpeed(vid) < 0.5:
              h_pcu += w
              w_s += vw * w
              halted_count += 1
            else:
              m_pcu += w
          edge_halted[eid] = h_pcu
          edge_moving[eid] = m_pcu
          # PCU-weighted halted delay so queues held at red lights accurately reflect wait burden
          edge_wait[eid] = w_s / max(len(vids), 1)
          edge_max_wait[eid] = max_w
          edge_amb[eid] = amb

        batch_rows = []
        tls_metrics = {}
        for tls in tls_ids:
          inc = incoming_edges_map[tls]
          h_tot = sum(edge_halted.get(e, 0.0) for e in inc)
          m_tot = sum(edge_moving.get(e, 0.0) for e in inc)
          w_avg = sum(edge_wait.get(e, 0.0) for e in inc) / max(len(inc), 1)
          amb_flag = 1 if any(edge_amb.get(e, 0) == 1 for e in inc) else 0
          nbr_wave = sum(
              edge_moving.get(e, 0.0) + edge_halted.get(e, 0.0)
              for e in upstream_edges_per_tls[tls]
          )
          h_tod = tod_means.get((str(tls), regime_id), 10.0)

          tls_metrics[tls] = (
              h_tot,
              m_tot,
              nbr_wave,
              w_avg,
              amb_flag,
              h_tod,
          )
          if algo_mode == "predictive_ml" and ml_model is not None:
            batch_rows.append([
                node_mapping.get(str(tls), 0),
                regime_id,
                t_sin,
                t_cos,
                h_tod,
                neighbors_count[tls],
                h_tot,
                m_tot,
                nbr_wave,
                w_avg,
            ])

        if algo_mode == "predictive_ml" and ml_model is not None:
          X_live = pd.DataFrame(batch_rows, columns=feature_cols)
          preds_30s = ml_model.predict(X_live)
        else:
          preds_30s = np.zeros(len(tls_ids))

        # Apply the selected Indian Approach-Based Traffic Control Algorithm across all 43 intersections
        for idx, tls in enumerate(tls_ids):
          h_tot, m_tot, nbr_wave, w_avg, amb_flag, h_tod = tls_metrics[tls]
          pred_30s = max(0.0, float(preds_30s[idx]))
          g_phases = tls_green_phases[tls]
          p_edge_weights = tls_phase_edge_weights[tls]
          inc_edges = incoming_edges_map[tls]
          elapsed = step - last_switch_time[tls]

          # Skip normal switching if EVP is actively holding green for an ambulance right now
          if evp_enabled and amb_flag == 1:
            pass

          # Algorithm A: Fixed-Time Signal (Rigid 50s Fixed Phase Cycle)
          elif algo_mode == "fixed":
            if elapsed >= 50:
              next_i = (current_green_idx[tls] + 1) % len(g_phases)
              traci.trafficlight.setPhase(tls, g_phases[next_i])
              traci.trafficlight.setPhaseDuration(tls, 10000)
              current_green_idx[tls] = next_i
              last_switch_time[tls] = step

          # Algorithm B: Isolated Approach-Based Reactive
          # Sluggish 20s polling, raw halted PCU only (no wait multiplier, no starvation rescue, no moving flow, high hysteresis)
          elif algo_mode == "reactive":
            if step % 20 == 0 and elapsed >= 20:
              best_i = current_green_idx[tls]
              best_q = -1.0
              cur_q = 0.0

              for g_i, p_idx in enumerate(g_phases):
                ew_map = p_edge_weights[p_idx]
                q_score = 0.0
                for e_id in inc_edges:
                  w_edge = ew_map.get(e_id, 0.0)
                  if w_edge < 0.35:
                    continue
                  q_e = edge_halted.get(e_id, 0.0)
                  # Pure halted PCU mass only (no wait-time urgency, no U_move, no ML)
                  q_score += w_edge * q_e

                if g_i == current_green_idx[tls]:
                  cur_q = q_score
                if q_score > best_q:
                  best_q = q_score
                  best_i = g_i

              # Sluggish hardware switching threshold (requires 1.35x + 2.0 PCU or >= 40s forced cap)
              if best_i != current_green_idx[tls] and (
                  best_q > cur_q * 1.35 + 2.00
                  or (elapsed >= 40 and best_q > 0.50)
              ):
                traci.trafficlight.setPhase(tls, g_phases[best_i])
                traci.trafficlight.setPhaseDuration(tls, 10000)
                current_green_idx[tls] = best_i
                last_switch_time[tls] = step

          # Algorithm C: Proposed Approach-Based Predictive ML + Neighbor Wave + History + Fast Anti-Starvation (>=10s)
          elif algo_mode == "predictive_ml":
            if elapsed >= 5:
              tot_hist = (
                  sum(edge_tod_means.get((e, regime_id), 1.0) for e in inc_edges)
                  + 1e-5
              )

              best_i = current_green_idx[tls]
              best_pressure = -1.0
              cur_pressure = 0.0

              for g_i, p_idx in enumerate(g_phases):
                ew_map = p_edge_weights[p_idx]
                pressure = 0.0
                for e_id in inc_edges:
                  w_edge = ew_map.get(e_id, 0.0)
                  if w_edge < 0.35:
                    continue
                  q_e = edge_halted.get(e_id, 0.0)
                  f_e = edge_moving.get(e_id, 0.0)
                  wmax_e = edge_max_wait.get(e_id, 0.0)

                  if q_e > 0.0 and wmax_e >= 10.0:
                    starve_bonus = 50.0 + 5.0 * (wmax_e - 10.0)
                  else:
                    starve_bonus = 0.0

                  q_urgency = q_e * (1.0 + 0.35 * wmax_e)

                  if (q_e + f_e) > 0.0:
                    dir_share = (
                        edge_tod_means.get((e_id, regime_id), 1.0) / tot_hist
                    )
                    e_pred_30s = pred_30s * dir_share
                    e_hist_tod = h_tod * dir_share
                    e_nbr_wave = sum(
                        edge_moving.get(ue, 0.0)
                        for ue in upstream_edge_by_inc.get(e_id, [])
                    )
                    proactive = (
                        1.40 * f_e
                        + 0.25 * min(e_nbr_wave, 15.0)
                        + 0.25 * min(e_pred_30s, 15.0)
                        + 0.15 * min(e_hist_tod, 15.0)
                    )
                  else:
                    proactive = 0.0

                  pressure += w_edge * (starve_bonus + q_urgency + proactive)

                if g_i == current_green_idx[tls]:
                  cur_pressure = pressure
                if pressure > best_pressure:
                  best_pressure = pressure
                  best_i = g_i

              if best_i != current_green_idx[tls] and (
                  best_pressure > cur_pressure * 1.05 + 0.15
                  or (cur_pressure == 0.0 and best_pressure > 0.0)
                  or (elapsed >= 15 and best_pressure > 0.0)
              ):
                traci.trafficlight.setPhase(tls, g_phases[best_i])
                traci.trafficlight.setPhaseDuration(tls, 10000)
                current_green_idx[tls] = best_i
                last_switch_time[tls] = step

          node_logs.append({
              "time_sec": step,
              "intersection_id": str(tls),
              "tod_regime": regime_name,
              "halted_pcu": round(h_tot, 2),
              "moving_pcu": round(m_tot, 2),
              "neighbor_wave_pcu": round(nbr_wave, 2),
              "historical_tod_pcu": round(h_tod, 2),
              "predicted_30s_pcu": round(pred_30s, 2),
              "wait_sec": round(w_avg, 2),
          })

        city_wait = float(np.mean([m[3] for m in tls_metrics.values()]))
        city_halted = float(np.mean([m[0] for m in tls_metrics.values()]))
        amb_wait = float(np.mean(amb_wait_list)) if amb_wait_list else 0.0

        rec = {
            "time_sec": step,
            "tod_regime": regime_name,
            "active_vehicles": active_veh_count,
            "completed_trips": cumulative_arrived,
            "city_avg_wait_sec": round(city_wait, 2),
            "city_avg_halted_pcu": round(city_halted, 2),
            "ambulance_avg_wait_sec": round(amb_wait, 2),
            "green_wave_switches": green_wave_switches,
        }
        timeline_logs.append(rec)

        if step_callback is not None:
          step_callback(rec, step, sim_duration)
  finally:
    try:
      traci.close()
    except Exception:
      pass

  tl_df = pd.DataFrame(timeline_logs)
  nd_df = pd.DataFrame(node_logs)

  tag = f"{algo_mode}_evp_{int(evp_enabled)}"
  tl_df.to_csv(
      os.path.join(BASE_DIR, "data", f"timeline_{tag}.csv"), index=False
  )

  if not nd_df.empty:
    summary_df = (
        nd_df.groupby("intersection_id")
        .agg(
            mean_halted_pcu=("halted_pcu", "mean"),
            max_halted_pcu=("halted_pcu", "max"),
            mean_neighbor_wave_pcu=("neighbor_wave_pcu", "mean"),
            mean_historical_pcu=("historical_tod_pcu", "mean"),
            mean_predicted_30s_pcu=("predicted_30s_pcu", "mean"),
            mean_wait_sec=("wait_sec", "mean"),
        )
        .sort_values(by="mean_halted_pcu", ascending=False)
    )
    summary_df.to_csv(os.path.join(BASE_DIR, "data", f"node_summary_{tag}.csv"))
  else:
    summary_df = pd.DataFrame()

  return tl_df, summary_df
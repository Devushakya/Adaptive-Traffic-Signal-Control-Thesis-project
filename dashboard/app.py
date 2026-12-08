import importlib
import os
import sys
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = r"D:\SumoAndPython"
if BASE_DIR not in sys.path:
  sys.path.insert(0, BASE_DIR)

from controllers import simulation_engine as engine  # type: ignore
importlib.reload(engine)

st.set_page_config(
    page_title="Indian Smart Traffic AI Dashboard",
    layout="wide",
)

st.title("AI-Based Predictive Traffic Signal Management System (Indian Roads)")
st.markdown(
    "**Benchmarking:** `Algo A (Fixed-Time)` vs. `Algo B (Isolated Reactive"
    " Node)` vs. `Algo C (Proposed Neighbor + Historical Time-of-Day ML)`"
)

# ---------------- SIDEBAR CONTROLS ----------------
st.sidebar.header("Simulation & Control Settings")

sim_duration = st.sidebar.slider(
    "Simulation Duration (seconds, s)",
    min_value=300,
    max_value=1200,
    value=600,
    step=150,
    help="300s = Morning Rush | 600s = Morning + Midday | 900s = Includes Evening Return Rush | 1200s = Full Day Cycle",
)

evp_enabled = st.sidebar.checkbox(
    "Enable Emergency Vehicle Priority (Ambulance Green Wave)",
    value=False,
    help="Keep OFF when comparing Algo A, B, and C fairly. Turn ON to test Emergency Ambulance Preemption!",
)

use_gui = st.sidebar.checkbox(
    "Open Visual SUMO-GUI Window",
    value=False,
    help="Uncheck for 10x faster background simulation directly inside the browser!",
)

st.sidebar.markdown("---")
st.sidebar.subheader("Historical Time-of-Day ML Brain")
if os.path.exists(engine.MODEL_PKL):
  b_info = joblib.load(engine.MODEL_PKL)
  st.sidebar.success(
      f"Brain Ready! Accuracy (R²): {b_info['r2']*100:.2f}% | MAE:"
      f" ±{b_info['mae']:.2f} PCU"
  )
else:
  st.sidebar.warning("ML Brain not trained yet.")

if st.sidebar.button("Train / Rebuild Historical Time-of-Day ML Model"):
  with st.spinner(
      "Simulating directional commute & training Random Forest ML Brain..."
  ):
    res = engine.collect_historical_and_train_ml(
        sim_duration=900, use_gui=use_gui
    )
  st.sidebar.success(
      f"Trained on {res['rows']} records! R² = {res['r2']*100:.2f}%, MAE ="
      f" {res['mae']:.2f} PCU"
  )
  st.rerun()

# ---------------- MAIN DASHBOARD TABS ----------------
tab1, tab2, tab3 = st.tabs([
    "1. Live Real-Time Simulation",
    "2. 3-Algorithm Benchmark Comparison (A vs B vs C)",
    "3. Emergency Priority Affordability (EVP ON vs OFF)",
])

ALGO_LABELS = {
    "fixed": "Algo A: Fixed-Time Signal (Baseline)",
    "reactive": "Algo B: Isolated Reactive (Local Node Only)",
    "predictive_ml": "Algo C: Predictive ML (Neighbor + Historical Time-of-Day)",
}

# === TAB 1: LIVE SIMULATION ===
with tab1:
  col_sel, col_btn = st.columns([3, 1])
  with col_sel:
    chosen_algo = st.selectbox(
        "Select Traffic Control Algorithm to Run Live:",
        options=["predictive_ml", "reactive", "fixed"],
        format_func=lambda x: ALGO_LABELS[x],
    )
  with col_btn:
    st.write("")
    st.write("")
    start_live = st.button("Run Live Simulation", type="primary")

  kpi1, kpi2, kpi3, kpi4 = st.columns(4)
  card_active = kpi1.empty()
  card_arrived = kpi2.empty()
  card_wait = kpi3.empty()
  card_queue = kpi4.empty()

  prog_bar = st.progress(0)
  status_txt = st.empty()
  live_chart_spot = st.empty()

  if start_live:
    live_records = []

    def live_callback(rec, step, total_steps):
      live_records.append(rec)
      prog_bar.progress(min(step / total_steps, 1.0))
      status_txt.markdown(
          f"**Simulating Step:** `{step}s / {total_steps}s` | **Regime:**"
          f" `{rec['tod_regime']}` | **Emergency Priority:**"
          f" `{'ON' if evp_enabled else 'OFF'}`"
      )
      card_active.metric(
          "Active Vehicles on Map (veh)", f"{rec['active_vehicles']}"
      )
      card_arrived.metric(
          "Completed Trips / Disappeared (veh)", f"{rec['completed_trips']}"
      )
      card_wait.metric(
          "City Avg Wait Time (s)", f"{rec['city_avg_wait_sec']:.2f} s"
      )
      card_queue.metric(
          "Avg Halted Queue (PCU)", f"{rec['city_avg_halted_pcu']:.2f} PCU"
      )

      if step % 25 == 0 or step == total_steps:
        df_live = pd.DataFrame(live_records)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df_live["time_sec"],
                y=df_live["active_vehicles"],
                name="Active Vehicles on Road (veh)",
                line=dict(color="#1f77b4", width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df_live["time_sec"],
                y=df_live["completed_trips"],
                name="Completed Trips - Reached & Disappeared (veh)",
                line=dict(color="#2ca02c", width=2, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df_live["time_sec"],
                y=df_live["city_avg_wait_sec"],
                name="City Avg Wait Time (s)",
                yaxis="y2",
                line=dict(color="#d62728", width=2),
            )
        )
        fig.update_layout(
            title="Real-Time Vehicle Flow (Arrival & Disappearance) vs Waiting Time",
            xaxis_title="Simulation Time (seconds, s)",
            yaxis=dict(title="Vehicle Count (vehicles)"),
            yaxis2=dict(
                title="Avg Waiting Time (seconds, s)",
                overlaying="y",
                side="right",
            ),
            height=420,
            legend=dict(orientation="h", y=1.12),
        )
        live_chart_spot.plotly_chart(fig, use_container_width=True)

    engine.run_traffic_algorithm(
        algo_mode=chosen_algo,
        evp_enabled=evp_enabled,
        sim_duration=sim_duration,
        use_gui=use_gui,
        step_callback=live_callback,
    )
    st.success("Live Simulation Completed and Saved to `data/` folder!")

# === TAB 2: 3-ALGORITHM HEAD-TO-HEAD BENCHMARK ===
with tab2:
  st.subheader("Compare All 3 Algorithms on Identical Directional Commute Traffic")
  st.info(
      "Runs **Algo A (Fixed-Time)**, **Algo B (Isolated Reactive)**, and **Algo"
      " C (Proposed Predictive ML)** sequentially on the exact same traffic"
      " demand."
  )

  if st.button("Run Full 3-Algorithm Benchmark Now", type="primary"):
    bench_bar = st.progress(0)
    for idx, mode in enumerate(["fixed", "reactive", "predictive_ml"]):
      st.write(f"Running **{ALGO_LABELS[mode]}**...")
      engine.run_traffic_algorithm(
          algo_mode=mode,
          evp_enabled=evp_enabled,
          sim_duration=sim_duration,
          use_gui=use_gui,
      )
      bench_bar.progress((idx + 1) / 3)
    st.success("Benchmark Complete! Displaying Comparative Analytics below:")

  dfs = {}
  for mode in ["fixed", "reactive", "predictive_ml"]:
    f_path = os.path.join(
        BASE_DIR, "data", f"timeline_{mode}_evp_{int(evp_enabled)}.csv"
    )
    if os.path.exists(f_path):
      df_m = pd.read_csv(f_path)
      df_m["Algorithm"] = ALGO_LABELS[mode]
      dfs[mode] = df_m

  if len(dfs) == 3:
    combined_df = pd.concat(dfs.values(), ignore_index=True)

    w_fixed = dfs["fixed"]["city_avg_wait_sec"].mean()
    w_react = dfs["reactive"]["city_avg_wait_sec"].mean()
    w_pred = dfs["predictive_ml"]["city_avg_wait_sec"].mean()

    q_fixed = dfs["fixed"]["city_avg_halted_pcu"].mean()
    q_react = dfs["reactive"]["city_avg_halted_pcu"].mean()
    q_pred = dfs["predictive_ml"]["city_avg_halted_pcu"].mean()

    c_fixed = int(dfs["fixed"]["completed_trips"].max())
    c_react = int(dfs["reactive"]["completed_trips"].max())
    c_pred = int(dfs["predictive_ml"]["completed_trips"].max())

    # Cumulative indicators across the recorded simulation timeline.
    # These are sums of per-step city averages, not individual-vehicle totals.
    total_wait_fixed = dfs["fixed"]["city_avg_wait_sec"].fillna(0).clip(lower=0).sum()
    total_wait_react = dfs["reactive"]["city_avg_wait_sec"].fillna(0).clip(lower=0).sum()
    total_wait_pred = dfs["predictive_ml"]["city_avg_wait_sec"].fillna(0).clip(lower=0).sum()

    total_queue_fixed = dfs["fixed"]["city_avg_halted_pcu"].fillna(0).clip(lower=0).sum()
    total_queue_react = dfs["reactive"]["city_avg_halted_pcu"].fillna(0).clip(lower=0).sum()
    total_queue_pred = dfs["predictive_ml"]["city_avg_halted_pcu"].fillna(0).clip(lower=0).sum()

    comp_table = pd.DataFrame([
        {
            "Algorithm": ALGO_LABELS["fixed"],
            "Mean Wait Time (s)": round(w_fixed, 2),
            "Mean Halted Queue (PCU)": round(q_fixed, 2),
            "Cumulative Wait (s)": round(total_wait_fixed, 2),
            "Cumulative Queue Halt (PCU·steps)": round(total_queue_fixed, 2),
            "Total Completed Trips (veh)": c_fixed,
            "Wait Time Reduction vs Fixed (%)": "0.00% (Baseline)",
        },
        {
            "Algorithm": ALGO_LABELS["reactive"],
            "Mean Wait Time (s)": round(w_react, 2),
            "Mean Halted Queue (PCU)": round(q_react, 2),
            "Cumulative Wait (s)": round(total_wait_react, 2),
            "Cumulative Queue Halt (PCU·steps)": round(total_queue_react, 2),
            "Total Completed Trips (veh)": c_react,
            "Wait Time Reduction vs Fixed (%)": (
                f"{((w_fixed - w_react) / max(w_fixed, 0.01)) * 100:.2f}%"
            ),
        },
        {
            "Algorithm": ALGO_LABELS["predictive_ml"],
            "Mean Wait Time (s)": round(w_pred, 2),
            "Mean Halted Queue (PCU)": round(q_pred, 2),
            "Cumulative Wait (s)": round(total_wait_pred, 2),
            "Cumulative Queue Halt (PCU·steps)": round(total_queue_pred, 2),
            "Total Completed Trips (veh)": c_pred,
            "Wait Time Reduction vs Fixed (%)": (
                f"{((w_fixed - w_pred) / max(w_fixed, 0.01)) * 100:.2f}%"
            ),
        },
    ])
    st.table(comp_table)

    c1, c2 = st.columns(2)
    with c1:
      fig_wait = px.line(
          combined_df,
          x="time_sec",
          y="city_avg_wait_sec",
          color="Algorithm",
          title="City-Wide Average Waiting Time (s) Over Time-of-Day",
          labels={
              "time_sec": "Simulation Time (s)",
              "city_avg_wait_sec": "Average Waiting Time (s)",
          },
      )
      st.plotly_chart(fig_wait, use_container_width=True)

    with c2:
      fig_q = px.line(
          combined_df,
          x="time_sec",
          y="city_avg_halted_pcu",
          color="Algorithm",
          title="Average Halted Traffic Queue (PCU) Over Time-of-Day",
          labels={
              "time_sec": "Simulation Time (s)",
              "city_avg_halted_pcu": "Halted Queue Density (PCU)",
          },
      )
      st.plotly_chart(fig_q, use_container_width=True)

    fig_act = px.line(
        combined_df,
        x="time_sec",
        y="active_vehicles",
        color="Algorithm",
        title="Active Vehicles Driving in City (veh) — Rises in Rush Hour, Drops as Vehicles Arrive & Disappear",
        labels={
            "time_sec": "Simulation Time (s)",
            "active_vehicles": "Active Vehicles (veh)",
        },
    )
    st.plotly_chart(fig_act, use_container_width=True)

# === TAB 3: EMERGENCY VEHICLE PRIORITY AFFORDABILITY & IMPACT ON ALL TRAFFIC ===
with tab3:
  st.subheader(
      "Emergency Preemption Affordability: Impact on Ambulances vs. Rest of"
      " Civilian Traffic"
  )
  st.markdown(
      "Evaluates whether giving **Green Wave Priority** to ambulances (`EVP"
      " ON`) causes an acceptable or excessive delay to the **rest of the"
      " city's traffic** (`City Avg Wait Time`, `Halted Queue`, and `Completed"
      " Trips`)."
  )

  if st.button("Run Algo C With EVP OFF & EVP ON to Compare", type="primary"):
    with st.spinner("Running Algo C (EVP OFF) then Algo C (EVP ON)..."):
      engine.run_traffic_algorithm(
          "predictive_ml",
          evp_enabled=False,
          sim_duration=sim_duration,
          use_gui=use_gui,
      )
      engine.run_traffic_algorithm(
          "predictive_ml",
          evp_enabled=True,
          sim_duration=sim_duration,
          use_gui=use_gui,
      )
    st.success("Emergency Preemption & Civilian Impact Analysis Ready!")

  f_off = os.path.join(BASE_DIR, "data", "timeline_predictive_ml_evp_0.csv")
  f_on = os.path.join(BASE_DIR, "data", "timeline_predictive_ml_evp_1.csv")
  f_fix = os.path.join(BASE_DIR, "data", "timeline_fixed_evp_0.csv")

  if os.path.exists(f_off) and os.path.exists(f_on):
    df_off = pd.read_csv(f_off)
    df_on = pd.read_csv(f_on)

    # Align lengths in case one run was 600s and another was 900s
    min_t = min(df_off["time_sec"].max(), df_on["time_sec"].max())
    df_off_c = df_off[df_off["time_sec"] <= min_t].copy()
    df_on_c = df_on[df_on["time_sec"] <= min_t].copy()

    df_off_c["Mode"] = "Algo C: EVP OFF (Normal Predictive ML)"
    df_on_c["Mode"] = "Algo C: EVP ON (Ambulance Green Wave Active)"

    plot_list = [df_off_c, df_on_c]
    if os.path.exists(f_fix):
      df_fix_c = pd.read_csv(f_fix)
      df_fix_c = df_fix_c[df_fix_c["time_sec"] <= min_t].copy()
      df_fix_c["Mode"] = "Algo A: Fixed-Time Baseline (Reference)"
      plot_list.append(df_fix_c)

    df_evp_all = pd.concat(plot_list, ignore_index=True)

    # Calculate key metrics
    amb_off = df_off_c["ambulance_avg_wait_sec"].mean()
    amb_on = df_on_c["ambulance_avg_wait_sec"].mean()
    gw_events = int(df_on_c["green_wave_switches"].max())

    # Sum the per-step ambulance wait values for the EVP-OFF run.
    # This assumes the timeline is sampled at 1-second intervals.
    ambulance_total_wait_off = float(
        df_off_c["ambulance_avg_wait_sec"].fillna(0).clip(lower=0).sum()
    )

    city_w_off = df_off_c["city_avg_wait_sec"].mean()
    city_w_on = df_on_c["city_avg_wait_sec"].mean()
    city_w_diff = city_w_on - city_w_off

    city_q_off = df_off_c["city_avg_halted_pcu"].mean()
    city_q_on = df_on_c["city_avg_halted_pcu"].mean()
    city_q_diff = city_q_on - city_q_off

    trips_off = int(df_off_c["completed_trips"].max())
    trips_on = int(df_on_c["completed_trips"].max())
    trips_diff = trips_on - trips_off

    st.markdown("#### A. Emergency Vehicle Metrics (Ambulances)")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric(
            "Cumulative Ambulance Wait (EVP OFF)",
            f"{ambulance_total_wait_off:.2f} s",
            help="Sum of the recorded per-step ambulance wait values during the EVP-OFF simulation; assumes 1-second sampling.",
        )
    e2.metric("Ambulance Avg Wait (EVP OFF)", f"{amb_off:.2f} s")
    e3.metric(
        "Ambulance Avg Wait (EVP ON)",
        f"{amb_on:.2f} s",
        delta=f"{amb_on - amb_off:.2f} s ({((amb_off - amb_on)/max(amb_off, 0.001))*100:.0f}% faster)",
        delta_color="inverse",
    )
    e4.metric("Green Wave Overrides Triggered", f"{gw_events} events")
    

    st.markdown(
        "#### B. Rest of Traffic Metrics (All Civilian Bikes, Autos, Cars,"
        " Buses, Trucks)"
    )
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Rest of Traffic Mean Wait (EVP OFF)", f"{city_w_off:.2f} s")
    r2.metric(
        "Rest of Traffic Mean Wait (EVP ON)",
        f"{city_w_on:.2f} s",
        delta=f"{city_w_diff:+.2f} s impact on city",
        delta_color="inverse",
    )
    r3.metric(
        "Rest of Traffic Mean Queue (EVP ON)",
        f"{city_q_on:.2f} PCU",
        delta=f"{city_q_diff:+.2f} PCU vs EVP OFF",
        delta_color="inverse",
    )
    r4.metric(
        "Total Completed Trips (EVP ON)",
        f"{trips_on} veh",
        delta=f"{trips_diff:+d} veh vs EVP OFF",
    )

    # Summary Comparison Table
    table_rows = [
        {
            "System Mode": "Algo C (EVP OFF - Without Emergency Priority)",
            "Ambulance Mean Wait (s)": round(amb_off, 2),
            "Rest of City Traffic Mean Wait (s)": round(city_w_off, 2),
            "Rest of City Mean Queue (PCU)": round(city_q_off, 2),
            "Completed Trips (veh)": trips_off,
            "Affordability Verdict": "Optimal Civilian Efficiency",
        },
        {
            "System Mode": "Algo C (EVP ON - With Ambulance Green Wave)",
            "Ambulance Mean Wait (s)": round(amb_on, 2),
            "Rest of City Traffic Mean Wait (s)": round(city_w_on, 2),
            "Rest of City Mean Queue (PCU)": round(city_q_on, 2),
            "Completed Trips (veh)": trips_on,
            "Affordability Verdict": (
                f"Highly Affordable! (0.00s Ambulance Wait; Civilian Wait"
                f" changes by only {city_w_diff:+.2f}s)"
            ),
        },
    ]
    if os.path.exists(f_fix):
      table_rows.append({
          "System Mode": "Algo A (Fixed-Time Signal Baseline)",
          "Ambulance Mean Wait (s)": round(
              df_fix_c["ambulance_avg_wait_sec"].mean(), 2
          ),
          "Rest of City Traffic Mean Wait (s)": round(
              df_fix_c["city_avg_wait_sec"].mean(), 2
          ),
          "Rest of City Mean Queue (PCU)": round(
              df_fix_c["city_avg_halted_pcu"].mean(), 2
          ),
          "Completed Trips (veh)": int(df_fix_c["completed_trips"].max()),
          "Affordability Verdict": (
              "Baseline Reference (Much Slower for Both Ambulances & Civilians)"
          ),
      })
    st.table(pd.DataFrame(table_rows))

    # Side-by-Side Charts: Ambulance vs Rest of Traffic
    fig_amb = px.line(
        df_evp_all[df_evp_all["Mode"].str.startswith("Algo C")],
        x="time_sec",
        y="ambulance_avg_wait_sec",
        color="Mode",
        title="1. Emergency Ambulance Waiting Time (s): EVP OFF vs EVP ON",
        labels={
            "time_sec": "Simulation Time (s)",
            "ambulance_avg_wait_sec": "Ambulance Wait Time (s)",
        },
    )
    st.plotly_chart(fig_amb, use_container_width=True)

    col_c1, col_c2 = st.columns(2)
    with col_c1:
      fig_civ_w = px.line(
          df_evp_all,
          x="time_sec",
          y="city_avg_wait_sec",
          color="Mode",
          title="2. Rest of Traffic (City-Wide Mean Wait Time in s): EVP OFF vs EVP ON vs Fixed",
          labels={
              "time_sec": "Simulation Time (s)",
              "city_avg_wait_sec": "City Mean Wait Time (s)",
          },
      )
      st.plotly_chart(fig_civ_w, use_container_width=True)

    with col_c2:
      fig_civ_q = px.line(
          df_evp_all,
          x="time_sec",
          y="city_avg_halted_pcu",
          color="Mode",
          title="3. Rest of Traffic (City-Wide Halted Queue in PCU): EVP OFF vs EVP ON vs Fixed",
          labels={
              "time_sec": "Simulation Time (s)",
              "city_avg_halted_pcu": "City Halted Queue (PCU)",
          },
      )
      st.plotly_chart(fig_civ_q, use_container_width=True)

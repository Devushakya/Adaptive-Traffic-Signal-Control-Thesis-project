# Adaptive Traffic Signal Control for Heterogeneous Indian Traffic

### Fine-tuned YOLO · Spatio-temporal forecasting · Predictive signal control

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![YOLO](https://img.shields.io/badge/Computer%20Vision-YOLO-2563EB) ![Random Forest](https://img.shields.io/badge/ML-Random%20Forest-16A34A) ![SUMO](https://img.shields.io/badge/Simulation-SUMO-orange) ![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue)

**M.Tech thesis research | IIT (ISM) Dhanbad | November 2026**  
**Author:** Devesh Shakya · **Supervisor:** Prof. Sachin Tripathi  
Department of Computer Science and Engineering

## Overview

Indian urban intersections carry heterogeneous traffic with weak lane discipline. Conventional fixed-time signals cannot adapt to changing directional demand, while isolated reactive systems respond primarily to existing queues. This research proposes an approach-based controller combining Indian vehicle recognition, Passenger Car Unit (PCU) weighting, 30-second traffic forecasting, and emergency vehicle preemption.

| Cumulative waiting reduction | Mean halted queue reduction | Forecast test R² | Additional completed trips |
| :---: | :---: | :---: | :---: |
| **95.14%** | **~87.2%** | **0.8952** | **125** |

> Results are from a synthetic SUMO experiment, not a field deployment. YOLO perception and signal control were evaluated separately; live CCTV integration is future work.

## Contents

- [System architecture](#system-architecture)
- [Vehicle detection](#vehicle-detection)
- [PCU weighting](#pcu-weighting)
- [Spatio-temporal forecasting](#spatio-temporal-forecasting)
- [Predictive signal control](#predictive-signal-control)
- [Simulation and benchmark results](#simulation-and-benchmark-results)
- [Emergency vehicle preemption](#emergency-vehicle-preemption)
- [Reproduction guide](#reproduction-guide)
- [Limitations and future work](#limitations-and-future-work)
- [References](#references)

## System architecture

![Proposed perception-to-control architecture](assets/architecture.png)

The proposed pipeline converts camera observations into vehicle categories and PCU loads, combines local, upstream and historical information, predicts future demand, and selects admissible signal phases. In the evaluated controller, SUMO/TraCI supplies the vehicle-level measurements in place of live camera observations.

```mermaid
flowchart TD
    A[Roadside CCTV - proposed] -.-> B[Fine-tuned YOLO]
    B -.-> C[Vehicle tracking and PCU estimation - proposed integration]
    S[SUMO and TraCI - evaluated] --> D[Halted and moving PCU loads]
    C -.-> D
    D --> E[Local and upstream features]
    H[Historical demand and time encoding] --> F[Random Forest - 30 second forecast]
    E --> F
    F --> G[Approach-level phase scoring]
    D --> G
    G --> I[Hysteresis and minimum green constraints]
    J[Ambulance scan every 2 seconds] --> K{Emergency present?}
    I --> K
    K -->|Yes| L[Emergency phase override]
    K -->|No| M[Normal phase decision]
    L --> N[Signal actuation in SUMO]
    M --> N
    N --> S
```

## Vehicle detection

The YOLO detector was fine-tuned using UVH-26, an Indian traffic dataset containing **26,646 CCTV frames**, approximately **1.8 million annotations**, and **14 vehicle classes**. Generic COCO labels do not separately represent several common Indian vehicle categories.

![Before and after YOLO fine-tuning](assets/yolo-comparison.png)

*Same frame before (left) and after (right) fine-tuning. The fine-tuned detector better distinguishes auto-rickshaws, vans and hatchbacks in this example.*

| Class | AP@0.5 | Class | AP@0.5 |
|---|---:|---|---:|
| Three-wheeler | 0.902 | Sedan | 0.614 |
| Two-wheeler | 0.881 | Bicycle | 0.586 |
| Bus | 0.801 | SUV | 0.515 |
| LCV | 0.720 | MUV | 0.461 |
| Tempo-traveller | 0.717 | Van | 0.414 |
| Truck | 0.691 | Mini-bus | 0.249 |
| Hatchback | 0.649 | Others | 0.035 |

**Overall mAP@0.5: 0.588.** Aggregate peak F1 increased from approximately 0.30 to 0.57. Mini-bus and Others remain challenging.

### Precision–recall curves

![Precision recall before and after fine-tuning](assets/precision-recall.png)

### F1–confidence curves

![F1 confidence before and after fine-tuning](assets/f1-confidence.png)

## PCU weighting

Rather than treating all vehicles equally, the controller estimates road-space demand using the following simulation weights.

| Vehicle | PCU |
|---|---:|
| Two-wheeler | 0.5 |
| Car | 1.0 |
| Three-wheeler | 1.0 |
| Ambulance | 1.5 |
| Bus | 3.0 |
| Truck | 3.0 |

$$L(e)=\sum_{v\in e} w_v$$

Ten motorcycles correspond to 5 PCU, whereas ten buses correspond to 30 PCU. Vehicles moving below 0.5 m/s are classified as halted; the remainder are classified as approaching. Field calibration and a complete class-to-PCU mapping remain necessary.

## Spatio-temporal forecasting

![Random Forest feature architecture](assets/forecasting.png)

A 100-tree Random Forest Regressor predicts intersection-level PCU load 30 seconds ahead. Observations are sampled every five seconds and paired with the actual load 30 seconds later.

| Feature | Meaning |
|---|---|
| ID | Intersection identifier |
| Tsin, Tcos | Cyclic time encoding |
| Htod | Historical time-of-day demand |
| Qhalt | Halted traffic in PCU |
| Fapp | Approaching traffic in PCU |
| Wnbr | Upstream traffic load in PCU |
| AvgWait | Average waiting time |

$$Y(t+30)=Q_{halt}(t+30)+F_{app}(t+30)$$

The predicted intersection load is allocated to incoming roads using historical directional demand shares. Upstream load represents traffic present on feeding roads, not a flow rate.

| Training and evaluation | Value |
|---|---:|
| Total samples | 7,482 |
| Training samples | 5,985 |
| Test samples | 1,497 |
| Test R² | 0.8952 |
| MAE | 1.4886 PCU |
| RMSE | 2.1350 PCU |
| Mean actual load | 5.7365 PCU |
| Batch inference (43 intersections) | 8.89 ms |
| Mean inference per intersection | 0.21 ms |

## Predictive signal control

The controller evaluates entire incoming roads instead of assuming dedicated turning lanes. Priority green, permissive green, and red/yellow links receive weights of 1.00, 0.45 and 0.00 respectively. Mean road weights below 0.35 are suppressed to avoid treating minor slip-lane service as full approach service.

$$P(p)=\sum_e w(p,e)[U_s+U_q+U_p]$$

| Component | Rule |
|---|---|
| Anti-starvation | `40 + 4(Wmax - 15)` if a halted queue exists and Wmax ≥ 15 s; otherwise zero |
| Stopped-queue urgency | `Qhalt × (1 + 0.25 × Wmax)` |
| Proactive urgency | `Fapp + 0.3 Wnbr + 0.4 Lforecast + 0.2 Htod` |
| Zero-waste gate | Proactive urgency is zero on an empty approach |
| Hysteresis | Switch only if `Pbest > 1.20 × Pcurrent + 10`, subject to minimum green |

Normal phase scoring and forecasting occur every 5 seconds. Safe clearance intervals and field transition validation are necessary before deployment.

## Simulation and benchmark results

![Synthetic SUMO network](assets/sumo-network.png)

The synthetic network contains **43 signalized intersections**, connects residential and commercial areas, and uses 0.7 m sub-lane lateral resolution. A 1,200-second simulation represents a compressed 16-hour active day.

| Simulation time | Traffic regime |
|---|---|
| 0–300 s | Morning rush (8–11 am) |
| 300–600 s | Midday (11 am–4 pm) |
| 600–900 s | Evening rush (4–8 pm) |
| 900–1,200 s | Night (8 pm–midnight) |

### Controller comparison

- **A — Fixed-time:** predefined 50-second phase sequence.
- **B — Isolated reactive:** local halted traffic and waiting time only.
- **C — Predictive:** local and upstream traffic, historical demand and forecast-based phase scoring.

| Metric | A: Fixed-time | B: Reactive | C: Predictive |
|---|---:|---:|---:|
| Mean waiting (s) | 4.02 | 2.28 | **0.21** |
| Mean halted queue (PCU) | 2.59 | 1.06 | **0.33** |
| Cumulative waiting (s) | 964.24 | 546.30 | **46.83** |
| Cumulative queue | 621.37 | 254.96 | **79.96** |
| Completed trips | 906 | 998 | **1,031** |
| Cumulative waiting reduction vs A | 0% | 43.34% | **95.14%** |

The cumulative waiting metric is an aggregate simulation measure, not individual trip delay.

### City-wide waiting time

![Mean waiting time comparison](assets/waiting-comparison.png)

### Halted queue density

![Queue density comparison](assets/queue-comparison.png)

### Time-dependent controller performance

<details>
<summary>Algorithm A — Fixed-time controller</summary>

![Fixed-time performance](assets/fixed-time.png)

</details>
<details>
<summary>Algorithm B — Isolated reactive controller</summary>

![Reactive controller performance](assets/reactive.png)

</details>
<details open>
<summary>Algorithm C — Predictive controller</summary>

![Predictive controller performance](assets/predictive.png)

</details>

The predictive controller maintained city-wide average waiting below one second for most of the simulation and completed 125 more trips than fixed-time control (~13.8% more).

## Emergency vehicle preemption

The emergency module scans incoming roads every two seconds and temporarily overrides normal scoring to prioritize ambulance-bearing approaches. An alternative serving phase is considered if an ambulance remains halted for at least eight seconds and the current green has lasted at least six seconds.

| Metric | EVP off | EVP on |
|---|---:|---:|
| Ambulance mean waiting (s) | 0.30 | **0.01** |
| Ambulance cumulative waiting (s) | 72.42 | **9.43** |
| Civilian mean waiting (s) | 0.20 | 0.44 |
| Civilian queue (PCU) | 0.33 | 0.43 |
| Completed trips | 1,031 | 1,027 |

EVP activated 80 times. Mean civilian waiting increased by 0.24 s and throughput decreased by four trips. The fixed-time ambulance mean waiting reference was 4.43 s.

![Ambulance waiting with and without EVP](assets/ambulance-wait.png)

![Civilian waiting comparison](assets/civilian-wait.png)

## Technology stack

| Component | Technology |
|---|---|
| Vehicle perception | Fine-tuned YOLO, UVH-26 |
| Forecasting | Random Forest Regressor |
| Traffic simulation | Eclipse SUMO |
| Simulation interface | Python TraCI |
| Decision logic | Approach-based predictive pressure and emergency override |

## Reproduction guide

The following describes the experimental workflow rather than verified executable commands. Exact script names, dependency versions, model weight locations and configuration paths must be checked against the repository source code.

1. Install Python and [Eclipse SUMO](https://sumo.dlr.de/docs/Downloads.php); configure the Python [TraCI interface](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html).
2. Obtain the [UVH-26 dataset and associated model resources](https://arxiv.org/abs/2511.02563) for perception experiments.
3. Configure the synthetic road network, traffic demand and PCU vehicle weights.
4. Collect simulation snapshots at five-second intervals and construct 30-second-ahead training targets.
5. Train the Random Forest and evaluate the held-out samples.
6. Run fixed-time, reactive and predictive controllers under the same network and demand conditions.
7. Repeat the predictive simulation with EVP off and on; compare delay, queue and completed-trip metrics.

The report does not specify the precise detector version, training hyperparameters, or repository entry points. These should be documented from the actual implementation before claiming full reproducibility.

## Limitations and future work

- [ ] Integrate YOLO with live CCTV, vehicle tracking, speed estimation and camera-derived PCU measurements.
- [ ] Evaluate actual road networks imported from OpenStreetMap and calibrate real traffic demand.
- [ ] Test independent simulation runs, random seeds, traffic intensities, layouts and sensor noise.
- [ ] Conduct ablation studies for forecasting, upstream information, hysteresis and anti-starvation.
- [ ] Validate safe signal transitions, fail-safe behavior and coordination with traffic authorities.
- [ ] Extend the monitoring dashboard for congestion and emergency response analysis.

The reported evaluation uses one demand scenario and an 80:20 sample split. Correlated traffic observations may limit generalization estimates.

## References

Selected research foundations (as cited in the thesis):

1. Sun et al. (2025). [Max-Pressure Controller Considering Phase Switching Loss](https://doi.org/10.3390/su17104492).
2. Liu and Gayah (2022). [A Novel Max Pressure Algorithm Based on Traffic Delay](https://arxiv.org/abs/2202.03290).
3. Navarro-Espinoza et al. (2022). [Traffic Flow Prediction for Smart Traffic Lights](https://doi.org/10.3390/technologies10010005).
4. [AI in Traffic Management](https://www.ijert.org/ai-in-traffic-management-predicting-congestion-patterns-and-optimization-signal-timing-in-mega-urban-project-ijertv15is043962) (2026).
5. Ting et al. (2021). [Revisiting Random Forests for Traffic Prediction](https://doi.org/10.1109/ITSC48978.2021.9564595).
6. Sharma et al. (2025). [Urban Vision Hackathon Dataset and Models](https://arxiv.org/abs/2511.02563).
7. Samad et al. (2026). [Effective Flow Ratio for Heterogeneous Traffic](https://doi.org/10.3390/bdcc10030080).
8. Ashkanani et al. (2025). [Self-Adaptive Traffic Signal System](https://doi.org/10.3390/inventions10010014).
9. Vlasceanu et al. (2026). [Inclusive and Adaptive Traffic Management](https://doi.org/10.3390/automation7010024).
10. Hu et al. (2026). [MPNNLight](https://doi.org/10.3390/electronics15081655).

## Acknowledgements

This research was carried out under the guidance of Prof. Sachin Tripathi at IIT (ISM) Dhanbad. Acknowledgements are extended to the UVH-26 researchers and the SUMO, TraCI and open-source ML communities.

All experimental figures and reported metrics in this README are taken from the November 2026 thesis report. The Mermaid diagram summarizes its proposed architecture and evaluated simulation workflow.

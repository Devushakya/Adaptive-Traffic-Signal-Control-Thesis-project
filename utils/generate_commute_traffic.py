import os
import random
import subprocess
import xml.etree.ElementTree as ET
import sumo

os.environ["SUMO_HOME"] = sumo.SUMO_HOME
random.seed(108)

base_dir = r"D:\SumoAndPython"
net_file = os.path.join(base_dir, "network", "random_indian_city.net.xml")
trips_file = os.path.join(base_dir, "network", "temp_commute_trips.xml")
rou_file = os.path.join(base_dir, "network", "bengaluru_commute.rou.xml")
cfg_file = os.path.join(base_dir, "network", "simulation.sumocfg")

duarouter = os.path.join(sumo.SUMO_HOME, "bin", "duarouter.exe")

# 1. Read node coordinates (x, y in meters) from our city map
net_tree = ET.parse(net_file)
root = net_tree.getroot()

node_coords = {}
for junc in root.findall("junction"):
  jid = junc.attrib["id"]
  if not jid.startswith(":"):
    node_coords[jid] = (float(junc.attrib["x"]), float(junc.attrib["y"]))

# 2. Classify roads into 3 City Zones along the Bottom-Left to Top-Right diagonal:
# Zone R (Residential - Bottom-Left), Zone M (Central Market), Zone C (Office IT Park - Top-Right)
edge_scores = []
for edge in root.findall("edge"):
  eid = edge.attrib["id"]
  if not eid.startswith(":"):
    u, v = edge.attrib["from"], edge.attrib["to"]
    if u in node_coords and v in node_coords:
      mx = (node_coords[u][0] + node_coords[v][0]) / 2.0
      my = (node_coords[u][1] + node_coords[v][1]) / 2.0
      diag_score = mx + my  # Position in meters (m) along SW -> NE axis
      edge_scores.append((diag_score, eid))

edge_scores.sort()
n_edges = len(edge_scores)
zone_R_residential = [
    e for _, e in edge_scores[: int(n_edges * 0.35)]
]  # Bottom-Left 35%
zone_M_market = [
    e for _, e in edge_scores[int(n_edges * 0.35) : int(n_edges * 0.65)]
]  # Middle 30%
zone_C_office = [
    e for _, e in edge_scores[int(n_edges * 0.65) :]
]  # Top-Right 35%
all_edges = [e for _, e in edge_scores]

print(
    f"Zoned City Map ({n_edges} roads): Residential={len(zone_R_residential)},"
    f" Market={len(zone_M_market)}, Office={len(zone_C_office)}"
)

# 3. Define UVH-26 Indian Vehicle Types + Emergency Ambulance
# Speeds in m/s, lengths/widths in meters (m)
vtypes = [
    ("two_wheeler", "motorcycle", 2.0, 0.8, 16.6, "0,255,255", "arbitrary", 40),
    ("three_wheeler", "passenger", 2.8, 1.4, 11.1, "255,255,0", "compact", 20),
    ("car", "passenger", 4.2, 1.8, 16.6, "50,150,255", "center", 25),
    ("bus", "bus", 10.5, 2.5, 11.1, "255,140,0", "center", 7),
    ("truck", "truck", 8.5, 2.5, 10.0, "180,100,255", "left", 6),
    ("ambulance", "emergency", 5.0, 2.0, 22.2, "255,0,0", "arbitrary", 2),
]

trips_root = ET.Element("routes")
for vid, vclass, length, width, speed, color, align, _ in vtypes:
  ET.SubElement(
      trips_root,
      "vType",
      attrib={
          "id": vid,
          "vClass": vclass,
          "length": str(length),
          "width": str(width),
          "maxSpeed": str(speed),
          "color": color,
          "latAlignment": align,
          "minGap": "0.5" if vid in ["two_wheeler", "three_wheeler"] else "1.2",
          "sigma": "0.4",
          "guiShape": (
              "motorcycle"
              if vid == "two_wheeler"
              else ("emergency" if vid == "ambulance" else vclass)
          ),
      },
  )

pop_types = [v[0] for v in vtypes]
pop_weights = [v[7] for v in vtypes]

# 4. Generate 1,200 seconds (20 mins) of Time-of-Day Directional Traffic
veh_id = 0
t = 0.0
while t < 1200.0:
  if t < 300.0:
    # Window 1 (8 AM - 11 AM): Morning Office Rush (75% Residential -> Office)
    gap = random.uniform(0.60, 0.90)
    if random.random() < 0.75:
      src, dst = random.choice(zone_R_residential), random.choice(zone_C_office)
    else:
      src, dst = random.sample(all_edges, 2)
  elif t < 600.0:
    # Window 2 (11 AM - 4 PM): Afternoon Balanced Lull
    gap = random.uniform(1.40, 2.20)
    src, dst = random.sample(all_edges, 2)
  elif t < 900.0:
    # Window 3 (4 PM - 8 PM): Evening Return Rush (75% Office -> Residential)
    gap = random.uniform(0.60, 0.90)
    if random.random() < 0.75:
      src, dst = random.choice(zone_C_office), random.choice(zone_R_residential)
    else:
      src, dst = random.sample(all_edges, 2)
  else:
    # Window 4 (8 PM - Midnight): Night Low Traffic
    gap = random.uniform(2.00, 3.00)
    src, dst = random.sample(all_edges, 2)

  t += gap
  if src == dst:
    continue

  vtype = random.choices(pop_types, weights=pop_weights, k=1)[0]
  ET.SubElement(
      trips_root,
      "trip",
      attrib={
          "id": f"veh_{veh_id}",
          "type": vtype,
          "depart": f"{t:.2f}",
          "from": src,
          "to": dst,
      },
  )
  veh_id += 1

ET.ElementTree(trips_root).write(trips_file)

# 5. Compute shortest routes via duarouter
subprocess.run(
    [
        duarouter,
        f"--net-file={net_file}",
        f"--route-files={trips_file}",
        f"--output-file={rou_file}",
        "--ignore-errors=true",
        "--no-warnings=true",
    ],
    check=True,
)

if os.path.exists(trips_file):
  os.remove(trips_file)

# 6. Save clean simulation.sumocfg inside network/
sumocfg_xml = """<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <input>
        <net-file value="random_indian_city.net.xml"/>
        <route-files value="bengaluru_commute.rou.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="1200"/>
    </time>
    <processing>
        <lateral-resolution value="0.7"/>
        <ignore-route-errors value="true"/>
        <time-to-teleport value="180"/>
    </processing>
</configuration>
"""
with open(cfg_file, "w") as f:
  f.write(sumocfg_xml)

print(
    f"SUCCESS! Generated {veh_id} directional commute trips in"
    " 'network/bengaluru_commute.rou.xml'!"
)
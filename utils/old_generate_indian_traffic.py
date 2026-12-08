import os
import random
import subprocess
import xml.etree.ElementTree as ET
import sumo

# Fix the SUMO_HOME warning automatically
os.environ["SUMO_HOME"] = sumo.SUMO_HOME

# Set random seed so traffic is reproducible
random.seed(42)

sumo_bin = os.path.join(sumo.SUMO_HOME, "bin")
duarouter = os.path.join(sumo_bin, "duarouter.exe")
sumo_gui = os.path.join(sumo_bin, "sumo-gui.exe")

# 1. Read all valid road names (edges) from our city map
net_tree = ET.parse("random_indian_city.net.xml")
edges = [
    e.attrib["id"]
    for e in net_tree.getroot().findall("edge")
    if not e.attrib["id"].startswith(":")  # Ignore internal intersection curves
]
print(f"Found {len(edges)} roads in your city map.")

# 2. Define Indian Vehicle Types (Matching your UVH-26 YOLO classes!)
# Fixed latAlignment to use valid SUMO 1.28 keywords ("arbitrary", "compact", "left", "center")
vtypes = [
    # id, vClass, length(m), width(m), maxSpeed(m/s), color, latAlignment, probability_weight
    (
        "two_wheeler",
        "motorcycle",
        2.0,
        0.8,
        16.6,
        "0,255,255",
        "arbitrary",
        40,
    ),  # Cyan Bikes (40%)
    (
        "three_wheeler",
        "passenger",
        2.8,
        1.4,
        11.1,
        "255,255,0",
        "compact",
        20,
    ),  # Yellow Autos (20%)
    (
        "car",
        "passenger",
        4.2,
        1.8,
        16.6,
        "50,150,255",
        "center",
        25,
    ),  # Blue Cars (25%)
    (
        "bus",
        "bus",
        10.5,
        2.5,
        11.1,
        "255,140,0",
        "center",
        7,
    ),  # Orange Buses (7%)
    (
        "truck",
        "truck",
        8.5,
        2.5,
        10.0,
        "180,100,255",
        "left",
        6,
    ),  # Purple Trucks (6%)
    (
        "ambulance",
        "emergency",
        5.0,
        2.0,
        22.2,
        "255,0,0",
        "arbitrary",
        2,
    ),  # Red Ambulance (2%)
]

trips_root = ET.Element("routes")

# Add vehicle definitions to XML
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
          "minGap": "0.5" if vid in ["two_wheeler", "three_wheeler"] else "1.5",
          "sigma": "0.5",
          "guiShape": (
              "motorcycle"
              if vid == "two_wheeler"
              else ("emergency" if vid == "ambulance" else vclass)
          ),
      },
  )

# 3. Generate ~1,800 vehicles over 1 hour (3600 seconds) with varying traffic rush!
pop_types = [v[0] for v in vtypes]
pop_weights = [v[7] for v in vtypes]

veh_id = 0
current_time = 0.0
while current_time < 3600:
  # Simulate traffic waves (busy rush in the middle, lighter at start/end)
  if 300 < current_time < 3000:
    step_gap = random.uniform(0.15, 0.35)  # Heavy Peak Hour Traffic!
  else:
    step_gap = random.uniform(0.4, 0.8)  # Normal Traffic

  current_time += step_gap
  chosen_type = random.choices(pop_types, weights=pop_weights, k=1)[0]
  start_edge, end_edge = random.sample(edges, 2)

  ET.SubElement(
      trips_root,
      "trip",
      attrib={
          "id": f"veh_{veh_id}",
          "type": chosen_type,
          "depart": f"{current_time:.2f}",
          "from": start_edge,
          "to": end_edge,
      },
  )
  veh_id += 1

ET.ElementTree(trips_root).write("indian_trips.xml")

# 4. Use SUMO's duarouter to calculate the shortest street path for every vehicle
subprocess.run(
    [
        duarouter,
        "--net-file=random_indian_city.net.xml",
        "--route-files=indian_trips.xml",
        "--output-file=indian_traffic.rou.xml",
        "--ignore-errors=true",
        "--no-warnings=true",
    ],
    check=True,
)

# 5. Create the Master Configuration File (indian_simulation.sumocfg)
sumocfg_content = """<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <input>
        <net-file value="random_indian_city.net.xml"/>
        <route-files value="indian_traffic.rou.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="3600"/>
    </time>
    <processing>
        <lateral-resolution value="0.7"/>
        <ignore-route-errors value="true"/>
        <time-to-teleport value="300"/>
    </processing>
</configuration>
"""
with open("indian_simulation.sumocfg", "w") as f:
  f.write(sumocfg_content)

print(f"\nSUCCESS! Generated {veh_id} Indian vehicles with Sublane behavior!")
subprocess.Popen([sumo_gui, "indian_simulation.sumocfg"])
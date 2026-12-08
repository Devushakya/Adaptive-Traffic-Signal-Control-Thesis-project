import math
import os
import subprocess
import xml.etree.ElementTree as ET
import sumo

# 1. Settings: Change SEED to any number if you want a different city shape!
SEED = 108
ITERATIONS = 48  # Increased from 25 -> makes the city ~50% larger

sumo_bin = os.path.join(sumo.SUMO_HOME, "bin")
netgenerate = os.path.join(sumo_bin, "netgenerate.exe")
netconvert = os.path.join(sumo_bin, "netconvert.exe")
sumo_gui = os.path.join(sumo_bin, "sumo-gui.exe")

# Step A: Generate raw larger random street network
subprocess.run(
    [
        netgenerate,
        "--rand",
        f"--rand.iterations={ITERATIONS}",
        "--rand.min-distance=150",
        "--rand.max-distance=300",
        "--rand.min-angle=42",
        "--rand.grid=false",
        "--rand.connectivity=0.95",
        f"--seed={SEED}",
        "--output-file=temp_raw.net.xml",
    ],
    check=True,
)

# Step B: Extract plain nodes (intersections) and edges (roads)
subprocess.run(
    [
        netconvert,
        "-s",
        "temp_raw.net.xml",
        "--plain-output-prefix=temp_plain",
    ],
    check=True,
)

# Step C: Load intersections and roads into Python
nodes = {}
for elem in ET.parse("temp_plain.nod.xml").getroot().findall("node"):
  nodes[elem.attrib["id"]] = (
      float(elem.attrib["x"]),
      float(elem.attrib["y"]),
  )

adj = {nid: set() for nid in nodes}
for elem in ET.parse("temp_plain.edg.xml").getroot().findall("edge"):
  u, v = elem.attrib["from"], elem.attrib["to"]
  if u in nodes and v in nodes and u != v:
    adj[u].add(v)
    adj[v].add(u)


# Helper math functions to make sure new roads look clean and never cross existing roads
def dist(u, v):
  return math.hypot(nodes[u][0] - nodes[v][0], nodes[u][1] - nodes[v][1])


def ccw(A, B, C):
  return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def segments_cross(u1, v1, u2, v2):
  if len({u1, v1, u2, v2}) < 4:
    return False
  A, B, C, D = nodes[u1], nodes[v1], nodes[u2], nodes[v2]
  return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)


def angle_ok(center, target, min_deg=35):
  cx, cy = nodes[center]
  tx, ty = nodes[target]
  a1 = math.atan2(ty - cy, tx - cx)
  for nbr in adj[center]:
    nx, ny = nodes[nbr]
    a2 = math.atan2(ny - cy, nx - cx)
    diff = abs(math.degrees(a1 - a2)) % 360
    if min(diff, 360 - diff) < min_deg:
      return False
  return True


def can_connect(u, v):
  if v in adj[u] or u == v:
    return False
  if not (100 <= dist(u, v) <= 450):
    return False
  if not (angle_ok(u, v) and angle_ok(v, u)):
    return False
  # Make sure the road doesn't cross any existing road
  for a in adj:
    for b in adj[a]:
      if a < b and segments_cross(u, v, a, b):
        return False
  return True


# Step D: Connect outer dead-end streets to nearby intersections to close city blocks
for _ in range(3):
  outer_nodes = [n for n in nodes if len(adj[n]) <= 2]
  candidates = []
  for u in outer_nodes:
    for v in nodes:
      if can_connect(u, v):
        priority = (len(adj[u]) + len(adj[v]), dist(u, v))
        candidates.append((priority, u, v))
  candidates.sort()
  for _, u, v in candidates:
    if (len(adj[u]) < 3 or len(adj[v]) < 3) and can_connect(u, v):
      adj[u].add(v)
      adj[v].add(u)

# Step E: Delete any remaining dead-end sticks (nodes with only 1 road)
changed = True
while changed:
  changed = False
  for u in list(nodes.keys()):
    if len(adj[u]) <= 1:
      for v in list(adj[u]):
        adj[v].discard(u)
      del adj[u]
      del nodes[u]
      changed = True

# Step F: Save the cleaned nodes and two-way roads
nod_root = ET.Element("nodes")
for nid, (x, y) in nodes.items():
  ET.SubElement(nod_root, "node", id=nid, x=f"{x:.2f}", y=f"{y:.2f}")
ET.ElementTree(nod_root).write("clean.nod.xml")

edg_root = ET.Element("edges")
for u in adj:
  for v in adj[u]:
    ET.SubElement(
        edg_root,
        "edge",
        id=f"{u}_to_{v}",
        attrib={"from": u, "to": v, "numLanes": "2", "speed": "13.89"},
    )
ET.ElementTree(edg_root).write("clean.edg.xml")

# Step G: Build the final city map with Traffic Lights at intersections!
subprocess.run(
    [
        netconvert,
        "--node-files=clean.nod.xml",
        "--edge-files=clean.edg.xml",
        "--tls.guess=true",
        "--output-file=random_indian_city.net.xml",
    ],
    check=True,
)

print(
    f"\nDONE! Built city with {len(nodes)} intersections and ZERO dead-end"
    " streets!"
)
subprocess.Popen([sumo_gui, "random_indian_city.net.xml"])
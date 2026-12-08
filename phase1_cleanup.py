import os
import shutil

base_dir = r"D:\SumoAndPython"
os.chdir(base_dir)

# 1. Create the clean directory structure
folders = ["network", "data", "models", "controllers", "dashboard", "utils"]
for folder in folders:
  os.makedirs(os.path.join(base_dir, folder), exist_ok=True)

# 2. Remove temporary junk files created during map building
junk_files = [
    "temp_raw.net.xml",
    "temp_plain.nod.xml",
    "temp_plain.edg.xml",
    "temp_plain.con.xml",
    "temp_plain.tll.xml",
    "temp_plain.typ.xml",
    "clean.nod.xml",
    "clean.edg.xml",
    "indian_trips.xml",
    "ring_city.net.xml",
    "organic_city.net.xml",
]
for jf in junk_files:
  if os.path.exists(jf):
    os.remove(jf)
    print(f"Deleted temporary file: {jf}")

# 3. Move important files into their organized folders
file_moves = {
    "random_indian_city.net.xml": "network/random_indian_city.net.xml",
    "indian_traffic.rou.xml": "network/indian_traffic.rou.xml",
    "indian_simulation.sumocfg": "network/indian_simulation.sumocfg",
    "historical_traffic_data.csv": "data/old_historical_traffic_data.csv",
    "final_node_summary_report.csv": "data/old_final_node_summary_report.csv",
    "project_results_chart.png": "data/old_project_results_chart.png",
    "traffic_predictor_brain.pkl": "models/old_traffic_predictor_brain.pkl",
    "make_city.py": "utils/make_city.py",
    "generate_indian_traffic.py": "utils/old_generate_indian_traffic.py",
    "step3_neighbor_bridge.py": "utils/old_step3_neighbor_bridge.py",
    "step4_train_ml_model.py": "utils/old_step4_train_ml_model.py",
    "step5_ai_smart_controller.py": "utils/old_step5_ai_smart_controller.py",
}

for src, dst in file_moves.items():
  if os.path.exists(src):
    shutil.move(src, dst)
    print(f"Moved: {src:32s} ---> {dst}")

print("\n=======================================================")
print("FOLDER CLEANUP COMPLETE! Your D:\\SumoAndPython is now clean!")
print("=======================================================")
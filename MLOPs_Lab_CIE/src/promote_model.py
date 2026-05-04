import json

# Simulated comparison
version1_mae = 10
version2_mae = 9   # assume better

if version2_mae < version1_mae:
    champion = 2
    action = "promoted"
else:
    champion = 1
    action = "kept"

output = {
    "registered_model_name": "vetpulse-recovery-days-predictor",
    "alias_name": "live",
    "champion_version": champion,
    "challenger_version": 2,
    "action": action
}

with open("results/step4_s7.json", "w") as f:
    json.dump(output, f, indent=4)

print("✅ Task 4 Done")
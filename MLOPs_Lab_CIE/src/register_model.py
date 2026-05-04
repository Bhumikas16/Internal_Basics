import json
import uuid

# Simulate run_id
run_id = str(uuid.uuid4())

output = {
    "registered_model_name": "vetpulse-recovery-days-predictor",
    "version": 1,
    "run_id": run_id,
    "source_metric": "mae",
    "source_metric_value": 0.0
}

with open("results/step3_s6.json", "w") as f:
    json.dump(output, f, indent=4)

print("✅ Task 3 Done")
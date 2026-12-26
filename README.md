# VahanRakshak V2 — Vehicle Health Monitoring Prototype

A small, transparent fleet-monitoring prototype for demonstrating how vehicle telemetry could be organised for human-led maintenance review.

## What it does
- Displays a sample fleet dashboard.
- Accepts a CSV of sensor readings.
- Shows illustrative rule-based inspection flags.
- Includes a Random Forest demonstration trained on synthetic, rule-generated labels.
- Exports a reviewed fleet CSV.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Required CSV columns
`engine_temp_c`, `oil_pressure_kpa`, `vibration_mm_s`, `battery_voltage_v`, `engine_hours`

Optional columns: `asset_id`, `asset_type`.

## Important limitations
All included data is synthetic. The machine-learning labels are generated from illustrative thresholds, so the reported test accuracy measures agreement with those synthetic labels only. It does not establish real-world predictive accuracy, failure prediction, operational readiness, or defence adoption. Thresholds must be validated against OEM specifications and qualified engineering advice. This prototype is not certified and must not be used to make safety-critical maintenance decisions. Human technicians retain decision authority.

## Suggested next validation steps
1. Agree on a narrow, non-sensitive vehicle subsystem with a qualified maintenance partner.
2. Obtain written permission for de-identified historical telemetry and maintenance outcomes.
3. Define sensor units, sampling rates, missing-data handling, and ground-truth labels with engineers.
4. Compare the prototype against existing inspection practice in a supervised, non-operational pilot.
5. Report false alarms, missed detections, lead time, and maintenance usefulness—not accuracy alone.

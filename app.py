import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="VahanRakshak | Fleet Intelligence", page_icon="🚛", layout="wide")

FEATURES = ["engine_temp_c", "oil_pressure_kpa", "vibration_mm_s", "battery_voltage_v", "engine_hours"]
LABELS = {0: "Normal", 1: "Needs inspection", 2: "High priority inspection"}
STATUS_ORDER = ["Normal", "Needs inspection", "High priority inspection"]

st.markdown("""
<style>
.block-container{padding-top:1.4rem;padding-bottom:2rem;max-width:1500px}
[data-testid="stMetric"]{background:#f4f7fa;border:1px solid #d9e1e9;padding:14px 16px;border-radius:8px}
[data-testid="stMetricLabel"]{color:#536579!important}
[data-testid="stMetricValue"]{color:#142c48!important}
.vr-eyebrow{color:#78a9d5;font-size:.78rem;letter-spacing:.13em;font-weight:700;text-transform:uppercase}
.vr-subtitle{color:#aab8c8;font-size:1rem;margin-top:-8px}
div[data-testid="stDataFrame"]{border:1px solid #d5dee8;border-radius:8px}
button[data-baseweb="tab"]{font-weight:650}
[data-testid="stAlert"]{border-radius:8px}
@media(max-width:700px){.block-container{padding-left:.8rem;padding-right:.8rem;padding-top:.8rem}h1{font-size:1.8rem!important}[data-testid="stMetric"]{padding:9px}}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def make_demo_data(n=1600, seed=42):
    rng = np.random.default_rng(seed)
    temp = rng.normal(88, 12, n).clip(55, 135)
    oil = rng.normal(310, 55, n).clip(90, 450)
    vib = rng.normal(3.2, 1.7, n).clip(0.2, 12)
    batt = rng.normal(25.2, 1.8, n).clip(17, 29)
    hours = rng.uniform(100, 12000, n)
    score = ((temp > 105).astype(int) + (oil < 190).astype(int) +
             (vib > 7).astype(int) + (batt < 21.5).astype(int))
    y = np.where(score >= 2, 2, np.where(score == 1, 1, 0))
    return pd.DataFrame({
        "asset_id": [f"DEMO-{i+1:04d}" for i in range(n)],
        "asset_type": rng.choice(["Transport vehicle", "Generator", "Utility vehicle"], n),
        "engine_temp_c": temp.round(1), "oil_pressure_kpa": oil.round(1),
        "vibration_mm_s": vib.round(2), "battery_voltage_v": batt.round(2),
        "engine_hours": hours.round(0).astype(int), "demo_label": y
    })

@st.cache_resource
def train_demo_model():
    sample = make_demo_data()
    X, y = sample[FEATURES], sample["demo_label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.25, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=180, max_depth=8, random_state=42,
                                   class_weight="balanced")
    model.fit(X_train, y_train)
    return model, accuracy_score(y_test, model.predict(X_test)), len(X_train), len(X_test)

def classify_rule(row):
    flags = []
    if row.engine_temp_c > 105: flags.append("Engine temperature above demo threshold")
    if row.oil_pressure_kpa < 190: flags.append("Oil pressure below demo threshold")
    if row.vibration_mm_s > 7: flags.append("Vibration above demo threshold")
    if row.battery_voltage_v < 21.5: flags.append("Battery voltage below demo threshold")
    level = 2 if len(flags) >= 2 else (1 if len(flags) == 1 else 0)
    return level, flags

def prepare_outputs(data, model):
    df = data.copy()
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        st.error("CSV is missing required columns: " + ", ".join(missing))
        st.stop()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[FEATURES].isna().any().any():
        st.error("Sensor columns contain blank or non-numeric values. Correct the CSV and upload again.")
        st.stop()
    if "asset_id" not in df.columns:
        df["asset_id"] = [f"ASSET-{i+1:04d}" for i in range(len(df))]
    if "asset_type" not in df.columns:
        df["asset_type"] = "Unspecified"
    pred = model.predict(df[FEATURES])
    prob = model.predict_proba(df[FEATURES])
    df["demo_model_class"] = [LABELS[int(x)] for x in pred]
    df["demo_model_score_pct"] = (prob.max(axis=1) * 100).round(1)
    rules = df.apply(classify_rule, axis=1)
    df["rule_status"] = [LABELS[x[0]] for x in rules]
    df["rule_flags"] = ["; ".join(x[1]) if x[1] else "No illustrative threshold flags" for x in rules]
    return df

with st.sidebar:
    st.markdown("## 🚛 VahanRakshak")
    st.caption("Prototype controls")
    uploaded = st.file_uploader("Upload fleet telemetry CSV", type=["csv"])
    st.markdown("---")
    st.markdown("**Required CSV fields**")
    st.code("engine_temp_c\noil_pressure_kpa\nvibration_mm_s\nbattery_voltage_v\nengine_hours")
    st.caption("Optional fields: asset_id, asset_type")
    st.markdown("---")
    st.caption("Thresholds are illustrative placeholders. Validate limits with OEM documentation and qualified engineers.")

model, demo_score, n_train, n_test = train_demo_model()
if uploaded is not None:
    try:
        source_df = pd.read_csv(uploaded)
        source_name = "Uploaded CSV"
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()
else:
    source_df = make_demo_data(80, seed=7).drop(columns=["demo_label"])
    source_name = "Synthetic demonstration fleet"

df = prepare_outputs(source_df, model)

st.markdown("""
<div style="background:#142c48;color:#fff;padding:18px 22px;border-radius:8px;margin-bottom:22px;border-bottom:4px solid #e88b35">
  <div style="display:flex;align-items:center;gap:14px">
    <div style="font-size:30px">🚛</div>
    <div>
      <div style="font-size:1.25rem;font-weight:750;letter-spacing:.04em">VAHANRAKSHAK</div>
      <div style="font-size:.78rem;color:#d3dfeb;letter-spacing:.08em">VEHICLE HEALTH MONITORING SYSTEM</div>
    </div>
  </div>
  <div style="font-size:.75rem;color:#d3dfeb;margin-top:10px">Independent technology prototype • India</div>
</div>
""", unsafe_allow_html=True)
st.markdown('<div class="vr-eyebrow">FLEET HEALTH INTELLIGENCE • PROTOTYPE V2</div>', unsafe_allow_html=True)
st.title("Vehicle Fleet Monitoring")
st.markdown('<div class="vr-subtitle">Vehicle condition monitoring and human-led maintenance review</div>', unsafe_allow_html=True)
st.caption(f"DATA SOURCE: {'SYNTHETIC DEMO DATA' if uploaded is None else 'USER-UPLOADED CSV'}  •  {len(df):,} assets in current view")

total = len(df)
flagged = int((df.rule_status != "Normal").sum())
high = int((df.rule_status == "High priority inspection").sum())
normal = total - flagged

a, b, c, d = st.columns(4)
a.metric("Assets monitored", f"{total:,}")
b.metric("Normal in demo checks", f"{normal:,}")
c.metric("Flagged for review", f"{flagged:,}")
d.metric("High-priority demo flags", f"{high:,}")

st.info("Prototype notice: this dashboard uses synthetic demonstration data unless you upload a CSV. Threshold flags are illustrative only; they are not diagnoses or safety decisions.")

overview, assets, model_tab, data_tab = st.tabs([
    "📊 Command centre", "🚚 Asset review", "🧠 Model demonstration", "📁 Data & export"
])

with overview:
    st.subheader("Fleet status overview")
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("**Inspection status distribution**")
        counts = df.rule_status.value_counts().reindex(STATUS_ORDER, fill_value=0)
        chart = counts.rename_axis("Status").reset_index(name="Assets")
        st.bar_chart(chart, x="Status", y="Assets", use_container_width=True)
    with right:
        st.markdown("**Fleet sensor snapshot**")
        snapshot = pd.DataFrame({
            "Sensor": ["Engine temperature", "Oil pressure", "Vibration", "Battery voltage"],
            "Average reading": [round(df.engine_temp_c.mean(), 1), round(df.oil_pressure_kpa.mean(), 1),
                                round(df.vibration_mm_s.mean(), 2), round(df.battery_voltage_v.mean(), 2)],
            "Unit": ["°C", "kPa", "mm/s", "V"]
        })
        st.dataframe(snapshot, use_container_width=True, hide_index=True)
    st.markdown("**Inspection review queue**")
    queue = df[df.rule_status != "Normal"].copy()
    if queue.empty:
        st.success("No illustrative threshold flags in the current dataset.")
    else:
        queue["_sort"] = queue.rule_status.map({"High priority inspection": 0, "Needs inspection": 1})
        queue = queue.sort_values("_sort").drop(columns="_sort")
        st.dataframe(queue[["asset_id", "asset_type", "rule_status", "rule_flags"]],
                     use_container_width=True, hide_index=True)

with assets:
    st.subheader("Asset-level monitoring")
    search = st.text_input("Find asset by ID or type", placeholder="e.g. DEMO-0001")
    view = df.copy()
    if search.strip():
        mask = view.asset_id.astype(str).str.contains(search, case=False, na=False) | view.asset_type.astype(str).str.contains(search, case=False, na=False)
        view = view[mask]
    statuses = st.multiselect("Filter by illustrative status", STATUS_ORDER, default=STATUS_ORDER)
    view = view[view.rule_status.isin(statuses)]
    st.dataframe(view[["asset_id", "asset_type", *FEATURES, "rule_status", "rule_flags",
                       "demo_model_class", "demo_model_score_pct"]],
                 use_container_width=True, hide_index=True)
    st.markdown("**Individual asset review**")
    if not df.empty:
        selected = st.selectbox("Select an asset", df.asset_id.astype(str).tolist())
        row = df.loc[df.asset_id.astype(str) == selected].iloc[0]
        x, y, z = st.columns(3)
        x.metric("Rule-based demo status", row.rule_status)
        y.metric("Model demonstration class", row.demo_model_class)
        z.metric("Model score (not failure probability)", f"{row.demo_model_score_pct:.1f}%")
        st.write(f"**Asset type:** {row.asset_type}")
        st.write(f"**Illustrative flags:** {row.rule_flags}")
        st.warning("A model score is not a calibrated probability of failure. A qualified technician must verify readings and decide whether inspection is needed.")

with model_tab:
    st.subheader("Machine-learning demonstration")
    st.write("Random Forest classifier trained on synthetic data with labels generated by illustrative rules.")
    x, y, z = st.columns(3)
    x.metric("Synthetic training rows", f"{n_train:,}")
    y.metric("Synthetic test rows", f"{n_test:,}")
    z.metric("Synthetic test accuracy", f"{demo_score:.1%}")
    st.warning("This score measures agreement with synthetic rule-generated labels only. It is not real-world fault-detection accuracy, predictive maintenance performance, or evidence of field validation.")
    st.markdown("**Model inputs**")
    st.write("Engine temperature (°C), oil pressure (kPa), vibration (mm/s), battery voltage (V), and engine hours.")
    st.markdown("**Next validation requirements**")
    st.write("Obtain authorised, de-identified telemetry and maintenance outcomes; define labels with qualified engineers; compare against existing inspection practice; and report false alarms and missed detections.")

with data_tab:
    st.subheader("Data management")
    st.write(f"Current source: **{source_name}**")
    st.write(f"Records available for review: **{len(df):,}**")
    st.download_button("⬇ Download reviewed fleet CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="vahanrakshak_fleet_review.csv", mime="text/csv",
                       use_container_width=True)
    st.markdown("**CSV format example**")
    st.code("asset_id,asset_type,engine_temp_c,oil_pressure_kpa,vibration_mm_s,battery_voltage_v,engine_hours\nVH-001,Transport vehicle,88,310,3.2,25.1,4200")
    st.caption("Upload only data you are authorised to use. Remove personal, location-sensitive, and operationally sensitive information.")

with st.expander("Technical scope and limitations"):
    st.markdown("""
- This is a software prototype; no physical sensor or vehicle integration is claimed.
- Demo thresholds are placeholders, not OEM specifications.
- Synthetic data is not a substitute for labelled maintenance history, field trials, or engineering validation.
- The model does not diagnose faults and must not be used for safety-critical decisions.
- A qualified human technician retains decision authority.
""")

st.markdown("---")
st.caption("VahanRakshak V2 • Prototype demonstration • Human-led maintenance review")

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="VahanRakshak | Vehicle Health Platform",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#142C48"
BLUE = "#24577D"
SAFFRON = "#E88B35"
PALE = "#F3F6F9"
INK = "#172B3D"
MUTED = "#647789"
FEATURES = ["engine_temp_c", "oil_pressure_kpa", "vibration_mm_s",
            "battery_voltage_v", "engine_hours"]
LABELS = {0: "Normal", 1: "Needs inspection", 2: "High priority inspection"}
STATUS_ORDER = ["Normal", "Needs inspection", "High priority inspection"]

st.markdown(f"""
<style>
:root {{ --vr-navy:{NAVY}; --vr-blue:{BLUE}; --vr-saffron:{SAFFRON}; }}
html, body, [class*="css"] {{ font-family: Arial, sans-serif; color:{INK}; }}
.stApp {{ background:#F5F7FA; }}
.block-container {{ max-width:1500px; padding-top:1rem; padding-bottom:3rem; }}
header[data-testid="stHeader"] {{ background:rgba(245,247,250,.94); }}
#MainMenu, footer {{ visibility:hidden; }}
.vr-top {{ background:{NAVY}; color:white; padding:18px 26px 14px; border-bottom:5px solid {SAFFRON}; border-radius:4px 4px 0 0; }}
.vr-brand {{ font-size:1.55rem; font-weight:800; letter-spacing:.06em; }}
.vr-subbrand {{ color:#D8E3ED; font-size:.78rem; letter-spacing:.12em; margin-top:3px; }}
.vr-meta {{ color:#D8E3ED; font-size:.76rem; margin-top:12px; }}
.vr-nav {{ background:#fff; border:1px solid #D8E0E8; border-top:0; padding:10px 18px; color:{NAVY}; font-size:.82rem; font-weight:700; }}
.vr-kicker {{ color:{BLUE}; font-size:.75rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; }}
.vr-title {{ color:{NAVY}; font-size:2rem; font-weight:800; margin:.2rem 0 .15rem; }}
.vr-lead {{ color:{MUTED}; font-size:1rem; }}
.vr-section {{ color:{NAVY}; font-weight:800; font-size:1.18rem; border-bottom:2px solid #DCE4EC; padding-bottom:8px; margin:18px 0 12px; }}
.vr-card {{ background:white; border:1px solid #DCE3EA; border-radius:8px; padding:18px; min-height:130px; }}
.vr-card h3 {{ color:{NAVY}; font-size:1rem; margin:0 0 8px; }}
.vr-card p {{ color:{MUTED}; font-size:.9rem; margin:0; }}
.vr-band {{ background:#EAF0F5; border-left:4px solid {SAFFRON}; padding:13px 16px; border-radius:4px; color:{INK}; }}
[data-testid="stMetric"] {{ background:white; border:1px solid #DCE3EA; padding:14px 16px; border-radius:7px; }}
[data-testid="stMetricLabel"] {{ color:{MUTED} !important; }}
[data-testid="stMetricValue"] {{ color:{NAVY} !important; }}
button[data-baseweb="tab"] {{ font-weight:700; }}
div[data-testid="stDataFrame"] {{ border:1px solid #DCE3EA; border-radius:7px; }}
@media(max-width:700px) {{
 .block-container {{ padding-left:.75rem; padding-right:.75rem; }}
 .vr-title {{ font-size:1.55rem; }}
 .vr-brand {{ font-size:1.2rem; }}
}}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def make_demo_data(n=1600, seed=42):
    rng = np.random.default_rng(seed)
    temp = rng.normal(88, 12, n).clip(55, 135)
    oil = rng.normal(310, 55, n).clip(90, 450)
    vib = rng.normal(3.2, 1.7, n).clip(.2, 12)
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
    model = RandomForestClassifier(n_estimators=180, max_depth=8,
                                   random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    return model, accuracy_score(y_test, model.predict(X_test)), len(X_train), len(X_test)

def classify_rule(row):
    flags = []
    if row.engine_temp_c > 105: flags.append("Engine temperature above demo threshold")
    if row.oil_pressure_kpa < 190: flags.append("Oil pressure below demo threshold")
    if row.vibration_mm_s > 7: flags.append("Vibration above demo threshold")
    if row.battery_voltage_v < 21.5: flags.append("Battery voltage below demo threshold")
    level = 2 if len(flags) >= 2 else (1 if flags else 0)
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

# Persistent navigation via session state.
pages = ["Home", "Monitoring dashboard", "Vehicle registry", "AI & analytics",
         "Reports & data", "About the project", "Documentation"]
if "vr_page" not in st.session_state:
    st.session_state.vr_page = "Home"

with st.sidebar:
    st.markdown(f"## <span style='color:{NAVY}'>🚛 VAHANRAKSHAK</span>", unsafe_allow_html=True)
    st.caption("Independent vehicle-health prototype")
    st.markdown("---")
    st.markdown("**PORTAL NAVIGATION**")
    for page in pages:
        if st.button(page, key=f"nav_{page}", use_container_width=True,
                     type="primary" if st.session_state.vr_page == page else "secondary"):
            st.session_state.vr_page = page
            st.rerun()
    st.markdown("---")
    uploaded = st.file_uploader("Upload fleet telemetry CSV", type=["csv"])
    st.caption("Required fields:")
    st.code("\\n".join(FEATURES), language="text")
    st.caption("Optional: asset_id, asset_type")
    st.markdown("---")
    st.caption("Use only data you are authorised to process. Do not upload sensitive operational or personal information.")

model, demo_score, n_train, n_test = train_demo_model()
if uploaded is not None:
    try:
        source_df = pd.read_csv(uploaded)
        source_name = "User-uploaded CSV"
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()
else:
    source_df = make_demo_data(80, seed=7).drop(columns=["demo_label"])
    source_name = "Synthetic demonstration fleet"

df = prepare_outputs(source_df, model)
total = len(df)
flagged = int((df.rule_status != "Normal").sum())
high = int((df.rule_status == "High priority inspection").sum())
normal = total - flagged

# Consistent public-sector inspired masthead. Not an official government identity.
st.markdown(f"""
<div class="vr-top">
 <div class="vr-brand">🇮🇳 VAHANRAKSHAK</div>
 <div class="vr-subbrand">VEHICLE HEALTH MONITORING & MAINTENANCE INTELLIGENCE PLATFORM</div>
 <div class="vr-meta">INDEPENDENT TECHNOLOGY PROTOTYPE &nbsp; | &nbsp; INDIA</div>
</div>
<div class="vr-nav">HOME &nbsp; / &nbsp; MONITORING &nbsp; / &nbsp; VEHICLE REGISTRY &nbsp; / &nbsp; ANALYTICS &nbsp; / &nbsp; DOCUMENTATION</div>
""", unsafe_allow_html=True)

page = st.session_state.vr_page

if page == "Home":
    st.markdown('<div class="vr-kicker">PUBLIC INFORMATION PORTAL</div>', unsafe_allow_html=True)
    st.markdown('<div class="vr-title">Vehicle health. Informed maintenance.</div>', unsafe_allow_html=True)
    st.markdown('<div class="vr-lead">A prototype platform exploring data-assisted vehicle condition monitoring and human-led maintenance review.</div>', unsafe_allow_html=True)
    st.write("")
    st.markdown(f"""
    <div class="vr-band"><b>Prototype status:</b> Demonstration environment is available. Current default data is synthetic; real vehicle or sensor integration is not claimed.</div>
    """, unsafe_allow_html=True)
    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="vr-card"><h3>Fleet monitoring</h3><p>Review vehicle records, sensor snapshots and illustrative inspection flags in one place.</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="vr-card"><h3>AI model demonstration</h3><p>Explore a Random Forest model trained on synthetic examples, with clear validation limitations.</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="vr-card"><h3>Human-led maintenance</h3><p>Use the prototype to support review workflows. Qualified personnel retain all maintenance decisions.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="vr-section">Platform at a glance</div>', unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    a.metric("Assets in current view", f"{total:,}")
    b.metric("Normal demo checks", f"{normal:,}")
    c.metric("Flagged for review", f"{flagged:,}")
    d.metric("High-priority demo flags", f"{high:,}")
    st.markdown('<div class="vr-section">Explore the platform</div>', unsafe_allow_html=True)
    x,y,z = st.columns(3)
    with x:
        if st.button("Open monitoring dashboard →", use_container_width=True):
            st.session_state.vr_page = "Monitoring dashboard"; st.rerun()
    with y:
        if st.button("View vehicle registry →", use_container_width=True):
            st.session_state.vr_page = "Vehicle registry"; st.rerun()
    with z:
        if st.button("View technical documentation →", use_container_width=True):
            st.session_state.vr_page = "Documentation"; st.rerun()
    st.markdown('<div class="vr-section">Important public notice</div>', unsafe_allow_html=True)
    st.warning("VahanRakshak is an independent prototype and is not an official Government of India, Ministry of Defence, or armed-forces portal. No government endorsement or deployment is implied.")

elif page == "Monitoring dashboard":
    st.markdown('<div class="vr-kicker">OPERATIONS VIEW</div>', unsafe_allow_html=True)
    st.markdown('<div class="vr-title">Fleet monitoring dashboard</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="vr-lead">Current data source: {source_name}</div>', unsafe_allow_html=True)
    st.info("Demonstration-only status indicators. Thresholds are placeholders, not OEM specifications or safety decisions.")
    a,b,c,d = st.columns(4)
    a.metric("Assets monitored", f"{total:,}")
    b.metric("Normal in demo checks", f"{normal:,}")
    c.metric("Flagged for review", f"{flagged:,}")
    d.metric("High-priority flags", f"{high:,}")
    left,right = st.columns([1.1,1])
    with left:
        st.markdown("**Inspection status distribution**")
        counts = df.rule_status.value_counts().reindex(STATUS_ORDER, fill_value=0)
        st.bar_chart(counts.rename_axis("Status").reset_index(name="Assets"),
                     x="Status", y="Assets", use_container_width=True)
    with right:
        st.markdown("**Fleet sensor snapshot**")
        snapshot = pd.DataFrame({
            "Sensor": ["Engine temperature", "Oil pressure", "Vibration", "Battery voltage"],
            "Average reading": [round(df.engine_temp_c.mean(),1), round(df.oil_pressure_kpa.mean(),1),
                                round(df.vibration_mm_s.mean(),2), round(df.battery_voltage_v.mean(),2)],
            "Unit": ["°C","kPa","mm/s","V"]})
        st.dataframe(snapshot, use_container_width=True, hide_index=True)
    st.markdown('<div class="vr-section">Inspection review queue</div>', unsafe_allow_html=True)
    queue = df[df.rule_status != "Normal"].copy()
    if queue.empty:
        st.success("No illustrative threshold flags in this dataset.")
    else:
        queue["_sort"] = queue.rule_status.map({"High priority inspection":0,"Needs inspection":1})
        st.dataframe(queue.sort_values("_sort").drop(columns="_sort")[
            ["asset_id","asset_type","rule_status","rule_flags"]],
            use_container_width=True, hide_index=True)

elif page == "Vehicle registry":
    st.markdown('<div class="vr-kicker">ASSET INFORMATION</div>', unsafe_allow_html=True)
    st.markdown('<div class="vr-title">Vehicle and asset registry</div>', unsafe_allow_html=True)
    search = st.text_input("Search by asset ID or asset type", placeholder="Example: DEMO-0001")
    statuses = st.multiselect("Filter by illustrative status", STATUS_ORDER, default=STATUS_ORDER)
    view = df.copy()
    if search.strip():
        mask = view.asset_id.astype(str).str.contains(search, case=False, na=False) | view.asset_type.astype(str).str.contains(search, case=False, na=False)
        view = view[mask]
    view = view[view.rule_status.isin(statuses)]
    st.caption(f"{len(view):,} matching records")
    st.dataframe(view[["asset_id","asset_type",*FEATURES,"rule_status","rule_flags",
                       "demo_model_class","demo_model_score_pct"]],
                 use_container_width=True, hide_index=True)
    st.markdown('<div class="vr-section">Individual asset review</div>', unsafe_allow_html=True)
    if not df.empty:
        selected = st.selectbox("Select asset", df.asset_id.astype(str).tolist())
        row = df.loc[df.asset_id.astype(str) == selected].iloc[0]
        p,q,r = st.columns(3)
        p.metric("Rule-based demo status", row.rule_status)
        q.metric("Model demo class", row.demo_model_class)
        r.metric("Model score (not failure probability)", f"{row.demo_model_score_pct:.1f}%")
        st.write(f"**Asset type:** {row.asset_type}")
        st.write(f"**Illustrative flags:** {row.rule_flags}")
        st.warning("A qualified technician must verify readings and make maintenance decisions.")

elif page == "AI & analytics":
    st.markdown('<div class="vr-kicker">RESEARCH & DEVELOPMENT</div>', unsafe_allow_html=True)
    st.markdown('<div class="vr-title">AI and analytics demonstration</div>', unsafe_allow_html=True)
    st.write("Random Forest classifier trained and evaluated on synthetic records whose labels are generated from illustrative threshold rules.")
    a,b,c = st.columns(3)
    a.metric("Synthetic training records", f"{n_train:,}")
    b.metric("Synthetic test records", f"{n_test:,}")
    c.metric("Synthetic test accuracy", f"{demo_score:.1%}")
    st.warning("This score measures agreement with synthetic rule-generated labels only. It is not real-world fault-detection accuracy, predictive-maintenance performance, or field validation.")
    st.markdown('<div class="vr-section">Model inputs</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({"Input":["Engine temperature","Oil pressure","Vibration","Battery voltage","Engine hours"],
                               "Unit":["°C","kPa","mm/s","V","hours"]}),
                 use_container_width=True, hide_index=True)
    st.markdown('<div class="vr-section">Validation roadmap</div>', unsafe_allow_html=True)
    st.markdown("""
    1. Obtain authorised, de-identified telemetry and maintenance outcomes.
    2. Define fault and maintenance labels with qualified engineering personnel.
    3. Compare model outputs against existing inspection practice.
    4. Measure false alarms, missed detections, and performance across asset types.
    5. Conduct controlled validation before considering any operational use.
    """)

elif page == "Reports & data":
    st.markdown('<div class="vr-kicker">DATA SERVICES</div>', unsafe_allow_html=True)
    st.markdown('<div class="vr-title">Reports and data management</div>', unsafe_allow_html=True)
    st.write(f"**Current source:** {source_name}  \n**Records available:** {len(df):,}")
    st.download_button("Download reviewed fleet CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="vahanrakshak_fleet_review.csv", mime="text/csv",
                       use_container_width=True)
    st.markdown('<div class="vr-section">CSV data format</div>', unsafe_allow_html=True)
    st.code("asset_id,asset_type,engine_temp_c,oil_pressure_kpa,vibration_mm_s,battery_voltage_v,engine_hours\nVH-001,Transport vehicle,88,310,3.2,25.1,4200")
    st.caption("Upload a CSV using the sidebar. Required numeric columns are listed there. Use only authorised and appropriately de-identified data.")

elif page == "About the project":
    st.markdown('<div class="vr-kicker">ABOUT VAHANRAKSHAK</div>', unsafe_allow_html=True)
    st.markdown('<div class="vr-title">An independent engineering prototype</div>', unsafe_allow_html=True)
    st.write("VahanRakshak explores how vehicle telemetry and data analysis could help organise maintenance review. The current release is a software demonstration built around synthetic data and illustrative rules.")
    st.markdown('<div class="vr-section">Objectives</div>', unsafe_allow_html=True)
    st.markdown("""
    - Present vehicle-related readings in a consistent review interface.
    - Demonstrate a transparent rule-based inspection queue.
    - Explore a machine-learning workflow using synthetic sample data.
    - Keep maintenance decisions with qualified human personnel.
    """)
    st.markdown('<div class="vr-section">Current development status</div>', unsafe_allow_html=True)
    st.markdown("""
    - **Available:** browser-based dashboard, CSV input/output, synthetic data, demonstration classifier.
    - **Not yet available:** physical sensors, vehicle integration, OEM data connection, field trials, validated failure prediction, or certified safety functionality.
    """)

elif page == "Documentation":
    st.markdown('<div class="vr-kicker">TECHNICAL INFORMATION</div>', unsafe_allow_html=True)
    st.markdown('<div class="vr-title">Documentation and limitations</div>', unsafe_allow_html=True)
    st.markdown('<div class="vr-section">System workflow</div>', unsafe_allow_html=True)
    st.code("CSV / synthetic sample data\\n          ↓\\nInput validation\\n          ↓\\nIllustrative threshold checks + Random Forest demo\\n          ↓\\nFleet dashboard and review queue\\n          ↓\\nHuman technical review", language="text")
    st.markdown('<div class="vr-section">Technical scope</div>', unsafe_allow_html=True)
    st.markdown("""
    - This is a software prototype; no physical sensor or vehicle integration is claimed.
    - Default records are generated synthetic data.
    - Threshold values are placeholders and must not be treated as OEM limits.
    - The model is trained on synthetic labels and has no demonstrated real-world predictive accuracy.
    - Model scores are not calibrated probabilities of failure.
    - The application is not certified and must not be used for safety-critical decisions.
    - A qualified human technician retains decision authority.
    """)
    st.markdown('<div class="vr-section">Privacy and responsible use</div>', unsafe_allow_html=True)
    st.write("Do not upload personal data, precise location records, classified information, or sensitive operational information. Upload only data you are authorised to use.")

st.markdown("---")
st.markdown(f"""
<div style="background:{NAVY};color:#E5EDF4;padding:18px 20px;border-top:4px solid {SAFFRON};border-radius:4px;">
 <b>VAHANRAKSHAK</b><br>
 <span style="font-size:.82rem;">Independent vehicle-health monitoring prototype • India</span><br>
 <span style="font-size:.75rem;color:#C3D0DC;">Not an official government website. Prototype data and outputs require engineering validation.</span>
</div>
""", unsafe_allow_html=True)

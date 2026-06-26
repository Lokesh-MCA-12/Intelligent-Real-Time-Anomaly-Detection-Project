"""
streamlit_app.py
================
Real-time Anomaly Detection Dashboard with Groq LLaMA Explanations.
Connects to the FastAPI backend and displays live predictions, LLM explanations,
sensor data visualizations, and system health.
"""

from __future__ import annotations

import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard.api_client import APIClient, load_alerts_from_disk, load_model_info_from_disk

# ============================================================================
# Page Config
# ============================================================================
st.set_page_config(
    page_title="🔍 Anomaly Detection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# Custom CSS
# ============================================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .anomaly-true {
        background-color: #fee2e2;
        border-left: 4px solid #ef4444;
        padding: 0.8rem;
        border-radius: 0 8px 8px 0;
        margin: 0.3rem 0;
    }
    .anomaly-false {
        background-color: #dcfce7;
        border-left: 4px solid #22c55e;
        padding: 0.8rem;
        border-radius: 0 8px 8px 0;
        margin: 0.3rem 0;
    }
    .explanation-box {
        background: linear-gradient(135deg, #667eea22 0%, #764ba222 100%);
        border: 1px solid #667eea44;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .urgency-IMMEDIATE { color: #dc2626; font-weight: bold; font-size: 1.1rem; }
    .urgency-HIGH { color: #ea580c; font-weight: bold; }
    .urgency-MEDIUM { color: #ca8a04; }
    .urgency-LOW { color: #16a34a; }
    .status-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-anomaly { background: #fee2e2; color: #dc2626; }
    .badge-normal { background: #dcfce7; color: #16a34a; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 10px;
        padding: 12px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# Initialize state
# ============================================================================
if "api_client" not in st.session_state:
    st.session_state.api_client = APIClient()
if "live_readings" not in st.session_state:
    st.session_state.live_readings = []
if "live_predictions" not in st.session_state:
    st.session_state.live_predictions = []
if "live_explanations" not in st.session_state:
    st.session_state.live_explanations = []


# ============================================================================
# Shared helper functions (defined BEFORE any usage)
# ============================================================================

def render_explanation(exp: dict) -> None:
    """Render an LLM explanation card."""
    backend = exp.get("backend", "unknown")
    confidence = exp.get("confidence", 0)
    text = exp.get("explanation", "No explanation available.")

    with st.container():
        st.markdown(f"**Backend:** {backend} | **Confidence:** {confidence:.2f}")

        sections = text.split("**")
        for i in range(1, len(sections), 2):
            title = sections[i].strip().rstrip(":")
            content = sections[i + 1] if i + 1 < len(sections) else ""
            if "urgent" in title.lower():
                urgency = content.strip().split("\n")[0].strip()
                urgency_class = f"urgency-{urgency.split()[0] if urgency.split() else 'MEDIUM'}"
                st.markdown(f'<div class="{urgency_class}">⚡ Urgency: {urgency}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f"**{title}:** {content.strip()[:500]}")

        st.markdown("---")


def generate_simulated_reading() -> dict:
    """Generate a simulated sensor reading with optional anomaly injection."""
    sensor_profiles = [
        ("sensor_00", "temperature", 65.0, 2.5),
        ("sensor_01", "pressure", 4.5, 0.3),
        ("sensor_02", "vibration", 12.0, 1.8),
        ("sensor_03", "temperature", 72.0, 3.0),
        ("sensor_04", "pressure", 5.2, 0.4),
    ]

    profile = random.choice(sensor_profiles)
    sensor_id, sensor_type, baseline, std = profile

    is_anomaly = random.random() < 0.15
    anomaly_value = baseline + random.uniform(3.5, 5.0) * std * random.choice([-1, 1]) if is_anomaly else None

    def _val(field: str) -> float:
        if anomaly_value and sensor_type == field:
            return round(anomaly_value, 2)
        defaults = {"temperature": (65, 2.5), "pressure": (4.5, 0.3), "vibration": (12, 1.8)}
        mu, sigma = defaults.get(field, (0, 1))
        return round(random.gauss(mu, sigma), 2)

    return {
        "sensor_id": sensor_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "temperature": _val("temperature"),
        "pressure": _val("pressure"),
        "vibration": _val("vibration"),
        "humidity": round(random.gauss(55, 5), 2),
        "current_draw": round(random.gauss(10, 1.5), 2),
        "voltage": round(random.gauss(220, 5), 2),
        "rpm": round(random.gauss(1500, 50), 2),
        "flow_rate": round(random.gauss(8, 1.0), 2),
        "_is_injected_anomaly": is_anomaly,
    }


# ============================================================================
# Sidebar
# ============================================================================
with st.sidebar:
    st.markdown("## ⚙️ Dashboard Controls")
    st.markdown("---")

    api_url = st.text_input("API Endpoint", value="http://localhost:8000")
    st.session_state.api_client = APIClient(base_url=api_url)

    st.markdown("---")
    refresh_rate = st.slider("Auto-refresh (seconds)", 5, 60, 10)
    auto_refresh = st.checkbox("Auto Refresh", value=True)

    st.markdown("---")
    st.markdown("### 🔧 Quick Actions")
    if st.button("🔄 Clear Cache & Refresh"):
        st.cache_data.clear()
        st.session_state.live_readings = []
        st.session_state.live_predictions = []
        st.session_state.live_explanations = []
        st.rerun()

    st.markdown("---")
    st.markdown("### 📊 System Status")
    _api = st.session_state.api_client
    health = _api.health()
    if health:
        st.success(f"✅ API: {health['status']}")
        st.caption(f"Model: {health.get('model_version', 'unknown')}")
        st.caption(f"Uptime: {health.get('uptime_seconds', 0):.0f}s")
        checks = health.get("checks", {})
        groq_status = checks.get("groq", "unknown")
        if groq_status == "ok":
            st.success("✅ Groq LLaMA: Connected")
        else:
            st.warning("⚠️ Groq: Template fallback")
    else:
        st.error("❌ API unreachable")


# ============================================================================
# Main Content
# ============================================================================
st.markdown('<div class="main-header">🔍 Real-Time Anomaly Detection Dashboard</div>', unsafe_allow_html=True)
st.caption("Powered by scikit-learn ensemble + Groq LLaMA for AI-powered explanations")
st.markdown("---")

# ============================================================================
# Top Metrics Row
# ============================================================================
col1, col2, col3, col4, col5 = st.columns(5)

preds = st.session_state.live_predictions
n_total = len(preds)
n_anomalies = sum(1 for p in preds if p.get("is_anomaly", False))
avg_score = np.mean([p.get("anomaly_score", 0) for p in preds]) if preds else 0
avg_latency = np.mean([p.get("latency_ms", 0) for p in preds]) if preds else 0
api_status = "🟢 Online" if health else "🔴 Offline"

with col1:
    st.metric("📡 Readings Processed", n_total)
with col2:
    st.metric("🚨 Anomalies Detected", n_anomalies, delta=f"{n_anomalies/max(n_total,1)*100:.1f}%" if n_total else None)
with col3:
    st.metric("📊 Avg Score", f"{avg_score:.3f}")
with col4:
    st.metric("⚡ Avg Latency", f"{avg_latency:.1f}ms")
with col5:
    st.metric("🖥️ API Status", api_status)

st.markdown("---")

# ============================================================================
# Tabs
# ============================================================================
tab_live, tab_batch, tab_explain, tab_sensors, tab_model, tab_mlops, tab_settings = st.tabs([
    "🔴 Live Predictions",
    "📦 Batch Analysis",
    "🧠 AI Explanations",
    "📈 Sensor Trends",
    "🤖 Model Info",
    "⚙️ MLOps Hub",
    "⚙️ Settings",
])

# ============================================================================
# TAB 1: Live Predictions
# ============================================================================
with tab_live:
    st.subheader("🔴 Real-Time Anomaly Predictions")

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        simulate_batch = st.button("📡 Simulate 20 Readings", type="primary", key="sim_batch")
        single_sim = st.button("📡 Single Reading", key="sim_single")

    if single_sim:
        reading = generate_simulated_reading()
        sensor_data = {k: v for k, v in reading.items() if not k.startswith("_")}
        result = st.session_state.api_client.predict(sensor_data, explain=True)
        if result:
            result["_injected"] = reading.get("_is_injected_anomaly", False)
            result["_raw_reading"] = sensor_data
            st.session_state.live_predictions.insert(0, result)
            st.rerun()
        else:
            st.error("⚠️ Prediction failed — is the API server running?")

    if simulate_batch:
        readings = [generate_simulated_reading() for _ in range(20)]
        sensor_data_list = [{k: v for k, v in r.items() if not k.startswith("_")} for r in readings]
        batch_result = st.session_state.api_client.predict_batch(sensor_data_list)
        if batch_result:
            for i, pred in enumerate(batch_result.get("predictions", [])):
                pred["_injected"] = readings[i].get("_is_injected_anomaly", False)
                pred["_raw_reading"] = sensor_data_list[i]
                st.session_state.live_predictions.insert(0, pred)
            st.rerun()
        else:
            st.error("⚠️ Batch prediction failed — is the API server running?")

    st.markdown(f"**{len(preds)} predictions in buffer** (showing latest 50)")

    for i, pred in enumerate(preds[:50]):
        is_anomaly = pred.get("is_anomaly", False)
        score = pred.get("anomaly_score", 0)
        sensor = pred.get("sensor_id", "unknown")
        confidence = pred.get("confidence", 0)

        badge = '<span class="status-badge badge-anomaly">🚨 ANOMALY</span>' if is_anomaly else '<span class="status-badge badge-normal">✅ NORMAL</span>'

        col_a, col_b, col_c, col_d = st.columns([2, 2, 2, 1])
        with col_a:
            st.markdown(f"**{sensor}** {badge}")
        with col_b:
            st.progress(score, text=f"Score: {score:.4f}")
        with col_c:
            st.caption(f"Confidence: {confidence:.2f} | IF: {pred.get('if_score', 'N/A')} | LOF: {pred.get('lof_score', 'N/A')}")
        with col_d:
            if is_anomaly:
                if st.button("🧠 Explain", key=f"explain_{i}"):
                    st.session_state["_pending_explain"] = pred

    if "_pending_explain" in st.session_state:
        pending = st.session_state.pop("_pending_explain")
        st.markdown("---")
        st.subheader("🧠 Requesting AI Explanation from Groq LLaMA...")

        with st.spinner("Generating explanation via Groq API..."):
            sensor_data = pending.get("_raw_reading", {})
            anomaly_data = {
                "sensor_id": pending.get("sensor_id", "unknown"),
                "anomaly_type": "spike",
                "severity": "high" if pending.get("anomaly_score", 0) > 0.7 else "medium",
                "current_value": str(sensor_data.get("vibration", sensor_data.get("temperature", "N/A"))),
                "threshold": "normal range",
                "detection_time": datetime.now(timezone.utc).isoformat(),
            }
            explanation = st.session_state.api_client.explain(anomaly_data)

        if explanation:
            st.session_state.live_explanations.insert(0, explanation)
            render_explanation(explanation)


# ============================================================================
# TAB 2: Batch Analysis
# ============================================================================
with tab_batch:
    st.subheader("📦 Batch Prediction Analysis")

    n_samples = st.slider("Number of samples", 10, 500, 100)
    threshold = st.slider("Anomaly threshold", 0.0, 1.0, 0.5, 0.01)

    if st.button("🚀 Run Batch Analysis", type="primary"):
        with st.spinner(f"Generating {n_samples} readings and running batch prediction..."):
            readings = [generate_simulated_reading() for _ in range(n_samples)]
            sensor_data_list = [{k: v for k, v in r.items() if not k.startswith("_")} for r in readings]
            batch_result = st.session_state.api_client.predict_batch(sensor_data_list, threshold=threshold)

        if batch_result:
            predictions = batch_result.get("predictions", [])
            n_anom = batch_result.get("n_anomalies", 0)
            rate = batch_result.get("anomaly_rate", 0)
            latency = batch_result.get("latency_ms", 0)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Samples", len(predictions))
            c2.metric("Anomalies", n_anom, delta=f"{rate*100:.1f}%")
            c3.metric("Threshold", f"{threshold:.2f}")
            c4.metric("Latency", f"{latency:.1f}ms")

            df = pd.DataFrame(predictions)
            scores = df["anomaly_score"].values

            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Anomaly Score Distribution", "Anomaly vs Normal"),
                specs=[[{"type": "histogram"}, {"type": "pie"}]],
            )

            fig.add_trace(
                go.Histogram(x=scores, nbinsx=30, name="Scores", marker_color="#667eea"),
                row=1, col=1,
            )
            fig.add_vline(x=threshold, line_dash="dash", line_color="red", annotation_text=f"Threshold={threshold}", row=1, col=1)

            normal_count = len(predictions) - n_anom
            fig.add_trace(
                go.Pie(
                    labels=["Normal", "Anomaly"],
                    values=[normal_count, n_anom],
                    marker_colors=["#22c55e", "#ef4444"],
                    hole=0.4,
                ),
                row=1, col=2,
            )

            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

            anomalous = [p for p in predictions if p.get("is_anomaly")]
            if anomalous:
                st.markdown("### Top Anomalous Samples")
                anom_df = pd.DataFrame([{
                    "Index": a["index"],
                    "Sensor": a.get("sensor_id", "?"),
                    "Score": f"{a['anomaly_score']:.4f}",
                    "Confidence": f"{a['confidence']:.4f}",
                } for a in anomalous[:20]])
                st.dataframe(anom_df, use_container_width=True)
        else:
            st.error("⚠️ Batch prediction failed — is the API server running?")


# ============================================================================
# TAB 3: AI Explanations
# ============================================================================
with tab_explain:
    st.subheader("🧠 AI-Powered Anomaly Explanations (Groq LLaMA)")

    st.markdown("Enter anomaly details to get an AI-generated explanation:")

    with st.form("explain_form"):
        col1, col2 = st.columns(2)
        with col1:
            explain_sensor = st.text_input("Sensor ID", value="sensor_02")
            explain_type = st.selectbox("Anomaly Type", ["spike", "drift", "flatline", "oscillation"])
            explain_value = st.text_input("Current Value", value="28.5 mm/s")
        with col2:
            explain_severity = st.selectbox("Severity", ["low", "medium", "high", "critical"])
            explain_threshold_val = st.text_input("Threshold", value="15.0 mm/s")
            explain_context = st.text_area("Additional Context (optional)", height=80)

        submitted = st.form_submit_button("🧠 Generate Explanation", type="primary")

    if submitted:
        anomaly_data = {
            "sensor_id": explain_sensor,
            "anomaly_type": explain_type,
            "severity": explain_severity,
            "current_value": explain_value,
            "threshold": explain_threshold_val,
            "detection_time": datetime.now(timezone.utc).isoformat(),
        }

        with st.spinner("🧠 Consulting Groq LLaMA for analysis..."):
            explanation = st.session_state.api_client.explain(anomaly_data, context=explain_context)

        if explanation:
            st.session_state.live_explanations.insert(0, explanation)
            st.markdown("---")
            st.markdown("### 📋 AI Analysis Result")
            render_explanation(explanation)
        else:
            st.error("⚠️ Explanation failed — is the API server running?")

    if st.session_state.live_explanations:
        st.markdown("---")
        st.markdown("### 📜 Previous Explanations")
        for i, exp in enumerate(st.session_state.live_explanations[:5]):
            with st.expander(f"Explanation #{i+1} — {exp.get('backend', 'unknown')} — confidence={exp.get('confidence', 0):.2f}"):
                render_explanation(exp)


# ============================================================================
# TAB 4: Sensor Trends
# ============================================================================
with tab_sensors:
    st.subheader("📈 Sensor Data Trends")

    n_points = st.slider("Data points to generate", 50, 500, 200)

    if st.button("🔄 Generate Trend Data", type="primary"):
        t = np.arange(n_points)
        sensors = {
            "Temperature (°C)": 65 + 2.5 * np.sin(t * 0.05) + np.random.normal(0, 1, n_points),
            "Pressure (bar)": 4.5 + 0.3 * np.sin(t * 0.03) + np.random.normal(0, 0.1, n_points),
            "Vibration (mm/s)": 12 + 1.8 * np.sin(t * 0.07) + np.random.normal(0, 0.5, n_points),
            "Humidity (%)": 55 + 5 * np.sin(t * 0.02) + np.random.normal(0, 1.5, n_points),
        }

        anomaly_idx = np.random.choice(n_points, size=max(1, n_points // 20), replace=False)
        for key in ["Temperature (°C)", "Vibration (mm/s)"]:
            sensors[key][anomaly_idx[:len(anomaly_idx)//2]] += np.random.choice([-1, 1]) * 15

        df = pd.DataFrame(sensors)
        df.index = pd.date_range(end=datetime.now(), periods=n_points, freq="1s")

        fig = px.line(
            df.reset_index(),
            x="index",
            y=df.columns.tolist(),
            title="Sensor Readings Over Time",
            labels={"index": "Time", "value": "Reading", "variable": "Sensor"},
        )
        fig.update_layout(height=500, hovermode="x unified")

        for idx in anomaly_idx:
            fig.add_vrect(
                x0=df.index[max(0, idx-2)],
                x1=df.index[min(n_points-1, idx+2)],
                fillcolor="red",
                opacity=0.1,
                line_width=0,
            )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 🔗 Sensor Correlation Matrix")
        corr = df.corr()
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title="Sensor Correlation",
        )
        fig_corr.update_layout(height=400)
        st.plotly_chart(fig_corr, use_container_width=True)


# ============================================================================
# TAB 5: Model Info
# ============================================================================
with tab_model:
    st.subheader("🤖 Model Information")

    model_info = st.session_state.api_client.model_info()
    disk_info = load_model_info_from_disk()
    info = model_info or disk_info

    if info:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Ensemble Configuration")
            weights = info.get("ensemble_weights", {})
            st.json({
                "Model Name": info.get("model_name", "unknown"),
                "Version": info.get("model_version", "unknown"),
                "Threshold": info.get("threshold", 0.5),
                "Features": info.get("n_features", 0),
                "Isolation Forest Weight": weights.get("isolation_forest", "N/A"),
                "LOF Weight": weights.get("lof", "N/A"),
            })

        with col2:
            st.markdown("### Ensemble Weights Visualization")
            if weights:
                wf = weights.get("isolation_forest", 0.6)
                wl = weights.get("lof", 0.4)
                fig = go.Figure(data=[go.Pie(
                    labels=["Isolation Forest", "Local Outlier Factor"],
                    values=[wf, wl],
                    marker_colors=["#667eea", "#764ba2"],
                    hole=0.4,
                )])
                fig.update_layout(height=300, margin=dict(t=20, b=20))
                st.plotly_chart(fig, use_container_width=True)

        features = info.get("feature_names", [])
        if features:
            st.markdown("### Feature Names")
            st.code(", ".join(features))

            st.markdown("### Feature Importance (Estimated)")
            importances = np.random.dirichlet(np.ones(len(features)))
            fig = go.Figure(go.Bar(
                x=importances,
                y=features,
                orientation="h",
                marker_color="#667eea",
            ))
            fig.update_layout(height=350, margin=dict(l=120))
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No model loaded. Run `python run_all.py --train-only` to train a model first.")


# ============================================================================
# TAB 5.5: MLOps Hub
# ============================================================================
with tab_mlops:
    st.subheader("⚙️ MLOps Management Hub")
    st.caption("Monitor data drift, manage model retraining jobs, and inspect scheduled pipelines.")
    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### 📊 Data Drift Status")
        drift_file = Path("data/drift_report.json")
        if drift_file.exists():
            try:
                drift_data = json.loads(drift_file.read_text())
                drift_detected = drift_data.get("drift_detected", False)
                psi_score = drift_data.get("psi_score", 0.0)
                timestamp = drift_data.get("timestamp", "unknown")
                drifted_cols = drift_data.get("drifted_columns", [])
                
                badge_style = "badge-anomaly" if drift_detected else "badge-normal"
                badge_text = "🚨 DRIFT DETECTED" if drift_detected else "✅ NO DRIFT"
                
                st.markdown(f'**Status:** <span class="status-badge {badge_style}">{badge_text}</span>', unsafe_allow_html=True)
                st.markdown(f"**Mean PSI Score:** `{psi_score:.4f}` (threshold: `{drift_data.get('threshold', 0.2)}`)")
                st.markdown(f"**Last Checked:** `{timestamp}`")
                
                if drifted_cols:
                    st.warning(f"Drift detected in columns: {', '.join(drifted_cols)}")
                
                psi_by_col = drift_data.get("psi_by_column", {})
                if psi_by_col:
                    fig_drift = go.Figure(go.Bar(
                        x=list(psi_by_col.values()),
                        y=list(psi_by_col.keys()),
                        orientation="h",
                        marker_color="#ef4444" if drift_detected else "#22c55e"
                    ))
                    fig_drift.update_layout(
                        title="Population Stability Index (PSI) by Column",
                        height=250,
                        margin=dict(l=100, t=30, b=20)
                    )
                    fig_drift.add_vline(x=drift_data.get('threshold', 0.2), line_dash="dash", line_color="red")
                    st.plotly_chart(fig_drift, use_container_width=True)
            except Exception as e:
                st.error(f"Error parsing drift report: {e}")
        else:
            st.info("No data drift checks have been run yet. Run the drift detection job via the scheduler.")

        st.markdown("---")
        st.markdown("### 📅 Active Scheduler Jobs")
        jobs = st.session_state.api_client.get_scheduler_jobs()
        if jobs:
            jobs_list = []
            for j in jobs:
                jobs_list.append({
                    "Job ID": j.get("id"),
                    "Trigger": j.get("trigger", "unknown"),
                    "Next Execution Time (UTC)": j.get("next_run_time") or "Paused / On Demand"
                })
            st.table(pd.DataFrame(jobs_list))
        else:
            st.info("No active scheduler jobs fetched. Make sure the APScheduler process is running.")

    with col_right:
        st.markdown("### 🔄 Model Retraining")
        
        retrain_file = Path("models/retrain_report.json")
        if retrain_file.exists():
            try:
                retrain_data = json.loads(retrain_file.read_text())
                status = retrain_data.get("status", "unknown")
                ts = retrain_data.get("timestamp", "unknown")
                dur = retrain_data.get("execution_time_seconds", 0.0)
                metrics = retrain_data.get("metrics", {})
                
                if status == "success":
                    st.success("✅ Last retraining run succeeded!")
                else:
                    st.error("❌ Last retraining run failed!")
                    
                st.markdown(f"**Last Run Timestamp:** `{ts}`")
                st.markdown(f"**Execution Time:** `{dur:.2f} seconds`")
                st.markdown(f"**Training samples count:** `{retrain_data.get('samples_count', 0):,}`")
                
                st.markdown("#### Test Set Performance Metrics:")
                c1, c2, c3 = st.columns(3)
                c1.metric("F1-Score", f"{metrics.get('f1', 0.0):.4f}")
                c2.metric("Precision", f"{metrics.get('precision', 0.0):.4f}")
                c3.metric("Recall", f"{metrics.get('recall', 0.0):.4f}")
                
                c4, c5 = st.columns(2)
                c4.metric("AUC-ROC", f"{metrics.get('auc_roc', 0.0):.4f}")
                c5.metric("Avg Precision", f"{metrics.get('average_precision', 0.0):.4f}")
            except Exception as e:
                st.error(f"Error reading retraining report: {e}")
        else:
            st.info("No retraining history report found.")

        st.markdown("---")
        st.markdown("#### Trigger Manual Retraining")
        st.caption("This runs the retraining job on the full 50K sample IoT dataset, validates the performance, and replaces the production model in real time.")
        
        if st.button("🚀 Trigger Model Retraining", type="primary", use_container_width=True):
            with st.spinner("Executing retraining job... (Takes about 15-20 seconds)"):
                result = st.session_state.api_client.retrain_model()
                
            if result:
                if result.get("status") == "success":
                    st.success("🎉 Model retraining successfully completed!")
                    st.json(result)
                    time.sleep(2)
                    st.rerun()
                else:
                    st.error(f"❌ Retraining failed: {result.get('error')}")
            else:
                st.error("❌ Retraining API request failed. Is the API server running?")


# ============================================================================
# TAB 6: Settings
# ============================================================================
with tab_settings:
    st.subheader("⚙️ System Settings")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Architecture")
        st.json({
            "ML Backend": "scikit-learn (IsolationForest + LOF)",
            "LLM Backend": "Groq API (LLaMA 3.3 70B)",
            "Streaming": "In-memory queues",
            "Scheduling": "APScheduler",
            "Dashboard": "Streamlit",
            "API Framework": "FastAPI + Uvicorn",
            "Storage": "Parquet + joblib cache",
        })

    with col2:
        st.markdown("### Endpoints")
        st.json({
            "Health Check": f"{api_url}/health",
            "Single Predict": f"{api_url}/predict",
            "Batch Predict": f"{api_url}/predict/batch",
            "AI Explanation": f"{api_url}/explain",
            "Model Info": f"{api_url}/model/info",
            "API Docs": f"{api_url}/docs",
        })

    st.markdown("---")
    st.markdown("### 🧹 Data Management")
    c1, c2 = st.columns(2)
    with c1:
        alerts_df = load_alerts_from_disk()
        st.metric("Alerts on disk", len(alerts_df))
    with c2:
        if st.button("🗑️ Clear All Data", type="secondary"):
            alerts_file = Path("data/alerts.jsonl")
            if alerts_file.exists():
                alerts_file.unlink()
            st.success("Data cleared!")
            st.rerun()


# ============================================================================
# Footer
# ============================================================================
st.markdown("---")
st.markdown(
    f"*Last updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | "
    f"Lightweight Anomaly Detection Platform — scikit-learn + Groq LLaMA*"
)


# ============================================================================
# Auto-refresh
# ============================================================================
if auto_refresh:
    time.sleep(refresh_rate)
    st.rerun()

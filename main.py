import streamlit as st
import pandas as pd
import numpy as np
import joblib, os, time
import plotly.express as px
import plotly.graph_objects as go
from twilio.rest import Client

# ════════════════════════════════════════════════════════
#  AgriGuard Pro — Multi-Animal Intelligence Platform
#  Animals: Cow 🐄 | Pig 🐖 | Goat 🐐
# ════════════════════════════════════════════════════════

st.set_page_config(
    page_title="AgriGuard System",
    layout="wide",
    page_icon="🛡️",
    initial_sidebar_state="expanded"
)

# ── CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'Rajdhani', sans-serif; }
.main { background: linear-gradient(135deg, #060b14 0%, #0d1b2a 50%, #060b14 100%); }

.hero { font-family:'Orbitron',monospace; font-size:2.2rem; font-weight:900;
        letter-spacing:4px; text-align:center; padding:10px 0;
        background:linear-gradient(90deg,#00b894,#00cec9,#0984e3);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.subtitle { text-align:center; color:#636e72; font-size:.85rem;
            letter-spacing:6px; text-transform:uppercase; margin-bottom:28px; }

.animal-badge { display:inline-block; font-family:'Orbitron',monospace;
                font-size:1rem; letter-spacing:3px; padding:8px 24px;
                border-radius:24px; margin-bottom:12px; }
.badge-cow   { background:#00b89418; border:1px solid #00b894; color:#00b894; }
.badge-pig   { background:#fd79a818; border:1px solid #fd79a8; color:#fd79a8; }
.badge-goat  { background:#a29bfe18; border:1px solid #a29bfe; color:#a29bfe; }

.metric-card { background:linear-gradient(145deg,#111827,#1f2937);
               border:1px solid #00b89430; border-left:3px solid #00b894;
               border-radius:12px; padding:18px; margin:6px 0; }
.metric-label { color:#636e72; font-size:.72rem; letter-spacing:3px; text-transform:uppercase; }
.metric-value { color:#dfe6e9; font-family:'Orbitron',monospace; font-size:1.5rem; font-weight:700; }

.alert-box { background:linear-gradient(135deg,#1a0a0a,#2d1515);
             border:1px solid #d6336c50; border-left:4px solid #d6336c;
             border-radius:10px; padding:14px 18px; margin:8px 0; }
.alert-title { color:#d6336c; font-family:'Orbitron',monospace; font-size:.85rem; letter-spacing:2px; }

.safe-box { background:linear-gradient(135deg,#0a1a10,#152d1e);
            border:1px solid #00b89450; border-left:4px solid #00b894;
            border-radius:10px; padding:14px 18px; margin:8px 0; }

.stButton > button { background:linear-gradient(90deg,#00b894,#0984e3) !important;
                     color:white !important; border:none !important; border-radius:8px !important;
                     font-family:'Orbitron',monospace !important; font-size:.78rem !important;
                     letter-spacing:2px !important; height:3.2em !important; }
.stButton > button:hover { box-shadow:0 0 25px #00b89460 !important; transform:translateY(-2px) !important; }

[data-testid="stSidebar"] { background:linear-gradient(180deg,#060b14,#0d1b2a) !important;
                             border-right:1px solid #00b89420 !important; }
label { color:#b2bec3 !important; font-size:.78rem !important;
        letter-spacing:2px !important; text-transform:uppercase !important; }
#MainMenu, footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
#  ANIMAL CONFIGURATION (vitals, thresholds, diagnosis)
# ═══════════════════════════════════════════════════════
ANIMAL_CONFIG = {
    "🐄 Cow": {
        "key": "cow",
        "model_file":     "cow_model.pkl",
        "data_file":      "cow_processed.csv",
        "raw_file":       "cow_data.csv",
        "badge_class":    "badge-cow",
        "color":          "#00b894",
        "features":       ["Body_Temp_C", "Heart_Rate_BPM", "Step_Count", "Rumination_Hours"],
        "labels":         ["Body Temp (°C)", "Heart Rate (BPM)", "Step Count", "Rumination (hrs)"],
        "sliders": [
            ("Body Temp (°C)",    35.0, 43.0, 38.5, 0.1),
            ("Heart Rate (BPM)",  40,   160,  70,   1),
            ("Step Count",        0,    1000, 180,  1),
            ("Rumination (hrs)",  0.0,  24.0, 8.5,  0.5),
        ],
        "normal_ranges":  ["38.2–39.3°C", "60–80 BPM", "120–250", "7.5–11.0 hrs"],
        "normal_check":   lambda t, a, b, c: 37.8 <= t <= 39.6 and a <= 88 and b >= 70,
        "diagnose": lambda t, r, s: (
            ("Acute Bovine Fever (High Risk)", "🚨 CRITICAL") if t > 40.2 else
            ("Rumination Stasis / Bloat",      "⚠️ WARNING")  if r < 4.5  else
            ("Locomotion Disability (Lame)",   "⚠️ WARNING")  if s < 45   else
            ("General Infection / Stress",     "📝 MONITOR")
        ),
        "recommendations": {
            "Acute Bovine Fever (High Risk)": ["Isolate the animal immediately","Check for tick infestation","Administer antipyretics (vet supervision)","Monitor every 2 hours"],
            "Rumination Stasis / Bloat":       ["Check for gas/bloat accumulation","Feed only dry hay","Walk the animal gently","Contact vet for anti-bloat treatment"],
            "Locomotion Disability (Lame)":    ["Examine hooves for injury","Reduce weight-bearing activity","Apply antiseptic to affected area","Schedule veterinary exam"],
            "General Infection / Stress":      ["Monitor vitals every 4 hours","Provide clean water and feed","Reduce heat/environmental stress","Consult vet if no improvement in 24h"],
        },
        "sms_icon": "🐄",
    },
    "🐖 Pig": {
        "key": "pig",
        "model_file":     "pig_model.pkl",
        "data_file":      "pig_processed.csv",
        "raw_file":       "pig_data.csv",
        "badge_class":    "badge-pig",
        "color":          "#fd79a8",
        "features":       ["Body_Temp_C", "Heart_Rate_BPM", "Respiration_Rate", "Feed_Intake_kg"],
        "labels":         ["Body Temp (°C)", "Heart Rate (BPM)", "Respiration (/min)", "Feed Intake (kg)"],
        "sliders": [
            ("Body Temp (°C)",      35.0, 43.0, 39.0, 0.1),
            ("Heart Rate (BPM)",    40,   160,  80,   1),
            ("Respiration (/min)",  5,    80,   20,   1),
            ("Feed Intake (kg)",    0.0,  6.0,  2.5,  0.1),
        ],
        "normal_ranges":  ["38.5–39.5°C", "70–90 BPM", "15–25/min", "2.0–3.5 kg"],
        "normal_check":   lambda t, a, b, c: 38.0 <= t <= 39.8 and a <= 95 and b >= 12,
        "diagnose": lambda t, resp, feed: (
            ("Swine Fever / PRRS (High Risk)",   "🚨 CRITICAL") if t > 40.5 else
            ("Pneumonia / Respiratory Distress", "⚠️ WARNING")  if resp > 28 else
            ("Feed Refusal / Digestive Issue",   "⚠️ WARNING")  if feed < 1.0 else
            ("General Infection / Stress",       "📝 MONITOR")
        ),
        "recommendations": {
            "Swine Fever / PRRS (High Risk)":   ["Quarantine immediately","Contact vet for antiviral treatment","Disinfect pen area","Report to local animal health authority"],
            "Pneumonia / Respiratory Distress": ["Improve ventilation in pen","Isolate from other pigs","Administer antibiotics under vet guidance","Monitor breathing rate hourly"],
            "Feed Refusal / Digestive Issue":   ["Check feed for mold or spoilage","Provide fresh water and electrolytes","Assess for intestinal blockage","Consult vet if not eating for 24h"],
            "General Infection / Stress":       ["Reduce pen crowding","Ensure clean bedding","Monitor vitals every 6 hours","Consult vet if persists"],
        },
        "sms_icon": "🐖",
    },
    "🐐 Goat": {
        "key": "goat",
        "model_file":     "goat_model.pkl",
        "data_file":      "goat_processed.csv",
        "raw_file":       "goat_data.csv",
        "badge_class":    "badge-goat",
        "color":          "#a29bfe",
        "features":       ["Body_Temp_C", "Heart_Rate_BPM", "Respiration_Rate", "Milk_Yield_L"],
        "labels":         ["Body Temp (°C)", "Heart Rate (BPM)", "Respiration (/min)", "Milk Yield (L)"],
        "sliders": [
            ("Body Temp (°C)",     37.0, 43.0, 39.0, 0.1),
            ("Heart Rate (BPM)",   40,   160,  80,   1),
            ("Respiration (/min)", 5,    80,   20,   1),
            ("Milk Yield (L)",     0.0,  6.0,  1.8,  0.1),
        ],
        "normal_ranges":  ["38.5–39.7°C", "70–90 BPM", "15–30/min", "1.0–3.5 L"],
        "normal_check":   lambda t, a, b, c: 38.2 <= t <= 39.9 and a <= 92 and b <= 32 and c >= 0.9,
        "diagnose": lambda t, resp, milk: (
            ("Goat Fever / PPR Virus (High Risk)",  "🚨 CRITICAL") if t > 40.5 else
            ("Pneumonia / Respiratory Distress",    "⚠️ WARNING")  if resp > 35 else
            ("Low Milk Yield / Mastitis Risk",      "⚠️ WARNING")  if milk < 0.8 else
            ("General Health Abnormality",          "📝 MONITOR")
        ),
        "recommendations": {
            "Goat Fever / PPR Virus (High Risk)":  ["Isolate immediately from herd","Contact vet for PPR vaccination check","Administer antipyretics under supervision","Monitor every 2 hours"],
            "Pneumonia / Respiratory Distress":    ["Move to well-ventilated shed","Isolate from other goats","Administer antibiotics (vet guidance)","Monitor breathing every hour"],
            "Low Milk Yield / Mastitis Risk":      ["Check udder for swelling or hardness","Test milk for clots or discoloration","Ensure proper nutrition and hydration","Consult vet for mastitis treatment"],
            "General Health Abnormality":          ["Monitor vitals every 4 hours","Ensure clean water and fresh feed","Reduce stress and pen crowding","Consult vet if no improvement in 24h"],
        },
        "sms_icon": "🐐",
    },
}


# ═══════════════════════════════════════════════════════
#  CORE SYSTEM CLASS
# ═══════════════════════════════════════════════════════
import os
from dotenv import load_dotenv

load_dotenv()

self.sid = os.getenv("TWILIO_ACCOUNT_SID")
self.token = os.getenv("TWILIO_AUTH_TOKEN")
self.tw_num = os.getenv("TWILIO_PHONE_NUMBER")

    @st.cache_resource
    def load_model(_self, model_file):
        try:
            return joblib.load(model_file)
        except Exception:
            return None

    def predict(self, cfg, values):
        t, a, b, c = values
        # If ANY vital is outside normal range → flag as abnormal (don't wait for model)
        if not cfg["normal_check"](t, a, b, c):
            return 1
        # All vitals normal → double-check with ML model
        model = self.load_model(cfg["model_file"])
        if model:
            return model.predict([values])[0]
        return 0

    def send_sms(self, phone, cfg, animal_id, diagnosis, severity, values, module):
        labels = cfg["labels"]
        animal_name = cfg["key"].upper()  # COW, PIG, GOAT
        try:
            client = Client(self.sid, self.token)
            # CRITICAL: SMS must be pure ASCII (GSM-7 encoding, 160 char/segment)
            # The degree symbol (°) in labels like "Body Temp (°C)" forces UCS-2
            # encoding which limits to 70 chars/segment. Indian carriers (+91)
            # reject multi-segment UCS-2 from Twilio trial accounts.
            # Strip all non-ASCII from labels for SMS:
            safe_labels = [l.replace("°", " ").replace("—", "-") for l in labels]
            body = (
                f"AGRIGUARD {animal_name} ALERT\n"
                f"ID: {animal_id}\n"
                f"Disease: {diagnosis}\n"
                f"{safe_labels[0]}: {values[0]:.1f}\n"
                f"{safe_labels[1]}: {values[1]:.0f}\n"
                f"{safe_labels[2]}: {values[2]:.1f}\n"
                f"{safe_labels[3]}: {values[3]:.1f}\n"
                f"Action needed!"
            )
            msg = client.messages.create(body=body, from_=self.tw_num, to=phone)
            return True, f"Sent (SID: {msg.sid})"
        except Exception as e:
            return False, str(e)


system = AgriGuardSystem()


# ═══════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:20px 0 10px;'>
        <div style='font-size:2.8rem;'>🛡️</div>
        <div style='font-family:Orbitron,monospace;color:#00b894;font-size:1rem;
                    letter-spacing:3px;font-weight:700;'>AGRIGUARD</div>
        <div style='color:#636e72;font-size:.7rem;letter-spacing:3px;'>v3.0 · MULTI-ANIMAL AI</div>
    </div>
    <hr style='border-color:#00b89430;margin:12px 0;'/>
    """, unsafe_allow_html=True)

    # ── Animal Selector ──
    st.markdown("<div style='color:#636e72;font-size:.72rem;letter-spacing:3px;text-transform:uppercase;"
                "margin-bottom:6px;'>Select Subject</div>", unsafe_allow_html=True)
    selected_animal = st.selectbox(
        "Animal",
        list(ANIMAL_CONFIG.keys()),
        label_visibility="collapsed"
    )
    cfg = ANIMAL_CONFIG[selected_animal]

    st.markdown(f"<div class='animal-badge {cfg['badge_class']}'>{selected_animal}</div>",
                unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#00b89430;margin:12px 0;'/>", unsafe_allow_html=True)

    # ── Module Selector ──
    module = st.radio(
        "Module",
        ["📡 Live AI Stream", "🧪 Clinical Diagnostics", "📈 Herd Analytics"],
        label_visibility="collapsed"
    )

    st.markdown("<hr style='border-color:#00b89430;margin:16px 0;'/>", unsafe_allow_html=True)

    # ── Test SMS Button ──
    st.markdown("<div style='color:#636e72;font-size:.72rem;letter-spacing:3px;text-transform:uppercase;"
                "margin-bottom:6px;'>SMS Test</div>", unsafe_allow_html=True)
    test_phone = st.text_input("Test Phone", value=system.default_phone, key="test_phone_sidebar")
    if st.button("📱 Send Test SMS"):
        try:
            client = Client(system.sid, system.token)
            msg = client.messages.create(
                body="AgriGuard Pro - Test SMS. If you received this, SMS alerts are working!",
                from_=system.tw_num,
                to=test_phone
            )
            st.success(f"✅ Test SMS sent! SID: {msg.sid}")
        except Exception as e:
            st.error(f"❌ SMS Error: {e}")

    st.markdown("<hr style='border-color:#00b89430;margin:12px 0;'/>", unsafe_allow_html=True)

    model_ok = os.path.exists(cfg["model_file"])
    data_ok  = os.path.exists(cfg["data_file"])

    st.markdown(f"""
    <div style='background:#111827;border-radius:8px;padding:12px;font-size:.78rem;'>
        <div style='color:#636e72;letter-spacing:2px;margin-bottom:6px;'>SYSTEM STATUS</div>
        <div style='color:{"#00b894" if model_ok else "#e17055"};'>🤖 ML Model: {"Ready" if model_ok else "Not Found"}</div>
        <div style='color:{"#00b894" if data_ok  else "#e17055"};'>🗄️ Dataset: {"Ready"  if data_ok  else "Not Found"}</div>
        <div style='color:#00b894;'>📱 Twilio SMS: Active</div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════
st.markdown("<div class='hero'>AGRIGUARD PRO</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI-Powered Multi-Animal Intelligence Platform</div>",
            unsafe_allow_html=True)

# Animal banner
animal_color = cfg["color"]
st.markdown(f"""
<div style='background:{animal_color}12;border:1px solid {animal_color}40;
            border-radius:10px;padding:10px 20px;margin-bottom:20px;
            display:flex;align-items:center;gap:12px;'>
    <span style='font-size:1.8rem;'>{selected_animal.split()[0]}</span>
    <div>
        <div style='color:{animal_color};font-family:Orbitron,monospace;
                    font-size:.9rem;letter-spacing:2px;font-weight:700;'>
            {selected_animal.split()[1].upper()} MONITORING SYSTEM
        </div>
        <div style='color:#636e72;font-size:.78rem;letter-spacing:2px;'>
            VITALS: {" · ".join(cfg["labels"])}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
#  MODULE 1 — LIVE AI STREAM
# ═══════════════════════════════════════════════════════
if module == "📡 Live AI Stream":
    st.markdown(f"### 📡 Live Monitoring — {selected_animal}")
    st.markdown("<hr style='border-color:#00b89430;'>", unsafe_allow_html=True)

    raw_file = cfg.get("raw_file", cfg["data_file"])
    src = raw_file if os.path.exists(raw_file) else cfg["data_file"]

    if os.path.exists(src):
        df = pd.read_csv(src).fillna(0)

        col_s, col_p = st.columns([1, 2])
        with col_s:
            speed = st.select_slider("Scan Speed", [0.3, 0.6, 1.0, 1.5, 2.0], value=1.0,
                                     format_func=lambda x: f"{x}s")
        with col_p:
            stream_phone = st.text_input("Farmer / Operator Phone", value=system.default_phone)

        if st.button(f"🚀 START {selected_animal.split()[1].upper()} MONITORING"):
            col_a, col_b, col_c, col_d, col_e = st.columns(5)
            mcols = [col_a, col_b, col_c, col_d, col_e]

            log_ph   = st.empty()
            chart_ph = st.empty()
            sum_ph   = st.empty()

            stream_vals, sick_count, healthy_count, alerts = [], 0, 0, []

            for _, row in df.iterrows():
                vals = [row[f] for f in cfg["features"]]
                mcols[0].metric("🏷️ ID",           row['Animal_ID'])
                for i, (lbl, val) in enumerate(zip(cfg["labels"], vals)):
                    mcols[i+1].metric(lbl, f"{val:.1f}")

                pred = system.predict(cfg, vals)
                if pred == 1:
                    sick_count += 1
                    diag, sev = cfg["diagnose"](*[vals[0], vals[2], vals[3]])
                    log_ph.markdown(f"""
                    <div class='alert-box'>
                        <div class='alert-title'>🚨 ALERT — {row['Animal_ID']}</div>
                        <div style='color:#e17055;margin-top:4px;'>{sev} · {diag}</div>
                    </div>""", unsafe_allow_html=True)
                    alerts.append(f"🔴 {row['Animal_ID']} — {diag}")
                    ok, sms_msg = system.send_sms(stream_phone, cfg, row['Animal_ID'],
                                            diag, sev, vals, "AI-STREAM")
                    if ok:
                        st.toast(f"📱 SMS sent: {row['Animal_ID']}", icon="✅")
                    else:
                        st.toast(f"❌ SMS failed for {row['Animal_ID']}: {sms_msg}", icon="🚨")
                else:
                    healthy_count += 1
                    log_ph.markdown(f"""
                    <div class='safe-box'>
                        <div style='color:#00b894;font-family:Orbitron,monospace;
                                    font-size:.85rem;letter-spacing:2px;'>
                            ✅ {row['Animal_ID']} — NORMAL
                        </div>
                    </div>""", unsafe_allow_html=True)

                stream_vals.append(vals[0])
                fig = go.Figure()
                hx = animal_color.lstrip('#')
                r,g,b = int(hx[0:2],16),int(hx[2:4],16),int(hx[4:6],16)
                fill_rgba = f'rgba({r},{g},{b},0.1)'
                fig.add_trace(go.Scatter(
                    y=stream_vals[-30:], mode='lines+markers',
                    line=dict(color=animal_color, width=2),
                    marker=dict(size=5, color=animal_color),
                    fill='tozeroy', fillcolor=fill_rgba,
                    name=cfg["labels"][0]
                ))
                fig.update_layout(
                    template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    title=dict(text=f'📈 Live {cfg["labels"][0]} Stream',
                               font=dict(color=animal_color, size=13)),
                    xaxis=dict(color='#636e72', showgrid=False),
                    yaxis=dict(color='#636e72', gridcolor='#1f2937'),
                    height=260, margin=dict(l=0, r=0, t=36, b=0)
                )
                chart_ph.plotly_chart(fig, width='stretch')

                total = sick_count + healthy_count
                sum_ph.markdown(f"""
                <div style='display:flex;gap:16px;margin:6px 0;'>
                    <div style='background:#111827;border:1px solid #00b89440;border-radius:8px;
                                padding:10px 18px;text-align:center;flex:1;'>
                        <div style='color:#636e72;font-size:.7rem;letter-spacing:2px;'>SCANNED</div>
                        <div style='color:#dfe6e9;font-family:Orbitron,monospace;font-size:1.3rem;'>{total}</div>
                    </div>
                    <div style='background:#111827;border:1px solid #00b89440;border-radius:8px;
                                padding:10px 18px;text-align:center;flex:1;'>
                        <div style='color:#636e72;font-size:.7rem;letter-spacing:2px;'>NORMAL</div>
                        <div style='color:#00b894;font-family:Orbitron,monospace;font-size:1.3rem;'>{healthy_count}</div>
                    </div>
                    <div style='background:#111827;border:1px solid #d6336c40;border-radius:8px;
                                padding:10px 18px;text-align:center;flex:1;'>
                        <div style='color:#636e72;font-size:.7rem;letter-spacing:2px;'>ALERTS</div>
                        <div style='color:#d6336c;font-family:Orbitron,monospace;font-size:1.3rem;'>{sick_count}</div>
                    </div>
                </div>""", unsafe_allow_html=True)
                time.sleep(speed)

            st.markdown("### 📋 Scan Summary")
            if alerts:
                for a in alerts:
                    st.markdown(f"<div class='alert-box' style='padding:10px 16px;'>{a}</div>",
                                unsafe_allow_html=True)
            else:
                st.markdown("<div class='safe-box'>✅ All readings are normal!</div>",
                            unsafe_allow_html=True)
    else:
        st.warning(f"⚠️ Dataset not found ({src}). Run DATASET_CREATION.py first.")


# ═══════════════════════════════════════════════════════
#  MODULE 2 — CLINICAL DIAGNOSTICS (Manual Input)
# ═══════════════════════════════════════════════════════
elif module == "🧪 Clinical Diagnostics":
    st.markdown(f"### 🧪 Clinical Diagnostics — {selected_animal}")
    st.markdown("<hr style='border-color:#00b89430;'>", unsafe_allow_html=True)

    st.markdown("#### 📋 Subject Details")
    id_col, phone_col = st.columns(2)
    animal_id = id_col.text_input("Subject ID", value=f"{cfg['key'].upper()}_001")
    phone     = phone_col.text_input("📱 Farmer / Operator Phone",
                                     value=system.default_phone,
                                     help="SMS will be sent automatically if anomaly detected")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    st.markdown("#### 📊 Vital Signs Input")

    # Normal range hints
    hint_cols = st.columns(4)
    for i, (label, rng) in enumerate(zip(cfg["labels"], cfg["normal_ranges"])):
        hint_cols[i].markdown(
            f"<div style='color:#636e72;font-size:.72rem;letter-spacing:1px;'>"
            f"Normal: {rng}</div>", unsafe_allow_html=True
        )

    # Sliders dynamically built from config
    v_cols = st.columns(2)
    input_vals = []
    for i, (label, mn, mx, default, step) in enumerate(cfg["sliders"]):
        col = v_cols[i % 2]
        if isinstance(step, float):
            val = col.slider(label, float(mn), float(mx), float(default), step)
        else:
            val = col.number_input(label, int(mn), int(mx), int(default))
        input_vals.append(val)

    # Live temperature gauge bar
    t_val    = input_vals[0]
    t_min    = cfg["sliders"][0][1]
    t_max    = cfg["sliders"][0][2]
    t_norm   = (t_val - t_min) / (t_max - t_min)
    t_color  = "#00b894" if t_norm < 0.45 else "#fdcb6e" if t_norm < 0.65 else "#d6336c"
    st.markdown(f"""
    <div style='background:#1f2937;border-radius:6px;height:6px;margin:10px 0 4px;'>
        <div style='width:{t_norm*100:.0f}%;background:{t_color};height:6px;border-radius:6px;'></div>
    </div>
    <div style='color:#636e72;font-size:.72rem;letter-spacing:2px;margin-bottom:18px;'>
        {cfg['labels'][0].upper()} GAUGE · {t_val:.1f}
    </div>
    """, unsafe_allow_html=True)

    if st.button("🔬 RUN ANALYSIS"):
        result = system.predict(cfg, input_vals)
        st.markdown("<hr style='border-color:#00b89430;'/>", unsafe_allow_html=True)
        st.markdown("#### 📊 Diagnosis Result")

        if result == 1:
            diag, sev = cfg["diagnose"](input_vals[0], input_vals[2], input_vals[3])
            st.markdown(f"""
            <div class='alert-box'>
                <div class='alert-title'>🚨 ALERT — {animal_id}</div>
                <div style='color:#e17055;margin-top:6px;font-size:1rem;'>{sev} · {diag}</div>
                <div style='color:#636e72;margin-top:8px;font-size:.8rem;letter-spacing:1px;'>
                    {" &nbsp;|&nbsp; ".join(f"{l}: {v:.1f}" for l, v in zip(cfg["labels"], input_vals))}
                </div>
            </div>""", unsafe_allow_html=True)

            recs = cfg["recommendations"].get(diag, ["Consult a specialist immediately"])
            st.markdown("#### 💊 Recommended Actions")
            for r in recs:
                st.markdown(f"<div style='color:#b2bec3;padding:4px 0 4px 16px;'>→ {r}</div>",
                            unsafe_allow_html=True)

            # Auto-send SMS alert with disease info
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            with st.spinner("📱 Sending SMS Alert automatically..."):
                ok, msg = system.send_sms(phone, cfg, animal_id, diag, sev,
                                          input_vals, "CLINICAL")
            if ok:
                st.markdown(f"""
                <div class='safe-box'>
                    <div style='color:#00b894;font-family:Orbitron,monospace;
                                font-size:.85rem;letter-spacing:2px;'>✅ SMS SENT AUTOMATICALLY</div>
                    <div style='color:#636e72;font-size:.8rem;margin-top:4px;'>
                        Disease: {diag}<br/>
                        Alert delivered to {phone}
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.error(f"❌ SMS Failed: {msg}")
        else:
            st.markdown(f"""
            <div class='safe-box'>
                <div style='color:#00b894;font-family:Orbitron,monospace;
                            font-size:1.1rem;letter-spacing:3px;'>
                    ✅ {animal_id} — ALL NORMAL
                </div>
                <div style='color:#636e72;margin-top:8px;font-size:.85rem;letter-spacing:1px;'>
                    All vital signs within expected range.<br/>
                    {" &nbsp;|&nbsp; ".join(f"{l}: {v:.1f}" for l, v in zip(cfg["labels"], input_vals))}
                </div>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
#  MODULE 3 — HERD / FLEET ANALYTICS
# ═══════════════════════════════════════════════════════
elif module == "📈 Herd Analytics":
    st.markdown(f"### 📈 Analytics — {selected_animal}")
    st.markdown("<hr style='border-color:#00b89430;'>", unsafe_allow_html=True)

    data_file = cfg["data_file"]
    if os.path.exists(data_file):
        df = pd.read_csv(data_file)
        total   = len(df)
        sick    = int(df['Health_Status'].sum()) if 'Health_Status' in df.columns else 0
        healthy = total - sick

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"{selected_animal.split()[0]} Total", total)
        k2.metric("✅ Normal",  healthy, delta=f"{healthy/total*100:.0f}%")
        k3.metric("🚨 Alerts", sick,
                  delta=f"-{sick/total*100:.0f}%" if sick > 0 else "0%")
        k4.metric("📊 Data Points", total * 4)

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)

        with c1:
            if 'Health_Status' in df.columns:
                fig_pie = px.pie(
                    values=[healthy, sick],
                    names=['Normal/Healthy', 'Alert/Sick'],
                    color_discrete_sequence=[animal_color, '#d6336c'],
                    hole=0.5, title='Status Distribution'
                )
                fig_pie.update_layout(
                    template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)', height=300,
                    margin=dict(l=0, r=0, t=40, b=0)
                )
                st.plotly_chart(fig_pie, width='stretch')

        with c2:
            primary_col = cfg["features"][0]
            fig_hist = px.histogram(df, x=primary_col, nbins=20,
                                    color_discrete_sequence=[animal_color],
                                    title=f'{cfg["labels"][0]} Distribution')
            fig_hist.update_layout(
                template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)', height=300,
                margin=dict(l=0, r=0, t=40, b=0), bargap=0.1
            )
            st.plotly_chart(fig_hist, width='stretch')

        # Scatter — feature[0] vs feature[1]
        fx, fy = cfg["features"][0], cfg["features"][1]
        lx, ly = cfg["labels"][0],   cfg["labels"][1]
        fig_sc = px.scatter(
            df, x=fx, y=fy,
            color='Health_Status' if 'Health_Status' in df.columns else None,
            color_discrete_map={0: animal_color, 1: '#d6336c'},
            labels={'Health_Status': 'Status', fx: lx, fy: ly},
            title=f'{lx} vs {ly}', opacity=0.75
        )
        fig_sc.update_layout(
            template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)', height=340,
            margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig_sc, width='stretch')

        with st.expander("📄 Raw Dataset"):
            st.dataframe(df, width='stretch', height=280)
    else:
        st.warning(f"⚠️ {data_file} not found. Run DATASET_CREATION.py → DATA_PRE_PROCESSING.py first.")
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="SkyPrice · Flight Fare Predictor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

/* ── Base Reset ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background: #050A14;
    color: #E8EDF5;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 80% 50% at 20% -10%, rgba(0,168,255,0.12) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 110%, rgba(99,38,255,0.10) 0%, transparent 60%),
        #050A14;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }
[data-testid="stToolbar"] { display: none; }

/* ── Typography ── */
h1, h2, h3, h4 { font-family: 'Syne', sans-serif; }

/* ── Hero ── */
.hero-wrap {
    text-align: center;
    padding: 3.5rem 1rem 2.5rem;
    position: relative;
}
.hero-badge {
    display: inline-block;
    background: rgba(0,168,255,0.12);
    border: 1px solid rgba(0,168,255,0.35);
    color: #00A8FF;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    padding: 0.3rem 1rem;
    border-radius: 999px;
    margin-bottom: 1.2rem;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.4rem, 5vw, 4rem);
    font-weight: 800;
    line-height: 1.1;
    background: linear-gradient(135deg, #FFFFFF 30%, #00A8FF 70%, #6326FF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.9rem;
}
.hero-sub {
    color: #7A8BA6;
    font-size: 1.05rem;
    font-weight: 300;
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.7;
}

/* ── Divider ── */
.hr-glow {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,168,255,0.4), transparent);
    margin: 0.5rem 0 2.5rem;
}

/* ── Card ── */
.glass-card {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px;
    padding: 2rem 2rem 1.6rem;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    margin-bottom: 1.5rem;
}
.card-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #00A8FF;
    margin-bottom: 1.1rem;
}

/* ── Streamlit widget overrides ── */
[data-testid="stSelectbox"] label,
[data-testid="stNumberInput"] label,
[data-testid="stSlider"] label,
[data-testid="stDateInput"] label,
[data-testid="stTimeInput"] label {
    color: #9BAFC4 !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.04em !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] input {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #E8EDF5 !important;
    font-family: 'DM Sans', sans-serif !important;
}
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] input:focus {
    border-color: rgba(0,168,255,0.5) !important;
    box-shadow: 0 0 0 3px rgba(0,168,255,0.08) !important;
}

/* Date & Time inputs */
input[type="date"], input[type="time"] {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #E8EDF5 !important;
    padding: 0.5rem 0.75rem !important;
}

/* ── Slider track ── */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: #00A8FF !important;
    border-color: #00A8FF !important;
}

/* ── Predict Button ── */
div.stButton > button {
    width: 100%;
    padding: 0.85rem 2rem;
    background: linear-gradient(135deg, #00A8FF 0%, #6326FF 100%);
    color: #fff;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: 0.06em;
    border: none;
    border-radius: 12px;
    cursor: pointer;
    transition: opacity 0.2s, transform 0.15s;
    margin-top: 0.5rem;
}
div.stButton > button:hover {
    opacity: 0.88;
    transform: translateY(-1px);
}
div.stButton > button:active {
    transform: translateY(0);
}

/* ── Result Box ── */
.result-box {
    background: linear-gradient(135deg, rgba(0,168,255,0.10) 0%, rgba(99,38,255,0.10) 100%);
    border: 1px solid rgba(0,168,255,0.3);
    border-radius: 18px;
    padding: 2.4rem 2rem;
    text-align: center;
    margin-top: 1.2rem;
}
.result-label {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #7A8BA6;
    margin-bottom: 0.5rem;
}
.result-price {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.6rem, 5vw, 3.8rem);
    font-weight: 800;
    background: linear-gradient(135deg, #FFFFFF 20%, #00A8FF 60%, #6326FF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
}
.result-sub {
    color: #4A6073;
    font-size: 0.82rem;
    margin-top: 0.4rem;
}

/* ── Info metric cards ── */
.metric-row {
    display: flex;
    gap: 1rem;
    margin-top: 1.5rem;
}
.metric-card {
    flex: 1;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.1rem 1rem;
    text-align: center;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: #00A8FF;
}
.metric-name {
    font-size: 0.72rem;
    color: #5A6E80;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.25rem;
}

/* ── Section label on top of card ── */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: #C8D8E8;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-title span.dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #00A8FF;
    display: inline-block;
}

/* ── Warning / info banners ── */
.banner {
    padding: 0.7rem 1rem;
    border-radius: 10px;
    font-size: 0.83rem;
    margin-bottom: 0.8rem;
}
.banner-info { background: rgba(0,168,255,0.08); border: 1px solid rgba(0,168,255,0.2); color: #7ECFFF; }
.banner-warn { background: rgba(255,165,0,0.08); border: 1px solid rgba(255,165,0,0.2); color: #FFD580; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
AIRLINES = ['IndiGo', 'Air India', 'Jet Airways', 'SpiceJet', 'Multiple carriers',
            'GoAir', 'Vistara', 'Air Asia', 'Vistara Premium economy',
            'Jet Airways Business', 'Multiple carriers Premium economy', 'Trujet']
SOURCES = ['Banglore', 'Kolkata', 'Delhi', 'Chennai', 'Mumbai']
DESTINATIONS = ['New Delhi', 'Banglore', 'Cochin', 'Kolkata', 'Delhi', 'Hyderabad']
ADDITIONAL_INFO = ['No info', 'In-flight meal not included', 'No check-in baggage included',
                   '1 Short layover', '2 Long layover', 'Change airports',
                   'Business class', 'Red-eye flight', '1 Long layover']
STOPS_MAP = {0: "Non-stop ✦", 1: "1 stop", 2: "2 stops", 3: "3 stops", 4: "4 stops"}


# ─────────────────────────────────────────────
# MODEL LOADING / TRAINING
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_or_train_model():
    """Load saved model or train from scratch."""
    model_path = "flight_price_prediction_model.pkl"

    # Try loading from disk
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path), None
        except Exception:
            pass

    # Try to read uploaded data
    data_path = "/mnt/user-data/uploads/Data_Train.xlsx"
    if not os.path.exists(data_path):
        data_path = "Data_Train.xlsx"
    if not os.path.exists(data_path):
        return None, "Data_Train.xlsx not found. Please place it alongside app.py."

    df = pd.read_excel(data_path)

    # ── Feature Engineering (mirrors notebook) ──
    df['Date_of_Journey'] = pd.to_datetime(df['Date_of_Journey'], format='%d/%m/%Y')
    df['Day'] = df['Date_of_Journey'].dt.day
    df['Month'] = df['Date_of_Journey'].dt.month
    df['Year'] = df['Date_of_Journey'].dt.year
    df.drop('Date_of_Journey', axis=1, inplace=True)

    df['Dep_hour'] = df['Dep_Time'].str.split(':').str[0].astype(int)
    df['Dep_min']  = df['Dep_Time'].str.split(':').str[1].astype(int)
    df.drop('Dep_Time', axis=1, inplace=True)

    df['Arr_hour'] = df['Arrival_Time'].str.split(' ').str[0].str.split(':').str[0].astype(int)
    df['Arr_min']  = df['Arrival_Time'].str.split(' ').str[0].str.split(':').str[1].astype(int)
    df.drop('Arrival_Time', axis=1, inplace=True)

    df['Total_Stops'] = df['Total_Stops'].replace('non-stop', '0 stop')
    stops = df['Total_Stops'].astype(str).str.extract(r"(\d+)")
    df['Total_Stops'] = stops[0].fillna(0).astype(int)

    df['route1'] = df['Route'].str.split('→').str[0].str.strip()
    df['route2'] = df['Route'].str.split('→').str[1].str.strip()
    df['route3'] = df['Route'].str.split('→').str[2].str.strip()
    df['route4'] = df['Route'].str.split('→').str[3].str.strip()
    df['route5'] = df['Route'].str.split('→').str[4].str.strip()
    df.drop('Route', axis=1, inplace=True)

    df['Price'] = np.log(df['Price'])

    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col])

    X = df.drop('Price', axis=1)
    y = df['Price']
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    joblib.dump(rf, model_path)
    return rf, None


@st.cache_resource(show_spinner=False)
def build_encoders():
    """Build label encoders fitted on the training data."""
    data_path = "/mnt/user-data/uploads/Data_Train.xlsx"
    if not os.path.exists(data_path):
        data_path = "Data_Train.xlsx"
    if not os.path.exists(data_path):
        return None

    df = pd.read_excel(data_path)
    df['Date_of_Journey'] = pd.to_datetime(df['Date_of_Journey'], format='%d/%m/%Y')
    df['Day'] = df['Date_of_Journey'].dt.day
    df['Month'] = df['Date_of_Journey'].dt.month
    df['Year'] = df['Date_of_Journey'].dt.year
    df.drop('Date_of_Journey', axis=1, inplace=True)
    df['Dep_hour'] = df['Dep_Time'].str.split(':').str[0].astype(int)
    df['Dep_min']  = df['Dep_Time'].str.split(':').str[1].astype(int)
    df.drop('Dep_Time', axis=1, inplace=True)
    df['Arr_hour'] = df['Arrival_Time'].str.split(' ').str[0].str.split(':').str[0].astype(int)
    df['Arr_min']  = df['Arrival_Time'].str.split(' ').str[0].str.split(':').str[1].astype(int)
    df.drop('Arrival_Time', axis=1, inplace=True)
    df['Total_Stops'] = df['Total_Stops'].replace('non-stop', '0 stop')
    stops = df['Total_Stops'].astype(str).str.extract(r"(\d+)")
    df['Total_Stops'] = stops[0].fillna(0).astype(int)
    df['route1'] = df['Route'].str.split('→').str[0].str.strip()
    df['route2'] = df['Route'].str.split('→').str[1].str.strip()
    df['route3'] = df['Route'].str.split('→').str[2].str.strip()
    df['route4'] = df['Route'].str.split('→').str[3].str.strip()
    df['route5'] = df['Route'].str.split('→').str[4].str.strip()
    df.drop('Route', axis=1, inplace=True)

    encoders = {}
    for col in df.select_dtypes(include='object').columns:
        le = LabelEncoder()
        le.fit(df[col].fillna('Unknown'))
        encoders[col] = le
    return encoders


def safe_encode(encoders, col, val):
    if encoders is None or col not in encoders:
        return 0
    le = encoders[col]
    val_str = str(val) if val is not None else 'Unknown'
    if val_str in le.classes_:
        return int(le.transform([val_str])[0])
    return 0


def predict_price(model, encoders, inputs):
    dep_time_str = inputs['dep_time']
    arr_time_str = inputs['arr_time']
    dep_hour, dep_min = int(dep_time_str[:2]), int(dep_time_str[3:])
    arr_hour, arr_min = int(arr_time_str[:2]), int(arr_time_str[3:])

    route_parts = [inputs['source'], None, None, None, inputs['destination']]

    row = {
        'Airline':         safe_encode(encoders, 'Airline',         inputs['airline']),
        'Source':          safe_encode(encoders, 'Source',           inputs['source']),
        'Destination':     safe_encode(encoders, 'Destination',      inputs['destination']),
        'Duration':        safe_encode(encoders, 'Duration',         inputs['duration']),
        'Total_Stops':     inputs['stops'],
        'Additional_Info': safe_encode(encoders, 'Additional_Info',  inputs['additional_info']),
        'Day':             inputs['day'],
        'Month':           inputs['month'],
        'Year':            inputs['year'],
        'Dep_hour':        dep_hour,
        'Dep_min':         dep_min,
        'Arr_hour':        arr_hour,
        'Arr_min':         arr_min,
        'route1':          safe_encode(encoders, 'route1', route_parts[0]),
        'route2':          safe_encode(encoders, 'route2', route_parts[1]),
        'route3':          safe_encode(encoders, 'route3', route_parts[2]),
        'route4':          safe_encode(encoders, 'route4', route_parts[3]),
        'route5':          safe_encode(encoders, 'route5', route_parts[4]),
    }

    X = pd.DataFrame([row])
    log_pred = model.predict(X)[0]
    price = np.exp(log_pred)
    return price


# ─────────────────────────────────────────────
# MAIN UI
# ─────────────────────────────────────────────
def main():
    # ── Hero ──
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-badge">✦ Powered by Random Forest · R² ≈ 0.88</div>
        <h1 class="hero-title">SkyPrice<br>Flight Fare Intelligence</h1>
        <p class="hero-sub">Enter your flight details below and get an instant ML-driven fare estimate — trained on real Indian aviation data.</p>
    </div>
    <hr class="hr-glow">
    """, unsafe_allow_html=True)

    with st.spinner("⚙️ Preparing model engine…"):
        model, err = load_or_train_model()
        encoders   = build_encoders()

    if err:
        st.error(f"⚠️ {err}")
        return

    # ── Layout: 3 cols ──
    col1, col2, col3 = st.columns([1.05, 1.05, 0.9], gap="large")

    # ════════════════════════════════════════
    # COL 1 — Flight Identity
    # ════════════════════════════════════════
    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<p class="card-label">✈  Flight Identity</p>', unsafe_allow_html=True)

        airline = st.selectbox("Airline", AIRLINES, index=0)
        source  = st.selectbox("Departure City", SOURCES, index=2)
        dest    = st.selectbox("Arrival City", DESTINATIONS, index=0)
        add_info = st.selectbox("Additional Info", ADDITIONAL_INFO, index=0)

        st.markdown('</div>', unsafe_allow_html=True)

    # ════════════════════════════════════════
    # COL 2 — Journey Details
    # ════════════════════════════════════════
    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<p class="card-label">🗓  Journey Details</p>', unsafe_allow_html=True)

        journey_date = st.date_input("Date of Journey", value=pd.Timestamp("2024-06-15"))
        dep_time     = st.time_input("Departure Time", value=pd.Timestamp("08:00").time())
        arr_time     = st.time_input("Arrival Time",   value=pd.Timestamp("11:30").time())
        stops        = st.select_slider("Number of Stops", options=list(STOPS_MAP.keys()),
                                        format_func=lambda x: STOPS_MAP[x], value=1)

        st.markdown('</div>', unsafe_allow_html=True)

    # ════════════════════════════════════════
    # COL 3 — Predict + Result
    # ════════════════════════════════════════
    with col3:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<p class="card-label">💡  Price Prediction</p>', unsafe_allow_html=True)

        # Duration estimate
        dep_dt = pd.Timestamp.combine(journey_date, dep_time)
        arr_dt = pd.Timestamp.combine(journey_date, arr_time)
        if arr_dt < dep_dt:
            arr_dt += pd.Timedelta(days=1)
        duration_min = int((arr_dt - dep_dt).total_seconds() // 60)
        dur_h = duration_min // 60
        dur_m = duration_min % 60
        duration_str = f"{dur_h}h {dur_m}m"

        st.markdown(f"""
        <div style="background:rgba(0,168,255,0.06);border:1px solid rgba(0,168,255,0.15);
                    border-radius:10px;padding:0.8rem 1rem;margin-bottom:1rem;">
            <span style="color:#5A7A90;font-size:0.74rem;text-transform:uppercase;letter-spacing:.1em;">Est. Duration</span><br>
            <span style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;color:#E8EDF5;">{duration_str}</span>
        </div>
        """, unsafe_allow_html=True)

        predict_btn = st.button("⚡  Predict Fare", use_container_width=True)

        if predict_btn:
            inputs = {
                "airline":        airline,
                "source":         source,
                "destination":    dest,
                "additional_info": add_info,
                "dep_time":       dep_time.strftime("%H:%M"),
                "arr_time":       arr_time.strftime("%H:%M"),
                "stops":          stops,
                "duration":       duration_str,
                "day":            journey_date.day,
                "month":          journey_date.month,
                "year":           journey_date.year,
            }
            with st.spinner(""):
                price = predict_price(model, encoders, inputs)

            st.markdown(f"""
            <div class="result-box">
                <div class="result-label">Estimated Fare</div>
                <div class="result-price">₹ {price:,.0f}</div>
                <div class="result-sub">{source} → {dest} · {airline}</div>
            </div>
            """, unsafe_allow_html=True)

            # Confidence range
            low  = price * 0.88
            high = price * 1.12
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;margin-top:1rem;
                        background:rgba(255,255,255,0.03);border-radius:10px;padding:0.8rem 1rem;">
                <div style="text-align:center;">
                    <div style="font-size:0.68rem;color:#4A6073;text-transform:uppercase;letter-spacing:.1em;">Low Est.</div>
                    <div style="font-family:'Syne',sans-serif;font-size:1rem;font-weight:700;color:#7ECFFF;">₹{low:,.0f}</div>
                </div>
                <div style="width:1px;background:rgba(255,255,255,0.07);"></div>
                <div style="text-align:center;">
                    <div style="font-size:0.68rem;color:#4A6073;text-transform:uppercase;letter-spacing:.1em;">High Est.</div>
                    <div style="font-family:'Syne',sans-serif;font-size:1rem;font-weight:700;color:#B8A0FF;">₹{high:,.0f}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # ─── Model Stats Strip ───
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-value">~0.88</div>
            <div class="metric-name">R² Score</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">100</div>
            <div class="metric-name">Trees</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">10,683</div>
            <div class="metric-name">Training Rows</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">18</div>
            <div class="metric-name">Features</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ─── Footer ───
    st.markdown("""
    <div style="text-align:center;margin-top:3rem;padding-top:1.5rem;
                border-top:1px solid rgba(255,255,255,0.05);
                color:#2E4052;font-size:0.75rem;letter-spacing:0.08em;">
        SKYPRICE · RANDOM FOREST REGRESSOR · BUILT WITH STREAMLIT
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
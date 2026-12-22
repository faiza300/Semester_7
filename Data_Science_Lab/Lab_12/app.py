import base64
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="RideCast", page_icon="🚲", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@600;800&family=Inter:wght@400;600&display=swap');
.stApp {background:#eef1f7; color:#101a33;}
.block-container {padding:3.5rem 2rem 2rem; max-width:1400px;}
.stApp p, .stApp label, .stApp input, .stApp li {font-family:'Inter',sans-serif; color:#101a33;}
.hero {position:relative; height:420px; overflow:hidden; border-radius:22px; background:#101a33; margin-bottom:8px;}
.hero img {width:100%; height:100%; object-fit:cover; animation:zoom 14s ease-in-out infinite alternate;}
.shade {position:absolute; inset:0; background:linear-gradient(90deg,rgba(16,26,51,.92),rgba(16,26,51,.15));}
.title {position:absolute; left:48px; top:130px; right:20px; animation:rise 1.2s ease;}
.title div {font-family:'Outfit',sans-serif; font-size:64px; font-weight:800; color:white;}
.title p {color:#ffb45c !important; font-size:20px; font-weight:600;}
.card {background:white; border-radius:18px; padding:22px; margin-bottom:18px; border-left:5px solid #ff7a1a;
       box-shadow:0 8px 24px rgba(16,26,51,.08); animation:rise 1s ease; transition:.3s;}
.card:hover {transform:translateY(-6px); box-shadow:0 16px 32px rgba(16,26,51,.15);}
.card h4 {font-family:'Outfit',sans-serif; color:#101a33; margin:0 0 8px;}
[data-testid="stForm"] {background:white; border:none; border-radius:18px; padding:28px; animation:rise .8s ease;}
[data-testid="stFormSubmitButton"] button {width:100%; background:#ff7a1a; border:none; border-radius:40px; padding:12px;}
[data-testid="stFormSubmitButton"] button p {color:white; font-weight:600;}
[data-testid="stMetric"], [data-testid="stAlert"] {animation:rise 1s ease;}
@keyframes rise {from {opacity:0; transform:translateY(30px);}}
@keyframes zoom {to {transform:scale(1.12);}}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    import subprocess, sys
    folder = Path(__file__).parent
    model_file = folder / "model" / "models.joblib"
    if not model_file.exists():   # online: train once
        subprocess.run([sys.executable, "train_model.py"], cwd=folder, check=True)
    return joblib.load(model_file)

def card(title, text):
    st.markdown(f'<div class="card"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)

m = load_models()
days = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

folder = Path(__file__).parent
photos = [*folder.glob("bike*.jp*g"), *folder.glob("pexels*.jp*g")]
image = ""
if photos:
    newest = max(photos, key=lambda f: f.stat().st_mtime)
    data = base64.b64encode(newest.read_bytes()).decode()
    image = f'<img src="data:image/jpeg;base64,{data}">'
st.markdown(f'<div class="hero">{image}<div class="shade"></div><div class="title">'
            '<div>RideCast</div><p>Plan your bikes before the rush</p></div></div>',
            unsafe_allow_html=True)


left_side, center, right_side = st.columns([1, 2, 1], gap="large")

with left_side:
    card("Who is it for?", "Bike rental operators planning how many bikes to keep ready.")
    card("Alert level", f"An alert means demand may reach {m['cutoff']} bikes per hour.")
    card("How to use", "Enter the details, press Predict demand, then read both results.")

with right_side:
    card("Models used", f"Estimate: Linear Regression<br>Alert: {m['clf_name']}")
    card("Try these", "Busy: hour 17, 25 °C, 50%<br>Quiet: hour 3, 10 °C, 80%")
    card("Limitation", "Trained on 2011-2012 data from Washington, D.C.")

def check(text, name, low, high):
    try:
        value = float(text)
    except ValueError:
        st.error(f"{name}: enter a number.")
        return None
    if not low <= value <= high:
        st.error(f"{name}: must be between {low} and {high}.")
        return None
    return value

with center:
    with st.form("inputs"):
        a, b = st.columns(2)
        hr = a.text_input("Hour of day (0-23)")
        day = b.selectbox("Weekday", days)
        temp = a.text_input("Temperature in °C (0-41)")
        hum = b.text_input("Humidity in % (0-100)")
        holiday = st.radio("Holiday", ["No", "Yes"], horizontal=True)
        submitted = st.form_submit_button("Predict demand")

    if submitted:
        h = check(hr, "Hour", 0, 23)
        t = check(temp, "Temperature", 0, 41)
        u = check(hum, "Humidity", 0, 100)
        if h is not None and not h.is_integer():
            st.error("Hour: enter a whole number.")
            h = None

        if None not in (h, t, u):
            row = pd.DataFrame([[int(h), days.index(day), int(holiday == "Yes"), t, u]],
                               columns=m["features"])
            estimate = m["reg"].predict(row)[0]
            alert = int(m["clf"].predict(row)[0])

            st.metric("Estimated rentals (bikes/hour)", round(max(estimate, 0)))
            if alert:
                st.warning(m["labels"][1] + ": consider arranging extra bikes.")
            else:
                st.success(m["labels"][0])
            st.caption(f"Raw estimate: {estimate:.2f}")

            if (estimate >= m["cutoff"]) != bool(alert):
                st.info("The two results disagree because the models learned different objectives. "
                        "Check current bookings and local events before acting.")

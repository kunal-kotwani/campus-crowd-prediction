"""
Best Time to Visit - a small web app for the Campus Crowd Prediction model.

Run it from the project root:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from crowd import DAY_NAMES, MODEL_PATH, add_features, load_data, make_day_schedule, predict_day  # noqa: E402

BLUE, AQUA, MUTED = "#257de0", "#00b894", "#b8c4d2"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

st.set_page_config(page_title="Best Time to Visit the Gym", page_icon="🏋️", layout="centered")


@st.cache_resource
def get_model():
    """Load the saved model, or train it once if the file is missing."""
    try:
        return joblib.load(MODEL_PATH)
    except Exception:  # file missing, or saved with a different scikit-learn version
        import train
        with st.spinner("Training the model (takes a few seconds)..."):
            train.main()
        return joblib.load(MODEL_PATH)


@st.cache_data
def monthly_temperature():
    """Typical temperature (°C) for each month, used as the default input."""
    df = add_features(load_data())
    return df.groupby("month")["temp_c"].mean().round().astype(int).to_dict()


bundle = get_model()
model = bundle["model"]
typical_temp = monthly_temperature()

# ------------------------------------------------------------------ header
st.title("🏋️ Best Time to Visit the Gym")
st.write("Pick a day and the hours you're free. The model predicts how crowded the campus gym "
         "will be every 30 minutes and tells you the quietest time to go.")

# ------------------------------------------------------------------ inputs
with st.sidebar:
    st.header("Your plan")
    day = st.selectbox("Day", DAY_NAMES, index=0)
    month = st.selectbox("Month", MONTHS, index=8)
    month_num = MONTHS.index(month) + 1
    temp_c = st.slider("Temperature outside (°C)", 0, 35, typical_temp.get(month_num, 18))
    period = st.radio("Part of the year", ["During semester", "Start of semester", "Semester break"])
    holiday = st.checkbox("Public holiday")

    day_num = DAY_NAMES.index(day)
    opens = 8 if day_num >= 5 else 6          # the gym opens later at weekends
    free_from, free_until = st.slider("I'm free between", opens, 24, (max(opens, 16), 22), format="%d:00")

# ------------------------------------------------------------------ predict
slots = make_day_schedule(
    day_of_week=day_num, month=month_num, temp_c=temp_c,
    days_since_start=bundle["latest_day"], is_holiday=holiday,
    is_start_of_semester=(period == "Start of semester"),
    is_during_semester=(period != "Semester break"), open_hour=opens)
slots = predict_day(model, slots, bundle["quiet_below"], bundle["busy_from"])

window = slots[(slots["time_of_day"] >= free_from) & (slots["time_of_day"] < free_until)]
if window.empty:
    st.warning("Choose a free time range of at least 30 minutes.")
    st.stop()

best = window.loc[window["predicted_people"].idxmin()]
worst = window.loc[window["predicted_people"].idxmax()]

# ------------------------------------------------------------------ results
c1, c2 = st.columns(2)
with c1:
    st.metric("✅ Best time to go", best["time_label"])
    st.caption(f"About {best['predicted_people']} people · {best['crowd_level']}")
with c2:
    st.metric("⛔ Busiest time to avoid", worst["time_label"])
    st.caption(f"About {worst['predicted_people']} people · {worst['crowd_level']}")

slots["Slot"] = "Outside your free time"
slots.loc[window.index, "Slot"] = "Your free time"
slots.loc[best.name, "Slot"] = "Best time"

chart = (
    alt.Chart(slots)
    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
    .encode(
        x=alt.X("time_label:N", title="Time", sort=None, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("predicted_people:Q", title="Predicted people"),
        color=alt.Color("Slot:N", title=None,
                        scale=alt.Scale(domain=["Best time", "Your free time", "Outside your free time"],
                                        range=[AQUA, BLUE, MUTED]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("time_label:N", title="Time"),
                 alt.Tooltip("predicted_people:Q", title="Predicted people"),
                 alt.Tooltip("crowd_level:N", title="Crowd")],
    )
    .properties(height=320)
)
st.altair_chart(chart, width="stretch")

with st.expander("See every time slot in your free window"):
    st.dataframe(
        window[["time_label", "predicted_people", "crowd_level"]]
        .rename(columns={"time_label": "Time", "predicted_people": "Predicted people", "crowd_level": "Crowd"}),
        hide_index=True, width="stretch")

st.caption(
    f"Model: Gradient Boosting trained on {bundle['trained_on']} of real gym counts. "
    f"On unseen future months it was off by ~{bundle['test_mae']:.0f} people on average. "
    f"Quiet = under {bundle['quiet_below']} people, Busy = {bundle['busy_from']}+ people.")

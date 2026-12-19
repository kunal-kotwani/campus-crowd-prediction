# Campus Crowd Prediction: *When is the gym least crowded?*

**Smart Campus Assistant · Tier 1: ML Fundamentals**

A machine learning project that predicts how crowded a campus gym will be at any date and time, and
recommends the **best time to go** inside the hours you are free. It is built on **62,184 real people
counts** recorded every ~10 minutes over 19 months.

![Best Time to Visit app](images/app_screenshot.png)

---

## Why this project?

Every student has walked into the gym, library or canteen at the wrong time and found it packed.
If we can predict crowd levels, students can plan their day better and the campus can spread out
demand. The gym data here stands in for any campus space. The same method works for a library or
canteen once people counts are available (for example from Wi-Fi connections or entry gates).

## Key results

Tested honestly on **4½ months the model never saw** (Nov 2016 – Mar 2017):

| Model | Avg. error (MAE) | R² | Within ±10 people |
|---|---|---|---|
| **Gradient Boosting (final model)** | **6.1 people** | **0.63** | **78%** |
| Linear Regression | 6.8 | 0.56 | 74% |
| Random Forest | 7.1 | 0.43 | 76% |
| Decision Tree | 7.7 | 0.27 | 74% |
| Baseline: last 4 weeks average | 8.3 | 0.26 | 71% |
| Baseline: weekday + hour average | 13.0 | −0.53 | 51% |

- The final model has **53% less error** than the simple "weekday + hour average" rule and **26% less**
  than the "last 4 weeks average" rule.
- Across **four different test periods** it had the lowest average error (8.7 people vs 10.3 for
  Random Forest and 17.3 for Linear Regression).

## What I found

**1. The gym's weekly rhythm.** It is busiest at **5–6 pm on weekdays**. Mornings before 9 am and
weekends are much calmer, and Friday evenings get quieter after 7 pm.

![Heatmap of average crowd by day and hour](images/heatmap_day_hour.png)

**2. Semesters matter a lot.** The start of a semester is the busiest time of year (56 people on
average from 8 am to 10 pm), compared with 43 during the semester, 26 in breaks and 11 on public holidays.

**3. The surprise: the gym got ~40% quieter in its second year.** September 2016 averaged 38 people
against 66 in September 2015. A model that ignores this keeps expecting the busy first year.

![Weekly average crowd over time](images/trend_over_time.png)

**4. A random train/test split would have fooled me.** Shuffling the rows lets the model "peek" at
readings 10 minutes before and after each test point. That gives **R² 0.93**, but on real future
months the same model scores **0.63**. Every result above uses a **time-based split**: train on the
past, test on the future.

**5. One trend feature fixes most of the drift.** Adding `days_since_start` cut the error from
**12.3 to 6.1 people** (R² from −0.39 to 0.63). This is a simple fix for **concept drift**.

![Model comparison](images/model_comparison.png)

**6. Time of day matters most, and temperature matters less than it looks.** Temperature correlates
with crowd at 0.37, but mostly because afternoons are both warmer and busier. Permutation importance
confirms it is only a minor factor.

![Feature importance](images/feature_importance.png)

## How it works

1. **Data checks:** no missing values or duplicates. Date columns verified against each other.
   Recording gaps found in early 2017. Most daytime zero counts traced to Christmas and Thanksgiving
   closures (kept as real values).
2. **Exploration:** hourly and weekly patterns, semester effects, the year-on-year drop, and the
   temperature confound.
3. **Feature engineering:** exact time of day, time on a circle (`sin`/`cos`, so 11 pm sits next to
   midnight), temperature in °C, and a `days_since_start` trend feature. All features are known in
   advance, so the model can plan ahead.
4. **Modelling:** two baselines and four models compared on a time-based split, plus a
   with/without test for the trend feature and a four-period robustness check.
5. **Recommender:** the final model (retrained on all data) predicts every 30-minute slot of a day
   and picks the quietest one in your free window. A Streamlit web app wraps this.

![Actual vs predicted for an unseen week](images/actual_vs_predicted_week.png)

## Project structure

```
campus-crowd-prediction/
├── notebooks/
│   └── Campus_Crowd_Prediction.ipynb   # full analysis, step by step (start here)
├── app/
│   └── streamlit_app.py                # "Best Time to Visit" web app
├── src/
│   ├── crowd.py                        # shared feature and prediction helpers
│   └── train.py                        # trains and saves the final model
├── data/
│   └── gym_crowdedness.csv             # dataset (62,184 rows)
├── models/
│   └── crowd_model.joblib              # trained model used by the app
├── images/                             # charts used in this README
├── .streamlit/config.toml              # app colours
└── requirements.txt
```

## How to run

```bash
git clone <this-repo-url>
cd campus-crowd-prediction
pip install -r requirements.txt

# 1. Read and run the analysis
jupyter notebook notebooks/Campus_Crowd_Prediction.ipynb

# 2. (Optional) retrain the model from the command line
python src/train.py

# 3. Launch the web app
streamlit run app/streamlit_app.py
```

## Dataset

[**Crowdedness at the Campus Gym**](https://www.openml.org/d/43752) (OpenML ID 43752, originally
shared on Kaggle). People counts from a US university gym, about every 10 minutes from
14 Aug 2015 to 18 Mar 2017, with weather and semester information. The data was collected with the
consent of the university and the gym. Licence: Open Database Licence (ODbL).

## Limitations

- One gym in the US, 2015–2017. January to March 2017 has recording gaps.
- The trend feature assumes crowd levels stay near their most recent value. If they change again,
  the model has to be retrained.
- Exam weeks, events and festivals are not in the data.

## Next steps

- **Bring it to our campus:** use Wi-Fi connection counts or entry-gate data for the library, gym or
  canteens, and add the academic calendar (exam weeks, fests, holidays like Diwali).
- Add live data (the last hour's count) for short-term forecasts.
- Use a weather forecast API for the temperature input.
- Tune hyperparameters with time-series cross-validation and retrain automatically every week.

---

*Built with Python, pandas, scikit-learn, matplotlib, seaborn and Streamlit.*

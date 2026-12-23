# Campus Crowd Prediction: *When is the gym least crowded?*

**Smart Campus Assistant · Tier 1: ML Fundamentals**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kunal-kotwani/campus-crowd-prediction/blob/main/notebooks/Campus_Crowd_Prediction.ipynb)

A machine learning project that predicts how crowded a campus gym will be at any date and time, and
recommends the **best time to go** inside the hours you are free. It is built on **62,184 real people
counts** recorded every ~10 minutes over 19 months.

![Best time to visit: predicted crowd for a Monday](images/best_time_example.png)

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
average from 8 am to 10 pm), compared with 43 during the semester and 26 in breaks.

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

**7. The holiday column is unreliable.** `is_holiday` marks only 2 days in the whole dataset
(2 and 16 Jan 2017). Thanksgiving, Christmas and 4 July are all marked 0, even though the gym was
almost empty on Christmas and Thanksgiving.

## How it works

1. **Data checks:** no missing values or duplicates, and the date columns are cross-checked against
   each other. Recording gaps found in early 2017. Most daytime zero counts trace back to Christmas
   and Thanksgiving closures, so they are kept as real values.
2. **Exploration:** hourly and weekly patterns, semester effects, the year-on-year drop, and the
   temperature confound.
3. **Feature engineering:** exact time of day, time on a circle (`sin`/`cos`, so 11 pm sits next to
   midnight), temperature in °C, and a `days_since_start` trend feature. All features are known in
   advance, so the model can plan ahead.
4. **Modelling:** two baselines and four models compared on a time-based split, plus a
   with/without test for the trend feature and a four-period robustness check (backtest).
5. **Best Time to Visit recommender:** the final model (retrained on all data) predicts every
   30-minute slot of a day and picks the quietest one in your free window. Example: a September
   Monday, free from 4 to 10 pm → go at **4 pm** (about 30 people) and avoid 5:30 pm (about 39).

![Actual vs predicted for an unseen week](images/actual_vs_predicted_week.png)

## Project structure

```
campus-crowd-prediction/
├── notebooks/
│   └── Campus_Crowd_Prediction.ipynb   # the full project: data, EDA, models, results, recommender
├── data/
│   └── gym_crowdedness.csv             # dataset (62,184 rows)
├── images/                             # charts used in this README
├── requirements.txt                    # Python libraries needed
└── README.md
```

## How to run

**Option 1: Google Colab (no install).** Click the **Open in Colab** button at the top, then
**Runtime → Run all**. The notebook downloads the data from this repo automatically.

**Option 2: On your computer.**

```bash
git clone https://github.com/kunal-kotwani/campus-crowd-prediction.git
cd campus-crowd-prediction
pip install -r requirements.txt
jupyter notebook notebooks/Campus_Crowd_Prediction.ipynb
```

Then choose **Run → Run All Cells**. Results can differ slightly with different library versions.

## Dataset

[**Crowdedness at the Campus Gym**](https://www.openml.org/d/43752) (OpenML ID 43752, originally
shared on Kaggle). People counts from a US university gym, about every 10 minutes from
14 Aug 2015 to 18 Mar 2017, with weather and semester information. The data was collected with the
consent of the university and the gym. Licence: Open Database Licence (ODbL).

## Limitations

- One gym in the US, 2015–2017. January to March 2017 has recording gaps.
- The trend feature assumes crowd levels stay near their most recent value. If they change again,
  the model has to be retrained.
- Exam weeks, events and festivals are not in the data, and the `is_holiday` flag marks only 2 days.

## Next steps

- **Bring it to our campus:** use Wi-Fi connection counts or entry-gate data for the library, gym or
  canteens, and add the academic calendar (exam weeks, fests, holidays like Diwali).
- Build a correct holiday column from a holiday calendar, plus known closures.
- Tune hyperparameters with time-series cross-validation, and try XGBoost or LightGBM.
- Add live data (the last hour's count) for short-term forecasts, and a weather forecast API.
- Turn the recommender into a simple web app.

---

*Built with Python, pandas, NumPy, scikit-learn, Matplotlib and Seaborn.*

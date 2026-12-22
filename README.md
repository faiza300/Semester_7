# RideCast: Bike Rental Demand Predictor (Lab 12)

## User and decision
A bicycle rental operator must decide when to arrange extra bicycles. The app gives an estimate of hourly rentals and a separate alert that demand may reach 100 bicycles.

**Cutoff: 100 rentals per hour.** This is the assumed available capacity from the lab scenario.

## Dataset
[UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), `hour.csv` (Fanaee-T and Gama, 2013). Capital Bikeshare, Washington, D.C., 2011-2012. Place `hour.csv` in the project root.

| Input | Unit / range |
|---|---|
| `hr` | hour, 0-23 |
| `weekday` | 0 (Sunday) to 6 (Saturday) |
| `holiday` | 0 or 1 |
| `temp_c` | °C, 0-41 (`temp` × 41) |
| `hum_pct` | %, 0-100 (`hum` × 100) |

Target: `cnt` (total rentals per hour). `casual` and `registered` are excluded because they add up to `cnt` (data leakage).

## Pandas investigation
- Rows before cleaning: 17,379. Rows after: 17,379.
- Missing values: 0. Duplicate rows: 0.
- Rentals range from 1 to 977, with a mean of 189.5 and a median of 142.
- 10,369 rows have 100 or more rentals.
- **Cleaning decision:** 22 rows have 0% humidity, which is doubtful for real weather. They were kept because the rental counts are still real records and they are a very small part of the data.
- The data has fewer rows than the 17,544 hours in 2011-2012, so some hours are absent. They were not filled in.

**Pattern (training rows only):** the share of hours with 100+ rentals is near 0% from 2 to 5 a.m. and 94% at 5 p.m. Hour is therefore a key input and is one-hot encoded.

## Split
Time order, so the models are tested on later data.

| Part | Rows | Below 100 | 100 or more | Dates |
|---|---|---|---|---|
| Train (60%) | 10,427 | 4,884 | 5,543 | 2011-01-01 to 2012-03-15 |
| Validation (20%) | 3,476 | 1,015 | 2,461 | 2012-03-15 to 2012-08-07 |
| Test (20%) | 3,476 | 1,111 | 2,365 | 2012-08-07 to 2012-12-31 |

## Regression (validation)
| Model | MAE (bikes/hour) |
|---|---|
| Baseline (training median, 110) | 199.60 |
| Linear Regression | 114.17 |

## Classifiers (validation)
Primary metric: **Recall**, because a missed shortage costs more than an unnecessary delivery.

| Classifier | Key settings | Recall | Precision | Trade-off |
|---|---|---|---|---|
| Logistic Regression | balanced, max_iter=1000 | 0.914 | 0.964 | Simple, but misses more alerts |
| Decision Tree | balanced, max_depth=8 | **0.974** | 0.922 | Misses fewest, more false alerts |
| Random Forest | balanced, 100 trees, max_depth=12 | 0.931 | 0.965 | Good balance, lower Recall |
| SVM | balanced, RBF | 0.917 | 0.980 | Fewest false alerts, slower |

**Selected: Decision Tree**, with the highest validation Recall.

## Test results
- Linear Regression MAE: **123.23** bikes/hour (median baseline: 188.70)
- Decision Tree Recall: **0.872**, Precision: 0.932

| | Predicted below 100 | Predicted 100+ |
|---|---|---|
| **Actual below 100** | 961 | 150 |
| **Actual 100+** | 302 | 2,063 |

## Run
```
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```
On Windows, use `py` if `python` is not found. Stop the server with Ctrl+C.

## Checks
| Test | Inputs (hour, day, holiday, °C, %) | Expected | Actual | Direct Python |
|---|---|---|---|---|
| Busy | 17, Wednesday, No, 25, 50 | High demand | 371.06, High demand | 371.06, alert 1 |
| Quiet | 3, Sunday, No, 10, 80 | Normal demand | 0 (raw -36.74), Normal demand | -36.74, alert 0 |
| Invalid | 30, Monday, No, 20, 50 | Error | Error, no prediction | Not run |

![Busy](busy.png)
![Quiet](quiet.png)
![Invalid](invalid.png)

## Limitations
- Linear Regression can give negative values (-36.74 for the quiet test). The app displays 0.
- The test MAE of about 123 is large compared with the cutoff of 100, so the estimate is only a rough guide.
- Recall fell from 0.974 on validation to 0.872 on test. The alert missed 302 busy hours.
- The data is from 2011-2012 in one city. The operator should also check weather, bookings and local events.

Background photo: Pexels.

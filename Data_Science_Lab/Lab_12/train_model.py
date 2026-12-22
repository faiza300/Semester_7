from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error, recall_score, precision_score, confusion_matrix

# Load and clean
df = pd.read_csv("hour.csv")
print("Rows before:", len(df))
df = df.drop_duplicates().sort_values(["dteday", "hr"])
print("Rows after:", len(df))
df["temp_c"] = df["temp"] * 41
df["hum_pct"] = df["hum"] * 100

features = ["hr", "weekday", "holiday", "temp_c", "hum_pct"]
CUTOFF = 100
X = df[features]
y = df["cnt"]
label = (y >= CUTOFF).astype(int)

# Time-order split: 60/20/20
a, b = int(len(df) * 0.6), int(len(df) * 0.8)
train, val, test = slice(0, a), slice(a, b), slice(b, None)
for name, part in [("Train", train), ("Validation", val), ("Test", test)]:
    print(name, label[part].value_counts().to_dict())
print("Share of 100+ rentals by hour:")
print(label[train].groupby(X["hr"][train]).mean().round(2))

def pipe(model):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["hr", "weekday"]),
        ("num", StandardScaler(), ["temp_c", "hum_pct"]),
    ], remainder="passthrough")
    return make_pipeline(prep, model)

# Regression and baseline
reg = pipe(LinearRegression()).fit(X[train], y[train])
median = y[train].median()
print("Baseline val MAE:", mean_absolute_error(y[val], [median] * len(y[val])))
print("Linear val MAE:", mean_absolute_error(y[val], reg.predict(X[val])))

# Classifiers
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=42),
    "SVM": SVC(class_weight="balanced"),
}
fitted, scores = {}, {}
for name, model in models.items():
    fitted[name] = pipe(model).fit(X[train], label[train])
    pred = fitted[name].predict(X[val])
    scores[name] = recall_score(label[val], pred)
    print(name, "Recall:", round(scores[name], 3),
          "Precision:", round(precision_score(label[val], pred), 3))

best = max(scores, key=scores.get)
clf = fitted[best]
print("Selected:", best)

# Final test
pred = clf.predict(X[test])
print("Test MAE:", mean_absolute_error(y[test], reg.predict(X[test])))
print("Test Recall:", recall_score(label[test], pred))
print("Confusion matrix:\n", confusion_matrix(label[test], pred))

# Save
Path("model").mkdir(exist_ok=True)
joblib.dump({"reg": reg, "clf": clf, "clf_name": best, "features": features,
             "units": {"temp_c": "°C", "hum_pct": "%", "estimate": "bikes/hour"},
             "cutoff": CUTOFF, "labels": {0: "Normal demand", 1: "High demand"}},
            "model/models.joblib")
print("Saved!")
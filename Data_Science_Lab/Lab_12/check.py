import joblib
import pandas as pd

m = joblib.load("model/models.joblib")
rows = pd.DataFrame([[17, 2, 0, 25, 50], [3, 0, 0, 10, 80]], columns=m["features"])
print("Estimates:", m["reg"].predict(rows).round(2))
print("Alerts:", m["clf"].predict(rows))
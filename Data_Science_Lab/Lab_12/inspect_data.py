import pandas as pd

df = pd.read_csv("hour.csv")
df.info()
print(df.isna().sum())
print("Duplicates:", df.duplicated().sum())
print(df[["hr", "temp", "hum", "cnt"]].describe())
print("100+ rows:", (df["cnt"] >= 100).sum())
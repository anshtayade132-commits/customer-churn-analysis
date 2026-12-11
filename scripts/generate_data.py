"""Generate a synthetic telecom churn dataset with the same columns as the public IBM / Kaggle
'Telco Customer Churn' dataset (gender is omitted on purpose, see README). Fixed seed => reproducible.

Run from the repo root:  python scripts/generate_data.py   -> data/telco_churn_synthetic.csv
To use the real Kaggle file instead, drop it in data/ and change DATA_FILE in the notebook.
"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 7043
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

senior = rng.random(N) < 0.16
partner = rng.random(N) < 0.48
dependents = np.where(partner, rng.random(N) < 0.40, rng.random(N) < 0.20)

# tenure in months: many new customers, many long-standing, rest spread out
u = rng.random(N)
tenure = np.where(u < 0.22, rng.exponential(5, N) + 1,
                  np.where(u < 0.52, rng.uniform(58, 72, N), rng.uniform(6, 60, N)))
tenure = np.clip(tenure.astype(int), 0, 72)
tenure[rng.choice(N, 11, replace=False)] = 0   # brand-new accounts, like the real dataset

phone = rng.random(N) < 0.90
multi = np.where(~phone, "No phone service", np.where(rng.random(N) < 0.42, "Yes", "No"))
inet = rng.choice(["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22])
has_i = inet != "No"


def addon(p_dsl, p_fiber):
    p = np.where(inet == "DSL", p_dsl, p_fiber)
    v = np.where(rng.random(N) < p, "Yes", "No")
    return np.where(has_i, v, "No internet service")


security = addon(0.37, 0.22)
backup = addon(0.38, 0.40)
device = addon(0.37, 0.42)
tech = addon(0.37, 0.22)
tv = addon(0.30, 0.57)
movies = addon(0.30, 0.58)

pm2m = np.select([tenure < 12, tenure < 36], [0.85, 0.50], 0.25)
p1 = np.select([tenure < 12, tenure < 36], [0.10, 0.30], 0.30)
r = rng.random(N)
contract = np.where(r < pm2m, "Month-to-month", np.where(r < pm2m + p1, "One year", "Two year"))
paperless = rng.random(N) < np.where(contract == "Month-to-month", 0.67, 0.45)
pe = np.where(contract == "Month-to-month", 0.42, 0.18)
r = rng.random(N)
pay = np.where(r < pe, "Electronic check",
      np.where(r < pe + (1 - pe) * 0.30, "Mailed check",
      np.where(r < pe + (1 - pe) * 0.65, "Bank transfer (automatic)", "Credit card (automatic)")))

monthly = (np.where(phone, 20, 0) + np.where(multi == "Yes", 10, 0)
           + np.select([inet == "DSL", inet == "Fiber optic"], [25, 55], 0)
           + 5 * (security == "Yes") + 5 * (backup == "Yes") + 5 * (device == "Yes") + 5 * (tech == "Yes")
           + 10 * (tv == "Yes") + 10 * (movies == "Yes") + rng.normal(0, 3, N))
monthly = np.round(np.clip(monthly, 18.25, 118.75), 2)
total = np.round(tenure * monthly * rng.uniform(0.95, 1.05, N), 2)

z = (1.45 * (contract == "Month-to-month") - 0.95 * (contract == "Two year") - 0.035 * tenure
     + 0.75 * (inet == "Fiber optic") + 0.5 * ((security == "No")) + 0.5 * (tech == "No")
     + 0.65 * (pay == "Electronic check") + 0.25 * paperless + 0.35 * senior
     - 0.2 * partner - 0.35 * dependents + 0.008 * (monthly - 65) + 0.15 * (tv == "Yes"))
lo, hi = -6.0, 2.0
for _ in range(60):                      # calibrate intercept so the churn rate is about 26.5%
    mid = (lo + hi) / 2
    rate = (1 / (1 + np.exp(-(z + mid)))).mean()
    lo, hi = (mid, hi) if rate < 0.265 else (lo, mid)
churn = rng.random(N) < 1 / (1 + np.exp(-(z + mid)))

yn = lambda a: np.where(a, "Yes", "No")
df = pd.DataFrame({
    "customerID": [f"C{str(i).zfill(5)}" for i in range(1, N + 1)],
    "SeniorCitizen": senior.astype(int), "Partner": yn(partner), "Dependents": yn(dependents),
    "tenure": tenure, "PhoneService": yn(phone), "MultipleLines": multi, "InternetService": inet,
    "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": device,
    "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
    "PaperlessBilling": yn(paperless), "PaymentMethod": pay, "MonthlyCharges": monthly,
    "TotalCharges": total.astype(str), "Churn": yn(churn)})
df.loc[df.tenure == 0, "TotalCharges"] = " "          # blank strings, a classic cleaning trap
df.to_csv(os.path.join(ROOT, "data", "telco_churn_synthetic.csv"), index=False)
print(df.shape, "churn rate:", round(churn.mean() * 100, 1), "%")
print(df.groupby("Contract").Churn.apply(lambda s: round((s == "Yes").mean() * 100, 1)))

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# ========================================
# LOAD DATASET REGRESI
# ========================================
df = pd.read_csv("covid_19_indonesia_time_series_all.csv")

print("\nKolom yang tersedia:")
print(df.columns)

# ========================================
# PILIH FITUR & TARGET
# ========================================
features = ["New Deaths", "New Recovered"]
target = "New Cases"

df = df[features + [target]].dropna()

X = df[features]
y = df[target]

# ========================================
# VISUALISASI DATA
# ========================================
plt.figure(figsize=(8, 5))
plt.scatter(df["New Recovered"], df["New Cases"])
plt.xlabel("New Recovered")
plt.ylabel("New Cases")
plt.title("Hubungan New Recovered vs New Cases")
plt.grid(True)
plt.show()

# ========================================
# SPLIT DATA
# ========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ========================================
# MODEL REGRESI LINIER
# ========================================
model = LinearRegression()
model.fit(X_train, y_train)

# ========================================
# PREDIKSI
# ========================================
y_pred = model.predict(X_test)

# ========================================
# EVALUASI MODEL
# ========================================
print("\nEvaluasi Model Regresi:")
print("R-squared:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

# ========================================
# VISUALISASI HASIL PREDIKSI
# ========================================
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred)
plt.xlabel("Data Aktual New Cases")
plt.ylabel("Prediksi New Cases")
plt.title("Aktual vs Prediksi Kasus Baru COVID-19")
plt.grid(True)
plt.show()

# ========================================
# INPUT DATA BARU
# ========================================
print("\nINPUT DATA BARU")
new_deaths = float(input("New Deaths: "))
new_recovered = float(input("New Recovered: "))

new_data = [[new_deaths, new_recovered]]
prediksi = model.predict(new_data)

print("\nPrediksi Jumlah Kasus Baru COVID-19:", int(prediksi[0]))

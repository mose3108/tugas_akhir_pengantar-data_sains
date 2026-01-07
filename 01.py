import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("Covid Dataset.csv")

print("\nKolom Dataset:")
print(df.columns)

df.columns = df.columns.str.strip()

df = df.replace({"Yes": 1, "No": 0})

X = df.drop("COVID-19", axis=1)
y = df["COVID-19"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nAkurasi:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nINPUT DATA PASIEN BARU (0=No, 1=Yes)")
data_baru = []

for col in X.columns:
    nilai = int(input(f"{col}: "))
    data_baru.append(nilai)

data_baru = scaler.transform([data_baru])
hasil = model.predict(data_baru)

print("\nHASIL PREDIKSI:")
print("POSITIF COVID-19" if hasil[0] == 1 else "NEGATIF COVID-19")

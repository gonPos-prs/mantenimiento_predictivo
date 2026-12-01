# Entrenamiento del modelo de mantenimiento predictivo (3 clases)
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

FEATURES = ['temperatura_c', 'vibracion_mms', 'horas_operacion', 'presion_psi']

print("📂 1. Cargando 'sensores_planta.csv'...")
try:
    df = pd.read_csv('sensores_planta.csv', sep=',')
except FileNotFoundError:
    print("❌ No se encontró 'sensores_planta.csv'.")
    raise SystemExit(1)

df.columns = df.columns.str.strip().str.lower()
df = df.dropna()
print(f"✅ Registros tras dropna(): {len(df)}")

faltantes = [c for c in FEATURES + ['estado'] if c not in df.columns]
if faltantes:
    print(f"❌ Faltan columnas: {faltantes}")
    raise SystemExit(1)

X = df[FEATURES]
y = df['estado'].astype(int)

# stratify mantiene las 3 clases en train y test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("🧠 2. Entrenando RandomForestClassifier...")
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")
if precision < 0.80:
    print("⚠️ La precisión es menor a 80%: revisa el dataset.")

joblib.dump(modelo, 'modelo_mantenimiento.pkl')
print("✅ 3. Modelo exportado como 'modelo_mantenimiento.pkl'.")

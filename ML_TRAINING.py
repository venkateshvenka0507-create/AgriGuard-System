import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import joblib
import os

# ════════════════════════════════════════════════
#  AgriGuard Pro — ML Training (Multi-Animal)
#  Trains separate XGBoost model per animal: Cow 🐄 | Pig 🐖 | Goat 🐐
# ════════════════════════════════════════════════

ANIMAL_CONFIG = {
    'cow': {
        'processed': 'cow_processed.csv',
        'model':     'cow_model.pkl',
        'features':  ['Body_Temp_C', 'Heart_Rate_BPM', 'Step_Count', 'Rumination_Hours'],
    },
    'pig': {
        'processed': 'pig_processed.csv',
        'model':     'pig_model.pkl',
        'features':  ['Body_Temp_C', 'Heart_Rate_BPM', 'Respiration_Rate', 'Feed_Intake_kg'],
    },
    'goat': {
        'processed': 'goat_processed.csv',
        'model':     'goat_model.pkl',
        'features':  ['Body_Temp_C', 'Heart_Rate_BPM', 'Respiration_Rate', 'Milk_Yield_L'],
    },
}

XGB_PARAMS = dict(
    n_estimators=120,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss',
    random_state=42,
)


def train_animal(animal: str):
    cfg = ANIMAL_CONFIG[animal]

    if not os.path.exists(cfg['processed']):
        print(f"  ❌  {cfg['processed']} not found! Run DATA_PRE_PROCESSING.py first.")
        return

    df = pd.read_csv(cfg['processed'])
    df.ffill(inplace=True)
    df.bfill(inplace=True)

    X = df[cfg['features']]

    if 'Health_Status' in df.columns:
        y = df['Health_Status']
    else:
        print(f"  ⚠️  Health_Status column missing in {cfg['processed']} — using fallback rule.")
        y = np.zeros(len(df), dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(**XGB_PARAMS)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100

    joblib.dump(model, cfg['model'])

    print(f"\n  {'─'*45}")
    print(f"  🐾  {animal.upper()} Model")
    print(f"  {'─'*45}")
    print(f"  Accuracy : {acc:.2f}%")
    print(f"  Saved    : {cfg['model']}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Healthy/Normal', 'Sick/Fault'], zero_division=0)}")


def train_all():
    print("═" * 55)
    print("  AgriGuard Pro — XGBoost Training (Multi-Animal)")
    print("═" * 55)
    for animal in ANIMAL_CONFIG:
        train_animal(animal)
    print("═" * 55)
    print("🎉 All 3 models trained! Run: streamlit run main.py")
    print("═" * 55)


if __name__ == "__main__":
    train_all()
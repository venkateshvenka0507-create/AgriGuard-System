import pandas as pd
import numpy as np

# ════════════════════════════════════════════════
#  AgriGuard Pro — Data Pre-Processing
#  Handles: Cow 🐄 | Pig 🐖 | Goat 🐐
# ════════════════════════════════════════════════

ANIMAL_CONFIG = {
    'cow': {
        'raw':       'cow_data.csv',
        'processed': 'cow_processed.csv',
        'features':  ['Body_Temp_C', 'Heart_Rate_BPM', 'Step_Count', 'Rumination_Hours'],
        'roll_col':  'Body_Temp_C',
    },
    'pig': {
        'raw':       'pig_data.csv',
        'processed': 'pig_processed.csv',
        'features':  ['Body_Temp_C', 'Heart_Rate_BPM', 'Respiration_Rate', 'Feed_Intake_kg'],
        'roll_col':  'Body_Temp_C',
    },
    'goat': {
        'raw':       'goat_data.csv',
        'processed': 'goat_processed.csv',
        'features':  ['Body_Temp_C', 'Heart_Rate_BPM', 'Respiration_Rate', 'Milk_Yield_L'],
        'roll_col':  'Body_Temp_C',
    },
}


def preprocess_animal(animal: str):
    cfg = ANIMAL_CONFIG[animal]
    try:
        df = pd.read_csv(cfg['raw'])
    except FileNotFoundError:
        print(f"❌  {cfg['raw']} not found! Run DATASET_CREATION.py first.")
        return

    print(f"\n  Processing {animal.upper()} — {len(df)} records")

    # 1. Missing value interpolation
    for col in cfg['features']:
        if col in df.columns:
            df[col] = df[col].interpolate(method='linear')

    df.ffill(inplace=True)
    df.bfill(inplace=True)

    # 2. Rolling average feature (for analytics tab)
    roll_col = cfg['roll_col']
    if roll_col in df.columns:
        df[f'{roll_col}_RollingAvg'] = (
            df[roll_col].rolling(window=3, min_periods=1).mean().round(3)
        )

    # 3. Z-score flag (optional: marks extreme outliers)
    for col in cfg['features']:
        if col in df.columns:
            mean, std = df[col].mean(), df[col].std()
            if std > 0:
                df[f'{col}_zscore'] = ((df[col] - mean) / std).round(3)

    # 4. Save — keep raw sensor values (no scaling) so dashboard sliders work correctly
    df.to_csv(cfg['processed'], index=False)
    print(f"  ✅  Saved → {cfg['processed']}")


def preprocess_all():
    print("═" * 55)
    print("  AgriGuard Pro — Data Pre-Processing")
    print("═" * 55)
    for animal in ANIMAL_CONFIG:
        preprocess_animal(animal)
    print("\n─" * 28)
    print("🎉 All 3 datasets preprocessed! Run ML_TRAINING.py next.")


if __name__ == "__main__":
    preprocess_all()
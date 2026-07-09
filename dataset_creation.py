import pandas as pd
import numpy as np

# ════════════════════════════════════════════════
#  AgriGuard Pro — Multi-Animal Dataset Creation
#  Animals: Cow 🐄 | Pig 🐖 | Goat 🐐
# ════════════════════════════════════════════════

def generate_cow_data(filename='cow_data.csv', num_samples=60):
    """
    Cow vitals:
      Body_Temp_C      → Normal: 38.2–39.3 | Sick: 39.9–41.8
      Heart_Rate_BPM   → Normal: 60–80     | Sick: 85–115
      Step_Count       → Normal: 120–250   | Sick: 10–55
      Rumination_Hours → Normal: 7.5–11.0  | Sick: 1.5–4.5
    """
    data = []
    for i in range(num_samples):
        cow_id = f"COW_{100 + i}"
        is_sick = np.random.choice([0, 1], p=[0.8, 0.2])
        if is_sick == 0:
            temp  = np.random.uniform(38.2, 39.3)
            hr    = np.random.uniform(60, 80)
            steps = np.random.uniform(120, 250)
            rum   = np.random.uniform(7.5, 11.0)
        else:
            temp  = np.random.uniform(39.9, 41.8)
            hr    = np.random.uniform(85, 115)
            steps = np.random.uniform(10, 55)
            rum   = np.random.uniform(1.5, 4.5)
        data.append([cow_id, temp, hr, steps, rum, is_sick])

    df = pd.DataFrame(data, columns=[
        'Animal_ID', 'Body_Temp_C', 'Heart_Rate_BPM',
        'Step_Count', 'Rumination_Hours', 'Health_Status'
    ])
    df.to_csv(filename, index=False)
    print(f"✅ Cow Dataset → {filename}  ({num_samples} records | 80% Healthy / 20% Sick)")
    return df


def generate_pig_data(filename='pig_data.csv', num_samples=60):
    """
    Pig vitals:
      Body_Temp_C    → Normal: 38.5–39.5 | Sick: 40.0–42.0
      Heart_Rate_BPM → Normal: 70–90     | Sick: 100–140
      Respiration    → Normal: 15–25/min | Sick: 30–60/min
      Feed_Intake_kg → Normal: 2.0–3.5   | Sick: 0.2–0.8
    """
    data = []
    for i in range(num_samples):
        pig_id = f"PIG_{200 + i}"
        is_sick = np.random.choice([0, 1], p=[0.8, 0.2])
        if is_sick == 0:
            temp   = np.random.uniform(38.5, 39.5)
            hr     = np.random.uniform(70, 90)
            resp   = np.random.uniform(15, 25)
            feed   = np.random.uniform(2.0, 3.5)
        else:
            temp   = np.random.uniform(40.0, 42.0)
            hr     = np.random.uniform(100, 140)
            resp   = np.random.uniform(30, 60)
            feed   = np.random.uniform(0.2, 0.8)
        data.append([pig_id, temp, hr, resp, feed, is_sick])

    df = pd.DataFrame(data, columns=[
        'Animal_ID', 'Body_Temp_C', 'Heart_Rate_BPM',
        'Respiration_Rate', 'Feed_Intake_kg', 'Health_Status'
    ])
    df.to_csv(filename, index=False)
    print(f"✅ Pig Dataset  → {filename}  ({num_samples} records | 80% Healthy / 20% Sick)")
    return df


def generate_goat_data(filename='goat_data.csv', num_samples=60):
    """
    Goat vitals:
      Body_Temp_C      → Normal: 38.5–39.7 | Abnormal: 40.2–42.0
      Heart_Rate_BPM   → Normal: 70–90     | Abnormal: 95–140
      Respiration_Rate → Normal: 15–30/min | Abnormal: 38–70/min
      Milk_Yield_L     → Normal: 1.0–3.5   | Abnormal: 0.1–0.7
    """
    data = []
    for i in range(num_samples):
        goat_id = f"GOAT_{300 + i}"
        is_abnormal = np.random.choice([0, 1], p=[0.8, 0.2])
        if is_abnormal == 0:
            temp   = np.random.uniform(38.5, 39.7)
            hr     = np.random.uniform(70, 90)
            resp   = np.random.uniform(15, 30)
            milk   = np.random.uniform(1.0, 3.5)
        else:
            temp   = np.random.uniform(40.2, 42.0)
            hr     = np.random.uniform(95, 140)
            resp   = np.random.uniform(38, 70)
            milk   = np.random.uniform(0.1, 0.7)
        data.append([goat_id, temp, hr, resp, milk, is_abnormal])

    df = pd.DataFrame(data, columns=[
        'Animal_ID', 'Body_Temp_C', 'Heart_Rate_BPM',
        'Respiration_Rate', 'Milk_Yield_L', 'Health_Status'
    ])
    df.to_csv(filename, index=False)
    print(f"✅ Goat Dataset → {filename}  ({num_samples} records | 80% Normal / 20% Abnormal)")
    return df


if __name__ == "__main__":
    print("═" * 55)
    print("  AgriGuard Pro — Dataset Creation (Multi-Animal)")
    print("═" * 55)
    generate_cow_data()
    generate_pig_data()
    generate_goat_data()
    print("─" * 55)
    print("🎉 All 3 datasets created! Run DATA_PRE_PROCESSING.py next.")
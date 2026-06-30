"""
Smart Emergency Response System
Phase 1 - Data Preprocessor
Loads, cleans, and prepares the symptom/disease dataset

Step 1:
- X, y, and severity labels are split together.

Step 2:
- Added duplicate dataset analysis.
- Helps explain why 100% accuracy may be misleading.
"""

import csv
import random
import os
from collections import Counter


def clean_symptom(symptom):
    """
    Standardizes symptom names.
    Example: 'High Fever' -> 'high_fever'
    """
    return symptom.strip().lower().replace(" ", "_")


def load_dataset(filepath):
    """
    Loads the disease-symptom CSV file.
    Returns: list of dicts, each row = one patient record.
    """
    data = []

    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)

    print(f"[INFO] Loaded {len(data)} records from '{filepath}'")
    return data


def load_severity_weights(filepath):
    """
    Loads symptom severity weights from symptom_severity.csv.
    Returns: dict {symptom_name: severity_weight}.
    """
    weights = {}

    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            symptom = clean_symptom(row["Symptom"])
            weight = int(row["weight"])
            weights[symptom] = weight

    print(f"[INFO] Loaded {len(weights)} symptom severity weights")
    return weights


def get_all_symptoms(data):
    """
    Scans all rows and collects every unique symptom name.
    Returns: sorted list of symptom strings.
    """
    symptom_set = set()

    for row in data:
        for key, val in row.items():
            if key.startswith("Symptom") and val.strip():
                symptom_set.add(clean_symptom(val))

    symptoms = sorted(list(symptom_set))
    print(f"[INFO] Found {len(symptoms)} unique symptoms")
    return symptoms


def get_row_signature(row):
    """
    Creates a unique signature for one disease-symptom record.

    This is used to detect duplicate records.
    Disease + sorted symptoms are used so repeated rows can be counted.
    """
    disease = row["Disease"].strip()

    symptoms = []

    for key, val in row.items():
        if key.startswith("Symptom") and val.strip():
            symptoms.append(clean_symptom(val))

    symptoms = tuple(sorted(symptoms))

    return disease, symptoms


def analyze_duplicates(data):
    """
    Analyzes duplicate disease-symptom patterns.

    Returns a dictionary containing:
        total_records
        unique_records
        duplicate_records
        duplicate_percentage
        most_common_patterns
    """
    signatures = [get_row_signature(row) for row in data]
    counter = Counter(signatures)

    total_records = len(signatures)
    unique_records = len(counter)
    duplicate_records = total_records - unique_records

    duplicate_percentage = round(
        (duplicate_records / total_records) * 100,
        2
    ) if total_records > 0 else 0.0

    most_common = counter.most_common(5)

    most_common_patterns = []

    for (disease, symptoms), count in most_common:
        most_common_patterns.append({
            "disease": disease,
            "symptoms": symptoms,
            "count": count
        })

    duplicate_report = {
        "total_records": total_records,
        "unique_records": unique_records,
        "duplicate_records": duplicate_records,
        "duplicate_percentage": duplicate_percentage,
        "most_common_patterns": most_common_patterns
    }

    print("\n[DATA QUALITY] Duplicate Record Analysis")
    print(f"  Total records      : {total_records}")
    print(f"  Unique records     : {unique_records}")
    print(f"  Duplicate records  : {duplicate_records}")
    print(f"  Duplicate percent  : {duplicate_percentage}%")

    if duplicate_records > 0:
        print("  ⚠️ Warning: Dataset contains repeated records.")
        print("  ⚠️ 100% accuracy may be inflated due to duplicate patterns.")

    return duplicate_report

def remove_duplicate_records(data):
    """
    Removes repeated disease-symptom patterns.

    Purpose:
    Prevents the same symptom-disease pattern from appearing
    in both training and testing data.

    Returns:
        unique_data: list of unique records
    """
    seen = set()
    unique_data = []

    for row in data:
        signature = get_row_signature(row)

        if signature not in seen:
            seen.add(signature)
            unique_data.append(row)

    print("\n[DATA CLEANING] Duplicate Removal")
    print(f"  Original records : {len(data)}")
    print(f"  Unique records   : {len(unique_data)}")
    print(f"  Removed records  : {len(data) - len(unique_data)}")

    return unique_data 

def encode_features(data, all_symptoms):
    """
    Converts each patient record into a binary feature vector.
    Each position = 1 if that symptom is present, 0 otherwise.

    Returns:
        X: list of feature vectors
        y: list of disease labels
    """
    X = []
    y = []

    for row in data:
        present = set()

        for key, val in row.items():
            if key.startswith("Symptom") and val.strip():
                present.add(clean_symptom(val))

        vector = [1 if symptom in present else 0 for symptom in all_symptoms]

        X.append(vector)
        y.append(row["Disease"].strip())

    print(f"[INFO] Encoded {len(X)} samples with {len(all_symptoms)} features")
    return X, y


def assign_severity(data, severity_weights):
    """
    For each patient record, computes a total severity score
    by summing the weights of all present symptoms.

    Thresholds:
        score >= 20  -> CRITICAL
        score >= 10  -> MODERATE
        else         -> MILD

    Returns: list of severity strings per record.
    """
    severities = []

    for row in data:
        score = 0

        for key, val in row.items():
            if key.startswith("Symptom") and val.strip():
                sym = clean_symptom(val)
                score += severity_weights.get(sym, 1)

        if score >= 20:
            severities.append("CRITICAL")
        elif score >= 10:
            severities.append("MODERATE")
        else:
            severities.append("MILD")

    counts = {s: severities.count(s) for s in ["CRITICAL", "MODERATE", "MILD"]}
    print(f"[INFO] Severity distribution: {counts}")
    return severities


def train_test_split(X, y, severities, test_ratio=0.2, seed=42):
    """
    Manually splits data into training and test sets.

    IMPORTANT:
    X, disease labels, and severity labels are shuffled together.
    This prevents severity mismatch after shuffling.

    Returns:
        X_train, X_test, y_train, y_test, sev_train, sev_test
    """
    random.seed(seed)

    combined = list(zip(X, y, severities))
    random.shuffle(combined)

    split_idx = int(len(combined) * (1 - test_ratio))

    train = combined[:split_idx]
    test = combined[split_idx:]

    X_train, y_train, sev_train = zip(*train)
    X_test, y_test, sev_test = zip(*test)

    print(f"[INFO] Train size: {len(X_train)} | Test size: {len(X_test)}")

    return (
        list(X_train),
        list(X_test),
        list(y_train),
        list(y_test),
        list(sev_train),
        list(sev_test),
    )


def normalize(X):
    """
    Min-Max normalization for each feature column.
    Since features are binary (0/1), this mostly keeps the same values.
    Kept for compatibility with KNN.
    """
    num_features = len(X[0])

    col_min = [min(row[i] for row in X) for i in range(num_features)]
    col_max = [max(row[i] for row in X) for i in range(num_features)]

    normalized = []

    for row in X:
        norm_row = []

        for i in range(num_features):
            denom = col_max[i] - col_min[i]

            if denom == 0:
                norm_row.append(0.0)
            else:
                norm_row.append((row[i] - col_min[i]) / denom)

        normalized.append(norm_row)

    print("[INFO] Features normalized (Min-Max)")
    return normalized


def load_and_prepare(dataset_path, severity_path, remove_duplicates=False):
    """
    Master function: loads data, encodes features,
    assigns severity labels, and splits into train/test.

    Modes:
        remove_duplicates=False → original evaluation
        remove_duplicates=True  → duplicate-cleaned evaluation

    Returns:
        X_train
        X_test
        y_train
        y_test
        sev_train
        sev_test
        all_symptoms
        severity_weights
        duplicate_report
    """
    data = load_dataset(dataset_path)

    duplicate_report = analyze_duplicates(data)
    if remove_duplicates:
       data = remove_duplicate_records(data)
       duplicate_report = analyze_duplicates(data)
    
    severity_weights = load_severity_weights(severity_path)
    all_symptoms = get_all_symptoms(data)

    X, y = encode_features(data, all_symptoms)
    severities = assign_severity(data, severity_weights)

    X_train, X_test, y_train, y_test, sev_train, sev_test = train_test_split(
        X,
        y,
        severities,
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        sev_train,
        sev_test,
        all_symptoms,
        severity_weights,
        duplicate_report,
    )


if __name__ == "__main__":
    BASE = os.path.dirname(__file__)
    ds_path = os.path.join(BASE, "dataset.csv")
    sev_path = os.path.join(BASE, "symptom_severity.csv")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        sev_train,
        sev_test,
        symptoms,
        weights,
        duplicate_report,
    ) = load_and_prepare(ds_path, sev_path)

    print("\n✅ Phase 1 + Step 2 Preprocessor OK")
    print(f"   Feature vector length : {len(symptoms)}")
    print(f"   Train sample label    : {y_train[0]}")
    print(f"   Train sample severity : {sev_train[0]}")
    print(f"   Test sample label     : {y_test[0]}")
    print(f"   Test sample severity  : {sev_test[0]}")
    print(f"   Sample features       : {X_train[0][:10]}")

    print("\n📌 Duplicate Summary")
    print(f"   Total records      : {duplicate_report['total_records']}")
    print(f"   Unique records     : {duplicate_report['unique_records']}")
    print(f"   Duplicate records  : {duplicate_report['duplicate_records']}")
    print(f"   Duplicate percent  : {duplicate_report['duplicate_percentage']}%")
    print("\n" + "=" * 60)
    print("Testing duplicate-cleaned mode")
    print("=" * 60)

    (
        X_train_clean,
        X_test_clean,
        y_train_clean,
        y_test_clean,
        sev_train_clean,
        sev_test_clean,
        symptoms_clean,
        weights_clean,
        duplicate_report_clean,
    ) = load_and_prepare(ds_path, sev_path, remove_duplicates=True)

    print("\n✅ Duplicate-cleaned Preprocessor OK")
    print(f"   Clean total records      : {duplicate_report_clean['total_records']}")
    print(f"   Clean unique records     : {duplicate_report_clean['unique_records']}")
    print(f"   Clean duplicate records  : {duplicate_report_clean['duplicate_records']}")
    print(f"   Clean duplicate percent  : {duplicate_report_clean['duplicate_percentage']}%")
    print(f"   Clean train size         : {len(X_train_clean)}")
    print(f"   Clean test size          : {len(X_test_clean)}")
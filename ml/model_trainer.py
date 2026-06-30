"""
Smart Emergency Response System
Phase 2 - Model Trainer & Comparator

Trains both Naive Bayes and KNN on the same dataset,
evaluates both, and produces a side-by-side comparison.
Results are saved for use in the Streamlit dashboard.

Step 1 Fix:
- Uses sev_train and sev_test directly.
- Removed wrong severities[:len(X_train)] slicing.

Step 2 Fix:
- Uses duplicate_report from preprocessor.
- Prints dataset quality warning.
- Saves duplicate statistics in model_results.json.
"""

import os
import sys
import time
import json

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data.preprocessor import load_and_prepare, normalize
from ml.naive_bayes import NaiveBayesClassifier
from ml.knn import KNNClassifier
from ml.evaluate import full_report, compare_models, cross_validate_model


BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
DATA_DIR = os.path.join(BASE_DIR, 'data')
DS_PATH = os.path.join(DATA_DIR, 'dataset.csv')
SEV_PATH = os.path.join(DATA_DIR, 'symptom_severity.csv')
SAVE_PATH = os.path.join(BASE_DIR, 'data', 'model_results.json')


def print_dataset_quality_report(duplicate_report):
    print("\n" + "=" * 60)
    print("  DATA QUALITY REPORT")
    print("=" * 60)

    print(f"  Total Records     : {duplicate_report['total_records']}")
    print(f"  Unique Records    : {duplicate_report['unique_records']}")
    print(f"  Duplicate Records : {duplicate_report['duplicate_records']}")
    print(f"  Duplicate %       : {duplicate_report['duplicate_percentage']}%")

    if duplicate_report['duplicate_percentage'] > 50:
        print("\n  ⚠ WARNING")
        print("  Dataset contains a very large number of duplicate records.")
        print("  100% accuracy may be artificially inflated.")
        print("  Model performance should be interpreted carefully.")

    print("=" * 60)


def train_and_compare(knn_test_size=200):
    print("=" * 60)
    print("  🚑 SMART EMERGENCY RESPONSE SYSTEM")
    print("     Phase 2: Model Training & Comparison")
    print("=" * 60)

    print("\n[1/5] Loading and preprocessing data...")

    # Original evaluation (with duplicates)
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
    ) = load_and_prepare(DS_PATH, SEV_PATH, remove_duplicates=False)

    # Duplicate-cleaned evaluation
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
    ) = load_and_prepare(DS_PATH, SEV_PATH, remove_duplicates=True)

    print_dataset_quality_report(duplicate_report)
    print("\n" + "=" * 60)
    print("Duplicate-cleaned Dataset Evaluation")
    print("=" * 60)
    print(f"  Total Records      : {duplicate_report_clean['total_records']}")
    print(f"  Unique Records     : {duplicate_report_clean['unique_records']}")
    print(f"  Duplicate Records  : {duplicate_report_clean['duplicate_records']}")
    print(f"  Duplicate %        : {duplicate_report_clean['duplicate_percentage']}%")
    print(f"  Train size         : {len(X_train_clean)} | Test size : {len(X_test_clean)}")

    X_train_norm = normalize(X_train)
    X_test_norm = normalize(X_test)

    X_test_knn = X_test_norm[:knn_test_size]
    y_test_knn = y_test[:knn_test_size]

    all_results = {}

    print("\n[2/5] Training Naive Bayes...")
    t0 = time.time()

    nb = NaiveBayesClassifier(laplace_smoothing=1)
    nb.fit(X_train, y_train)

    nb_train_time = round(time.time() - t0, 4)

    print("[2/5] Evaluating Naive Bayes on full test set...")
    t0 = time.time()

    nb_preds = nb.predict(X_test)

    nb_pred_time = round(time.time() - t0, 4)

    nb_results = full_report(y_test, nb_preds, model_name="Naive Bayes")
    nb_results['train_time'] = nb_train_time
    nb_results['pred_time'] = nb_pred_time
    nb_results['test_size'] = len(X_test)

    all_results['Naive Bayes'] = nb_results

    print(f"\n[3/5] Training KNN (k=5, evaluating on {knn_test_size} samples)...")
    t0 = time.time()

    knn = KNNClassifier(k=5, distance_metric='euclidean')
    knn.fit(X_train_norm, y_train)

    knn_train_time = round(time.time() - t0, 4)

    print("[3/5] Evaluating KNN...")
    t0 = time.time()

    knn_preds = knn.predict(X_test_knn)

    knn_pred_time = round(time.time() - t0, 4)

    knn_results = full_report(y_test_knn, knn_preds, model_name="KNN (k=5)")
    knn_results['train_time'] = knn_train_time
    knn_results['pred_time'] = knn_pred_time
    knn_results['test_size'] = knn_test_size

    all_results['KNN (k=5)'] = knn_results

    print("\n[4/5] Model Comparison...")
    compare_models(all_results)

    print("  ⏱️  Training & Inference Times:")
    for name, r in all_results.items():
        print(
            f"     {name:<20} Train: {r['train_time']}s  "
            f"Predict: {r['pred_time']}s  "
            f"(on {r['test_size']} samples)"
        )
        
    
    # ==========================================================
    # DUPLICATE-CLEANED EVALUATION
    # ==========================================================

    print("\n" + "=" * 60)
    print("DUPLICATE-CLEANED MODEL EVALUATION")
    print("=" * 60)

    X_train_norm_clean = normalize(X_train_clean)
    X_test_norm_clean = normalize(X_test_clean)

    # Naive Bayes
    nb_clean = NaiveBayesClassifier(laplace_smoothing=1)
    nb_clean.fit(X_train_clean, y_train_clean)

    nb_clean_preds = nb_clean.predict(X_test_clean)

    nb_clean_results = full_report(
        y_test_clean,
        nb_clean_preds,
        model_name="Naive Bayes (Clean)"
    )

    # KNN
    knn_clean = KNNClassifier(k=5, distance_metric='euclidean')
    knn_clean.fit(X_train_norm_clean, y_train_clean)

    clean_knn_test_size = min(200, len(X_test_norm_clean))

    knn_clean_preds = knn_clean.predict(
        X_test_norm_clean[:clean_knn_test_size]
    )

    knn_clean_results = full_report(
       y_test_clean[:clean_knn_test_size],
       knn_clean_preds,
       model_name="KNN (Clean)"
    )

    print("\n✅ Duplicate-cleaned evaluation completed")
    print(
        f"NB Clean Accuracy : "
        f"{nb_clean_results['accuracy'] * 100:.2f}%"
    )
    print(
        f"KNN Clean Accuracy: "
        f"{knn_clean_results['accuracy'] * 100:.2f}%"
    )

    # ==========================================================
    # STEP 4 — K-FOLD CROSS VALIDATION ON CLEANED DATASET
    # ==========================================================

    print("\n" + "=" * 60)
    print("STEP 4 — K-FOLD CROSS VALIDATION ON CLEANED DATASET")
    print("=" * 60)

    X_clean_all = X_train_clean + X_test_clean
    y_clean_all = y_train_clean + y_test_clean

    cv_nb_results = cross_validate_model(
        NaiveBayesClassifier,
        X_clean_all,
        y_clean_all,
        k=5,
        model_name="Naive Bayes CV",
        laplace_smoothing=1
    )

    cv_knn_results = cross_validate_model(
        KNNClassifier,
        X_clean_all,
        y_clean_all,
        k=5,
        model_name="KNN CV",
        distance_metric='euclidean'
    )

    print("\n[5/5] Saving results...")

    save_data = {
        "dataset_quality": {
            "total_records": duplicate_report["total_records"],
            "unique_records": duplicate_report["unique_records"],
            "duplicate_records": duplicate_report["duplicate_records"],
            "duplicate_percentage": duplicate_report["duplicate_percentage"],
        }
    }

    for name, r in all_results.items():
        save_data[name] = {
            'accuracy': r['accuracy'],
            'precision': r['precision'],
            'recall': r['recall'],
            'f1': r['f1'],
            'train_time': r['train_time'],
            'pred_time': r['pred_time'],
            'test_size': r['test_size'],
        }

    with open(SAVE_PATH, 'w') as f:
        json.dump(save_data, f, indent=2)

    print(f"[INFO] Results saved to '{SAVE_PATH}'")

    print("\n" + "=" * 60)
    print("  DATASET QUALITY WARNING")
    print("=" * 60)

    if duplicate_report["duplicate_percentage"] > 50:
        print(f"  ⚠ Duplicate Rate = {duplicate_report['duplicate_percentage']}%")
        print("  ⚠ Accuracy values may not represent true real-world performance.")
    else:
        print("  Dataset duplicate rate is acceptable.")

    print("=" * 60)

    print("\n" + "=" * 60)
    print("  ✅ Phase 2 Complete!")
    print(f"  Naive Bayes Accuracy : {nb_results['accuracy'] * 100:.2f}%")
    print(f"  KNN Accuracy         : {knn_results['accuracy'] * 100:.2f}%")

    winner = max(all_results, key=lambda m: all_results[m]['f1'])

    print(f"  🏆 Better Model      : {winner}")
    print("=" * 60)

    return (
        all_results,
        nb,
        knn,
        symptoms,
        weights,
        sev_train,
        sev_test,
        duplicate_report,
    )


def predict_patient(symptom_list, all_symptoms, weights, nb_model, knn_model, sev_train):
    sym_clean = [s.strip().lower().replace(' ', '_') for s in symptom_list]
    vector = [1 if s in sym_clean else 0 for s in all_symptoms]

    nb_disease, nb_conf = nb_model.predict_single(vector)
    nb_top3 = sorted(nb_conf.items(), key=lambda x: x[1], reverse=True)[:3]

    nb_severity, sev_score, max_score, sev_conf = \
        nb_model.predict_severity(symptom_list, all_symptoms, weights)

    knn_disease, knn_conf, neighbours = knn_model.predict_single(vector)
    knn_top3 = sorted(knn_conf.items(), key=lambda x: x[1], reverse=True)[:3]

    knn_severity, knn_sev_conf, _ = \
        knn_model.predict_severity_from_vector(vector, sev_train)

    disease_agree = nb_disease == knn_disease
    severity_agree = nb_severity == knn_severity

    final_severity = nb_severity

    result = {
        'symptoms_entered': symptom_list,

        'nb': {
            'disease': nb_disease,
            'top3': nb_top3,
            'severity': nb_severity,
            'sev_score': sev_score,
            'sev_conf': sev_conf,
        },

        'knn': {
            'disease': knn_disease,
            'top3': knn_top3,
            'severity': knn_severity,
            'sev_conf': knn_sev_conf,
            'neighbours': neighbours,
        },

        'agreement': {
            'disease': disease_agree,
            'severity': severity_agree,
        },

        'final_severity': final_severity,
        'severity_score': sev_score,
    }

    return result


if __name__ == '__main__':
    results, nb, knn, symptoms, weights, sev_train, sev_test, duplicate_report = \
        train_and_compare(knn_test_size=200)
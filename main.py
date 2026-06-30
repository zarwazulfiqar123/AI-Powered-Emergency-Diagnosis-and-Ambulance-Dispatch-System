"""
Smart Emergency Response System
Phase 6 - Main Entry Point & Full Integration Test

Runs all 4 AI components together in sequence:
  1. Load data + train ML models (NB + KNN)
  2. Run A* Search for a sample patient
  3. Run Genetic Algorithm for multi-patient dispatch
  4. Print full integrated summary report

Step 1 Fix:
- Uses sev_train and sev_test directly.

Step 2 Fix:
- Uses duplicate_report from preprocessor.
- Prints dataset quality warning.
- Shows that 100% accuracy may be misleading due to duplicates.
"""

import os
import sys
import random
import time

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data.preprocessor import load_and_prepare, normalize
from ml.naive_bayes import NaiveBayesClassifier
from ml.knn import KNNClassifier
from ml.evaluate import full_report, compare_models, cross_validate_model
from search.city_map import AMBULANCES
from search.astar import find_best_hospital_route, compare_algorithms
from optimisation.genetic_algorithm import GeneticAlgorithm


DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
DS_PATH = os.path.join(DATA_DIR, 'dataset.csv')
SEV_PATH = os.path.join(DATA_DIR, 'symptom_severity.csv')


def print_banner():
    print("\n" + "=" * 65)
    print("        SMART EMERGENCY RESPONSE SYSTEM")
    print("        AI-Powered Patient Triage & Dispatch")
    print("=" * 65)
    print("  AI Components:")
    print("    [1] Naive Bayes Classifier   (Machine Learning)")
    print("    [2] KNN Classifier           (Machine Learning)")
    print("    [3] A* Search                (Pathfinding)")
    print("    [4] Genetic Algorithm        (Optimisation)")
    print("=" * 65 + "\n")


def section(title):
    print(f"\n{'─' * 65}")
    print(f"  {title}")
    print(f"{'─' * 65}")


def print_dataset_quality_report(duplicate_report):
    section("Dataset Quality Check")

    print(f"  Total Records     : {duplicate_report['total_records']}")
    print(f"  Unique Records    : {duplicate_report['unique_records']}")
    print(f"  Duplicate Records : {duplicate_report['duplicate_records']}")
    print(f"  Duplicate %       : {duplicate_report['duplicate_percentage']}%")

    if duplicate_report["duplicate_percentage"] > 50:
        print("\n  ⚠ WARNING")
        print("  Dataset contains a very large number of duplicate records.")
        print("  100% ML accuracy may be inflated because train/test data contain repeated patterns.")
        print("  Results should be explained as dataset-limited, not real-world perfect performance.")


def run_ml_phase(X_train, X_test, y_train, y_test, X_train_norm, X_test_norm):
    section("PHASE 1+2 — Machine Learning: Naive Bayes & KNN")

    print("\n[NB] Training Naive Bayes...")
    t0 = time.time()

    nb = NaiveBayesClassifier(laplace_smoothing=1)
    nb.fit(X_train, y_train)

    nb_train_time = round(time.time() - t0, 4)

    nb_preds = nb.predict(X_test)
    nb_results = full_report(y_test, nb_preds, model_name="Naive Bayes")
    nb_results['train_time'] = nb_train_time

    print("\n[KNN] Training KNN (k=5)...")
    t0 = time.time()

    knn = KNNClassifier(k=5, distance_metric='euclidean')
    knn.fit(X_train_norm, y_train)

    knn_train_time = round(time.time() - t0, 4)

    print("[KNN] Evaluating on 200 test samples...")
    knn_preds = knn.predict(X_test_norm[:200])

    knn_results = full_report(y_test[:200], knn_preds, model_name="KNN (k=5)")
    knn_results['train_time'] = knn_train_time

    compare_models({'Naive Bayes': nb_results, 'KNN (k=5)': knn_results})

    return nb, knn, nb_results, knn_results

def run_clean_cv_phase():
    section("STEP 3+4 — Duplicate-Cleaned Evaluation & K-Fold Cross Validation")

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

    X_train_norm_clean = normalize(X_train_clean)
    X_test_norm_clean = normalize(X_test_clean)

    print("\n[Clean NB] Training Naive Bayes...")
    nb_clean = NaiveBayesClassifier(laplace_smoothing=1)
    nb_clean.fit(X_train_clean, y_train_clean)
    nb_clean_preds = nb_clean.predict(X_test_clean)
    nb_clean_results = full_report(
        y_test_clean,
        nb_clean_preds,
        model_name="Naive Bayes Clean"
    )

    print("\n[Clean KNN] Training KNN...")
    knn_clean = KNNClassifier(k=5, distance_metric='euclidean')
    knn_clean.fit(X_train_norm_clean, y_train_clean)
    knn_clean_preds = knn_clean.predict(X_test_norm_clean)
    knn_clean_results = full_report(
        y_test_clean,
        knn_clean_preds,
        model_name="KNN Clean"
    )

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

    return nb_clean_results, knn_clean_results, cv_nb_results, cv_knn_results

def run_astar_phase(patient_pos, severity):
    section("PHASE 3 — A* Search: Optimal Hospital Routing")

    print(f"\n  Patient Position : {patient_pos}")
    print(f"  Severity Level   : {severity}")

    best, all_routes = find_best_hospital_route(patient_pos, severity)

    if best and best['found']:
        print(f"\n  Route: {' -> '.join(str(p) for p in best['path'])}")
        compare_algorithms(patient_pos, best['hospital_pos'])
    else:
        print("  No route found for this patient position.")

    return best


def run_ga_phase(patient_positions):
    section("PHASE 4 — Genetic Algorithm: Ambulance Dispatch")

    ambulance_ids = list(AMBULANCES.keys())
    ambulance_list = [AMBULANCES[a]['pos'] for a in ambulance_ids]

    print(f"\n  Patients   : {patient_positions}")
    print(f"  Ambulances : {list(zip(ambulance_ids, ambulance_list))}")

    ga = GeneticAlgorithm(
        pop_size=50,
        max_generations=100,
        mutation_rate=0.1,
        tournament_size=5
    )

    best_chrom, best_fit, history = ga.run(
        patient_positions,
        ambulance_list,
        verbose=True
    )

    assignments = ga.decode_assignment(
        best_chrom,
        patient_positions,
        ambulance_ids,
        ambulance_list
    )

    ga.print_results(assignments, best_fit)
    ga.print_convergence()

    improvement = round((history[0] - best_fit) / max(history[0], 1) * 100, 1)

    print(f"  GA Improvement: {improvement}% over 100 generations")
    print(f"  Initial Fitness: {history[0]:.2f}  ->  Final Fitness: {best_fit:.2f}")

    return assignments, best_fit, history


def print_final_summary(nb_results, knn_results, nb_clean_results, knn_clean_results, cv_nb_results, cv_knn_results,
                        astar_result, assignments, ga_fitness, patient_pos, severity, duplicate_report):
    print("\n" + "=" * 65)
    print("  FULL INTEGRATED SYSTEM SUMMARY")
    print("=" * 65)

    print(f"\n  [DATA] Total Records       : {duplicate_report['total_records']}")
    print(f"  [DATA] Unique Records      : {duplicate_report['unique_records']}")
    print(f"  [DATA] Duplicate Records   : {duplicate_report['duplicate_records']}")
    print(f"  [DATA] Duplicate Rate      : {duplicate_report['duplicate_percentage']}%")

    if duplicate_report["duplicate_percentage"] > 50:
        print("  [DATA] Warning             : Accuracy may be inflated due to repeated records.")

    print(f"\n  [ML] Naive Bayes Accuracy  : {nb_results['accuracy'] * 100:.2f}%")
    print(f"  [ML] KNN Accuracy          : {knn_results['accuracy'] * 100:.2f}%")
    print(f"  [ML] Macro F1 (NB)         : {nb_results['f1'] * 100:.2f}%")
    print(f"  [ML] Macro F1 (KNN)        : {knn_results['f1'] * 100:.2f}%")

    print(f"\n  [ML-CLEAN] NB Clean Accuracy  : {nb_clean_results['accuracy'] * 100:.2f}%")
    print(f"  [ML-CLEAN] KNN Clean Accuracy : {knn_clean_results['accuracy'] * 100:.2f}%")

    print(f"\n  [5-FOLD CV] NB Accuracy       : {cv_nb_results['accuracy'] * 100:.2f}%")
    print(f"  [5-FOLD CV] KNN Accuracy      : {cv_knn_results['accuracy'] * 100:.2f}%")

    if astar_result and astar_result['found']:
        print(f"\n  [A*] Patient Position      : {patient_pos}")
        print(f"  [A*] Severity              : {severity}")
        print(f"  [A*] Best Hospital         : {astar_result['hospital_name']}")
        print(f"  [A*] Path Cost             : {astar_result['cost']} steps")
        print(f"  [A*] Est. Travel Time      : ~{astar_result['cost'] * 2} minutes")
        print(f"  [A*] Nodes Explored        : {astar_result['nodes_explored']}")

    print(f"\n  [GA] Best Fitness Score    : {ga_fitness:.2f}")
    print(f"  [GA] Ambulances Assigned   : {len(assignments)}")

    total_dist = sum(a['distance'] for a in assignments)
    avg_eta = sum(a['eta_minutes'] for a in assignments) / len(assignments)

    print(f"  [GA] Total Distance        : {total_dist} grid units")
    print(f"  [GA] Avg ETA per Patient   : ~{avg_eta:.1f} minutes")

    print("\n" + "=" * 65)
    print("  ALL 4 AI COMPONENTS EXECUTED SUCCESSFULLY")
    print("  Run 'python -m streamlit run ui/app.py' for the full GUI")
    print("=" * 65 + "\n")


def main():
    print_banner()

    section("Loading & Preprocessing Dataset")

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
    ) = load_and_prepare(DS_PATH, SEV_PATH)

    print_dataset_quality_report(duplicate_report)

    X_train_norm = normalize(X_train)
    X_test_norm = normalize(X_test)

    nb, knn, nb_results, knn_results = run_ml_phase(
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_norm,
        X_test_norm
    )
    
    nb_clean_results, knn_clean_results, cv_nb_results, cv_knn_results = run_clean_cv_phase()
    patient_pos = (7, 4)
    severity = 'CRITICAL'

    astar_result = run_astar_phase(patient_pos, severity)

    random.seed(42)
    patient_positions = [(2, 3), (6, 7), (1, 5), (8, 2)]

    assignments, ga_fitness, ga_history = run_ga_phase(patient_positions)

    print_final_summary(
        nb_results,
    knn_results,
    nb_clean_results,
    knn_clean_results,
    cv_nb_results,
    cv_knn_results,
    astar_result,
    assignments,
    ga_fitness,
    patient_pos,
    severity,
    duplicate_report
    )


if __name__ == '__main__':
    main()
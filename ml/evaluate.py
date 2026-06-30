"""
Smart Emergency Response System
Evaluation Metrics (All from Scratch)

Computes:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - Confusion Matrix
  - Per-class breakdown
  - Manual K-Fold Cross Validation
"""


# ─────────────────────────────────────────────
#  CONFUSION MATRIX
# ─────────────────────────────────────────────

def confusion_matrix(y_true, y_pred):
    classes = sorted(set(y_true) | set(y_pred))
    matrix = {c: {p: 0 for p in classes} for c in classes}

    for actual, predicted in zip(y_true, y_pred):
        matrix[actual][predicted] += 1

    return matrix, classes


def print_confusion_matrix(matrix, classes, max_classes=15):
    display_classes = classes[:max_classes]
    col_w = 14

    print("\n📊 CONFUSION MATRIX (first 15 classes shown)")
    print("─" * (col_w * (len(display_classes) + 1)))

    header = f"{'Actual / Pred':<{col_w}}"
    for c in display_classes:
        header += f"{c[:col_w - 1]:<{col_w}}"

    print(header)
    print("─" * (col_w * (len(display_classes) + 1)))

    for actual in display_classes:
        row = f"{actual[:col_w - 1]:<{col_w}}"

        for pred in display_classes:
            val = matrix[actual][pred]
            mark = f"[{val}]" if actual == pred else f" {val} "
            row += f"{mark:<{col_w}}"

        print(row)

    print("─" * (col_w * (len(display_classes) + 1)))


# ─────────────────────────────────────────────
#  PER-CLASS METRICS
# ─────────────────────────────────────────────

def per_class_metrics(matrix, classes):
    results = {}

    for c in classes:
        tp = matrix[c][c]
        fp = sum(matrix[other][c] for other in classes if other != c)
        fn = sum(matrix[c][other] for other in classes if other != c)

        support = sum(matrix[c].values())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall > 0:
            f1 = (2 * precision * recall) / (precision + recall)
        else:
            f1 = 0.0

        results[c] = {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4),
            'support': support
        }

    return results


def macro_average(per_class):
    n = len(per_class)

    if n == 0:
        return 0, 0, 0

    macro_p = sum(v['precision'] for v in per_class.values()) / n
    macro_r = sum(v['recall'] for v in per_class.values()) / n
    macro_f1 = sum(v['f1'] for v in per_class.values()) / n

    return round(macro_p, 4), round(macro_r, 4), round(macro_f1, 4)


def accuracy(y_true, y_pred):
    if len(y_true) == 0:
        return 0.0

    correct = sum(t == p for t, p in zip(y_true, y_pred))
    return round(correct / len(y_true), 4)


# ─────────────────────────────────────────────
#  FULL REPORT
# ─────────────────────────────────────────────

def full_report(y_true, y_pred, model_name="Model", show_matrix=True):
    print(f"\n{'=' * 55}")
    print(f"  📋 EVALUATION REPORT — {model_name}")
    print(f"{'=' * 55}")

    acc = accuracy(y_true, y_pred)
    print(f"\n  ✅ Overall Accuracy : {acc * 100:.2f}%")

    matrix, classes = confusion_matrix(y_true, y_pred)

    if show_matrix:
        print_confusion_matrix(matrix, classes)

    per_class = per_class_metrics(matrix, classes)
    mac_p, mac_r, mac_f1 = macro_average(per_class)

    print("\n  📊 Macro Averages:")
    print(f"     Precision : {mac_p * 100:.2f}%")
    print(f"     Recall    : {mac_r * 100:.2f}%")
    print(f"     F1 Score  : {mac_f1 * 100:.2f}%")

    top5 = sorted(
        per_class.items(),
        key=lambda x: x[1]['f1'],
        reverse=True
    )[:5]

    print("\n  🏆 Top-5 Classes by F1:")
    for cls, m in top5:
        print(
            f"     {cls:<35} F1={m['f1'] * 100:.1f}%  "
            f"P={m['precision'] * 100:.1f}%  "
            f"R={m['recall'] * 100:.1f}%  "
            f"Support={m['support']}"
        )

    print(f"{'=' * 55}\n")

    return {
        'accuracy': acc,
        'precision': mac_p,
        'recall': mac_r,
        'f1': mac_f1,
        'per_class': per_class,
        'matrix': matrix,
        'classes': classes
    }


# ─────────────────────────────────────────────
#  MODEL COMPARISON
# ─────────────────────────────────────────────

def compare_models(results_dict):
    print(f"\n{'=' * 65}")
    print("  🤖 MODEL COMPARISON TABLE")
    print(f"{'=' * 65}")
    print(f"  {'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print(f"  {'-' * 65}")

    best_model = max(results_dict.items(), key=lambda x: x[1]['f1'])

    for name, r in results_dict.items():
        marker = " ← BEST" if name == best_model[0] else ""

        print(
            f"  {name:<25} "
            f"{r['accuracy'] * 100:>9.2f}% "
            f"{r['precision'] * 100:>9.2f}% "
            f"{r['recall'] * 100:>9.2f}% "
            f"{r['f1'] * 100:>9.2f}%"
            f"{marker}"
        )

    print(f"{'=' * 65}\n")


# ─────────────────────────────────────────────
#  MANUAL K-FOLD CROSS VALIDATION
# ─────────────────────────────────────────────

def make_k_folds(X, y, k=5, seed=42):
    """
    Creates K folds manually without sklearn.

    Returns:
        list of folds, where each fold is a list of indexes
    """
    import random

    indexes = list(range(len(X)))
    random.seed(seed)
    random.shuffle(indexes)

    fold_size = len(indexes) // k
    folds = []

    for i in range(k):
        start = i * fold_size

        if i == k - 1:
            end = len(indexes)
        else:
            end = start + fold_size

        folds.append(indexes[start:end])

    return folds


def cross_validate_model(model_class, X, y, k=5, model_name="Model", **model_kwargs):
    """
    Manual K-Fold Cross Validation.

    Process:
        1. Divide dataset into K folds
        2. Train on K-1 folds
        3. Test on remaining fold
        4. Repeat K times
        5. Average all metrics

    Args:
        model_class  : NaiveBayesClassifier or KNNClassifier
        X            : feature vectors
        y            : labels
        k            : number of folds
        model_name   : display name
        model_kwargs : model parameters

    Returns:
        dict with average accuracy, precision, recall, f1
    """
    if k < 2:
        raise ValueError("k must be at least 2 for cross-validation.")

    if len(X) < k:
        raise ValueError("Number of samples must be greater than or equal to k.")

    print("\n" + "=" * 65)
    print(f"  🔄 {k}-FOLD CROSS VALIDATION — {model_name}")
    print("=" * 65)

    folds = make_k_folds(X, y, k=k, seed=42)

    fold_results = []

    for fold_no in range(k):
        test_indexes = folds[fold_no]

        train_indexes = []
        for i in range(k):
            if i != fold_no:
                train_indexes.extend(folds[i])

        X_train = [X[i] for i in train_indexes]
        y_train = [y[i] for i in train_indexes]
        X_test = [X[i] for i in test_indexes]
        y_test = [y[i] for i in test_indexes]

        print(f"\n  Fold {fold_no + 1}/{k}")
        print(f"  Train size: {len(X_train)} | Test size: {len(X_test)}")

        model = model_class(**model_kwargs)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        report = full_report(
            y_test,
            y_pred,
            model_name=f"{model_name} Fold {fold_no + 1}",
            show_matrix=False
        )

        fold_results.append(report)

    avg_accuracy = round(sum(r['accuracy'] for r in fold_results) / k, 4)
    avg_precision = round(sum(r['precision'] for r in fold_results) / k, 4)
    avg_recall = round(sum(r['recall'] for r in fold_results) / k, 4)
    avg_f1 = round(sum(r['f1'] for r in fold_results) / k, 4)

    print("\n" + "=" * 65)
    print(f"  ✅ AVERAGE {k}-FOLD CV RESULT — {model_name}")
    print("=" * 65)
    print(f"  Accuracy  : {avg_accuracy * 100:.2f}%")
    print(f"  Precision : {avg_precision * 100:.2f}%")
    print(f"  Recall    : {avg_recall * 100:.2f}%")
    print(f"  F1 Score  : {avg_f1 * 100:.2f}%")
    print("=" * 65 + "\n")

    return {
        'accuracy': avg_accuracy,
        'precision': avg_precision,
        'recall': avg_recall,
        'f1': avg_f1,
        'folds': fold_results
    }


# ─────────────────────────────────────────────
#  QUICK TEST
# ─────────────────────────────────────────────

if __name__ == '__main__':
    y_true = ['Flu', 'Cold', 'Flu', 'COVID', 'Cold', 'Flu', 'COVID', 'Cold']
    y_pred = ['Flu', 'Flu', 'Flu', 'COVID', 'Cold', 'Cold', 'COVID', 'Cold']

    results = full_report(y_true, y_pred, model_name="Test Model")
    print(f"✅ Evaluate module OK — Accuracy: {results['accuracy'] * 100:.1f}%")
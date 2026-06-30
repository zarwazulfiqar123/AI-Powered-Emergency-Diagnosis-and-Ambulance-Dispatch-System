"""
Smart Emergency Response System
Phase 2 - KNN Classifier (Built 100% from Scratch)

Theory:
  For a new patient, find the K most similar patients
  from training data using Euclidean distance.
  The majority disease among those K neighbors = prediction.

  Distance(A, B) = sqrt( Σ (a_i - b_i)² )
"""

import math
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


# ─────────────────────────────────────────────
#  DISTANCE FUNCTIONS
# ─────────────────────────────────────────────

def euclidean_distance(a, b):
    """
    Euclidean distance between two feature vectors.
    d = sqrt( sum( (a_i - b_i)^2 ) )
    """
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def hamming_distance(a, b):
    """
    Hamming distance — counts positions where vectors differ.
    Best for pure binary features (symptoms present/absent).
    """
    return sum(x != y for x, y in zip(a, b))


# ─────────────────────────────────────────────
#  KNN CLASSIFIER CLASS
# ─────────────────────────────────────────────

class KNNClassifier:
    """
    K-Nearest Neighbours Classifier.
    All distance computations done manually — no sklearn or numpy.
    Supports both Euclidean and Hamming distance.
    """

    def __init__(self, k=5, distance_metric='euclidean'):
        """
        Args:
            k (int)              : number of neighbours to consider
            distance_metric (str): 'euclidean' or 'hamming'
        """
        self.k               = k
        self.distance_metric = distance_metric
        self.X_train         = []
        self.y_train         = []

    # ──────────────────────────────────────────
    #  TRAINING (KNN just memorises data)
    # ──────────────────────────────────────────

    def fit(self, X_train, y_train):
        """
        KNN is a lazy learner — no actual computation at training.
        Just stores the training data for later lookup.
        """
        self.X_train = X_train
        self.y_train = y_train
        print(f"[KNN] Stored {len(X_train)} training samples | "
              f"k={self.k} | metric={self.distance_metric}")
        return self

    # ──────────────────────────────────────────
    #  DISTANCE CALCULATION
    # ──────────────────────────────────────────

    def _compute_distance(self, a, b):
        """Dispatches to the correct distance function."""
        if self.distance_metric == 'hamming':
            return hamming_distance(a, b)
        return euclidean_distance(a, b)

    # ──────────────────────────────────────────
    #  PREDICTION — SINGLE SAMPLE
    # ──────────────────────────────────────────

    def predict_single(self, x):
        """
        Predicts disease for one feature vector.

        Steps:
          1. Compute distance from x to every training sample
          2. Sort by distance (ascending)
          3. Take top-K nearest neighbours
          4. Majority vote among their labels

        Returns: (predicted_label, confidence_dict, neighbours_info)
        """

        # ── Step 1 & 2: Compute and sort distances ──
        distances = []
        for i, train_x in enumerate(self.X_train):
            d = self._compute_distance(x, train_x)
            distances.append((d, i))

        distances.sort(key=lambda item: item[0])

        # ── Step 3: Take K nearest neighbours ──
        k_nearest = distances[:self.k]

        # ── Step 4: Majority vote ──
        vote_counts = {}
        for dist, idx in k_nearest:
            label = self.y_train[idx]
            vote_counts[label] = vote_counts.get(label, 0) + 1

        # Confidence = vote share of each class among K neighbours
        confidence = {
            label: round(count / self.k * 100, 2)
            for label, count in vote_counts.items()
        }

        predicted = max(vote_counts, key=vote_counts.get)

        # Neighbour info for explainability
        neighbours_info = [
            {'distance': round(d, 4), 'label': self.y_train[idx]}
            for d, idx in k_nearest
        ]

        return predicted, confidence, neighbours_info

    # ──────────────────────────────────────────
    #  PREDICTION — BATCH
    # ──────────────────────────────────────────

    def predict(self, X):
        """
        Predicts labels for a list of feature vectors.
        Prints progress every 100 samples.
        Returns: list of predicted labels
        """
        predictions = []
        total = len(X)
        for i, x in enumerate(X):
            label, _, _ = self.predict_single(x)
            predictions.append(label)
            if (i + 1) % 100 == 0 or (i + 1) == total:
                print(f"[KNN] Predicting... {i+1}/{total}", end='\r')
        print()
        return predictions

    # ──────────────────────────────────────────
    #  ACCURACY
    # ──────────────────────────────────────────

    def score(self, X_test, y_test):
        """
        Computes classification accuracy on test set.
        Returns: accuracy as float (0.0 to 1.0)
        """
        predictions = self.predict(X_test)
        correct     = sum(p == t for p, t in zip(predictions, y_test))
        accuracy    = correct / len(y_test)
        print(f"[KNN] Accuracy (k={self.k}): {accuracy*100:.2f}%")
        return accuracy, predictions

    # ──────────────────────────────────────────
    #  FIND BEST K (Cross-validation style)
    # ──────────────────────────────────────────

    def find_best_k(self, X_train, y_train, X_val, y_val, k_range=range(1, 12, 2)):
        """
        Tests multiple values of K on validation data.
        Returns the K with highest accuracy.

        Args:
            k_range: values of K to try (default: 1,3,5,7,9,11)
        """
        print(f"\n[KNN] Finding best K from {list(k_range)}...")
        results = {}

        for k in k_range:
            self.k       = k
            self.X_train = X_train
            self.y_train = y_train
            acc, _       = self.score(X_val, y_val)
            results[k]   = acc
            print(f"      K={k} → Accuracy: {acc*100:.2f}%")

        best_k   = max(results, key=results.get)
        best_acc = results[best_k]
        print(f"\n[KNN] ✅ Best K = {best_k} (Accuracy: {best_acc*100:.2f}%)")

        self.k = best_k
        return best_k, results

    # ──────────────────────────────────────────
    #  SEVERITY PREDICTION
    # ──────────────────────────────────────────

    def predict_severity_from_vector(self, x, severity_labels_train):
        """
        Uses KNN to predict severity (CRITICAL/MODERATE/MILD)
        based on similarity to training samples.

        Args:
            x                    : binary feature vector of patient
            severity_labels_train: severity label for each training sample

        Returns: (severity, confidence_pct, neighbours_info)
        """
        distances = []
        for i, train_x in enumerate(self.X_train):
            d = self._compute_distance(x, train_x)
            distances.append((d, i))

        distances.sort(key=lambda item: item[0])
        k_nearest = distances[:self.k]

        vote_counts = {}
        for dist, idx in k_nearest:
            label = severity_labels_train[idx]
            vote_counts[label] = vote_counts.get(label, 0) + 1

        severity   = max(vote_counts, key=vote_counts.get)
        confidence = round(vote_counts[severity] / self.k * 100, 1)

        neighbours_info = [
            {'distance': round(d, 4), 'severity': severity_labels_train[idx]}
            for d, idx in k_nearest
        ]

        return severity, confidence, neighbours_info


# ─────────────────────────────────────────────
#  QUICK TEST
# ─────────────────────────────────────────────

if __name__ == '__main__':
    from data.preprocessor import load_and_prepare

    BASE     = os.path.join(os.path.dirname(__file__), '..', 'data')
    ds_path  = os.path.join(BASE, 'dataset.csv')
    sev_path = os.path.join(BASE, 'symptom_severity.csv')

    X_train, X_test, y_train, y_test, severities, symptoms, weights = \
        load_and_prepare(ds_path, sev_path)

    # Use small test set for speed
    X_test_small  = X_test[:100]
    y_test_small  = y_test[:100]

    knn = KNNClassifier(k=5, distance_metric='euclidean')
    knn.fit(X_train, y_train)
    acc, preds = knn.score(X_test_small, y_test_small)

    # Single prediction demo
    pred, conf, neighbours = knn.predict_single(X_test[0])
    print(f"\n✅ KNN Test Prediction")
    print(f"   Actual   : {y_test[0]}")
    print(f"   Predicted: {pred}")
    print(f"   Confidence: {conf}")
    print(f"   Nearest neighbours:")
    for n in neighbours:
        print(f"     dist={n['distance']}  label={n['label']}")

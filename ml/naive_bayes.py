"""
Smart Emergency Response System
Phase 1 - Naive Bayes Classifier (Built 100% from Scratch)

Theory:
  P(disease | symptoms) ∝ P(disease) × ∏ P(symptom_i | disease)

  Using Laplace Smoothing to avoid zero-probability problem:
  P(symptom | disease) = (count + 1) / (total_symptoms_in_class + num_features)
"""

import math
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


# ─────────────────────────────────────────────
#  NAIVE BAYES CLASSIFIER CLASS
# ─────────────────────────────────────────────

class NaiveBayesClassifier:
    """
    Gaussian / Bernoulli Naive Bayes for binary symptom features.
    All computations done manually — no sklearn or numpy.
    """

    def __init__(self, laplace_smoothing=1):
        """
        laplace_smoothing (int): smoothing constant (default=1)
        """
        self.laplace      = laplace_smoothing
        self.class_probs  = {}   # P(disease)
        self.feature_probs = {}  # P(symptom_i | disease)
        self.classes      = []
        self.n_features   = 0

    # ──────────────────────────────────────────
    #  TRAINING
    # ──────────────────────────────────────────

    def fit(self, X_train, y_train):
        """
        Trains the model by computing:
        1. Prior probability of each class P(disease)
        2. Conditional probability P(symptom_i | disease)
           using Laplace smoothing

        Args:
            X_train: list of binary feature vectors
            y_train: list of disease labels
        """
        n_samples       = len(X_train)
        self.n_features = len(X_train[0])
        self.classes    = list(set(y_train))

        # ── Step 1: Group samples by class ──
        class_samples = {c: [] for c in self.classes}
        for x, label in zip(X_train, y_train):
            class_samples[label].append(x)

        # ── Step 2: Compute prior P(disease) ──
        self.class_probs = {}
        for c in self.classes:
            count = len(class_samples[c])
            # Log probability to avoid underflow
            self.class_probs[c] = math.log(count / n_samples)

        # ── Step 3: Compute P(symptom_i | disease) with Laplace ──
        self.feature_probs = {}
        for c in self.classes:
            samples_c = class_samples[c]
            n_c       = len(samples_c)
            probs     = []

            for feature_idx in range(self.n_features):
                # Count how many samples in class c have this symptom = 1
                count_feature = sum(s[feature_idx] for s in samples_c)

                # Laplace smoothed probability
                p = (count_feature + self.laplace) / \
                    (n_c + self.laplace * 2)  # *2 for binary (0 or 1)

                # Store log probability
                probs.append(math.log(p))

            self.feature_probs[c] = probs

        print(f"[NaiveBayes] Trained on {n_samples} samples | {len(self.classes)} classes | {self.n_features} features")
        return self

    # ──────────────────────────────────────────
    #  PREDICTION — SINGLE SAMPLE
    # ──────────────────────────────────────────

    def predict_single(self, x):
        """
        Predicts the disease label for one feature vector.

        Computes log P(disease | symptoms) for each class,
        returns the class with highest score.

        Returns: (predicted_label, confidence_dict)
        """
        scores = {}

        for c in self.classes:
            # Start with log prior
            log_prob = self.class_probs[c]

            # Add log likelihood of each feature
            for i, feature_val in enumerate(x):
                if feature_val == 1:
                    log_prob += self.feature_probs[c][i]
                else:
                    # P(symptom=0 | class) = 1 - P(symptom=1 | class)
                    log_prob += math.log(1 - math.exp(self.feature_probs[c][i]))

            scores[c] = log_prob

        # ── Convert log scores to probabilities ──
        max_score  = max(scores.values())
        # Subtract max for numerical stability before exp
        exp_scores = {c: math.exp(s - max_score) for c, s in scores.items()}
        total      = sum(exp_scores.values())
        confidence = {c: round(v / total * 100, 2) for c, v in exp_scores.items()}

        # Best prediction = highest log probability
        predicted = max(scores, key=scores.get)
        return predicted, confidence

    # ──────────────────────────────────────────
    #  PREDICTION — BATCH
    # ──────────────────────────────────────────

    def predict(self, X):
        """
        Predicts labels for a list of feature vectors.
        Returns: list of predicted labels
        """
        predictions = []
        for x in X:
            label, _ = self.predict_single(x)
            predictions.append(label)
        return predictions

    def predict_proba(self, X):
        """
        Returns confidence scores for each prediction.
        Returns: list of (label, confidence_dict) tuples
        """
        results = []
        for x in X:
            label, conf = self.predict_single(x)
            results.append((label, conf))
        return results

    # ──────────────────────────────────────────
    #  SEVERITY PREDICTION (from symptom list)
    # ──────────────────────────────────────────

    def predict_severity(self, symptom_list, all_symptoms, severity_weights):
        """
        Given a list of symptom strings, computes:
        1. Total severity score using weights
        2. Severity label: CRITICAL / MODERATE / MILD
        3. Confidence percentage

        Args:
            symptom_list    : list of symptom strings entered by user
            all_symptoms    : master symptom list (from preprocessor)
            severity_weights: dict {symptom: weight}

        Returns: (severity_label, score, max_possible_score, confidence_pct)
        """
        score = 0
        for sym in symptom_list:
            sym_clean = sym.strip().lower().replace(' ', '_')
            score += severity_weights.get(sym_clean, 1)

        # Max possible = top 17 symptoms * max weight 7
        max_score = 17 * 7

        if score >= 20:
            severity = 'CRITICAL'
        elif score >= 10:
            severity = 'MODERATE'
        else:
            severity = 'MILD'

        confidence = round(min(score / max_score * 100, 100), 1)
        return severity, score, max_score, confidence

    # ──────────────────────────────────────────
    #  ACCURACY
    # ──────────────────────────────────────────

    def score(self, X_test, y_test):
        """
        Computes classification accuracy.
        Returns: accuracy as float (0.0 to 1.0)
        """
        predictions = self.predict(X_test)
        correct     = sum(p == t for p, t in zip(predictions, y_test))
        accuracy    = correct / len(y_test)
        print(f"[NaiveBayes] Accuracy: {accuracy*100:.2f}%")
        return accuracy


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

    # Train
    nb = NaiveBayesClassifier(laplace_smoothing=1)
    nb.fit(X_train, y_train)

    # Test
    acc = nb.score(X_test, y_test)

    # Single prediction demo
    sample    = X_test[0]
    pred, conf = nb.predict_single(sample)
    actual    = y_test[0]
    top3 = sorted(conf.items(), key=lambda x: x[1], reverse=True)[:3]

    print(f"\n✅ Naive Bayes Test Prediction")
    print(f"   Actual   : {actual}")
    print(f"   Predicted: {pred}")
    print(f"   Top-3 Confidence:")
    for disease, pct in top3:
        print(f"     {disease}: {pct}%")

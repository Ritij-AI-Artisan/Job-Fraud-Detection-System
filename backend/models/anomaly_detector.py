"""
Stylometric Anomaly Detection Module
======================================
Detects unusual writing patterns in fraudulent posts using:
- Isolation Forest
- Local Outlier Factor

Novel contribution: Using stylometric anomaly detection as a complementary
signal to transformer-based classification for fraud detection.

Reference: "Fake Job Post Prediction Using Data Mining" - anomaly detection context
"""

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class StylometricAnomalyDetector:
    """
    Detects anomalous writing patterns using unsupervised methods.
    Trained on legitimate text features to identify outliers.
    """

    STYLOMETRIC_FEATURES = [
        'avg_sentence_length', 'std_sentence_length', 'punctuation_entropy',
        'vocabulary_richness', 'type_token_ratio', 'readability_score',
        'avg_word_length', 'sentiment_polarity', 'sentiment_subjectivity',
        'capitalization_ratio', 'urgency_score', 'suspicious_phrase_score'
    ]

    def __init__(self, contamination: float = 0.1):
        self.contamination = contamination
        self.isolation_forest = IsolationForest(
            n_estimators=200, contamination=contamination,
            random_state=42, n_jobs=-1
        )
        self.lof = LocalOutlierFactor(
            n_neighbors=20, contamination=contamination, novelty=True
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = []

    def _get_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract stylometric feature columns from DataFrame."""
        available = [f for f in self.STYLOMETRIC_FEATURES if f in df.columns]
        self.feature_names = available
        X = df[available].fillna(0).values
        return X

    def train(self, df: pd.DataFrame):
        """Train anomaly detectors on the data."""
        X = self._get_features(df)
        if X.shape[1] == 0:
            logger.warning("No stylometric features found for anomaly detection")
            return

        X_scaled = self.scaler.fit_transform(X)

        logger.info(f"Training Isolation Forest on {X.shape[0]} samples, {X.shape[1]} features")
        self.isolation_forest.fit(X_scaled)

        logger.info("Training Local Outlier Factor")
        self.lof.fit(X_scaled)

        self.is_trained = True

    def predict_anomaly_scores(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Predict anomaly scores using both methods.
        Returns scores in range [0, 1] where 1 = most anomalous.
        """
        if not self.is_trained:
            n = len(df)
            return {
                'isolation_forest_score': np.zeros(n),
                'lof_score': np.zeros(n),
                'combined_anomaly_score': np.zeros(n)
            }

        X = self._get_features(df)
        X_scaled = self.scaler.transform(X)

        # Isolation Forest scores (negative = anomaly)
        if_scores = self.isolation_forest.decision_function(X_scaled)
        # Normalize to [0, 1] where 1 = most anomalous
        if_min, if_max = if_scores.min(), if_scores.max()
        if if_max > if_min:
            if_normalized = 1 - (if_scores - if_min) / (if_max - if_min)
        else:
            if_normalized = np.zeros_like(if_scores)

        # LOF scores
        lof_scores = self.lof.decision_function(X_scaled)
        lof_min, lof_max = lof_scores.min(), lof_scores.max()
        if lof_max > lof_min:
            lof_normalized = 1 - (lof_scores - lof_min) / (lof_max - lof_min)
        else:
            lof_normalized = np.zeros_like(lof_scores)

        # Combined score (average of both methods)
        combined = 0.5 * if_normalized + 0.5 * lof_normalized

        return {
            'isolation_forest_score': if_normalized,
            'lof_score': lof_normalized,
            'combined_anomaly_score': combined
        }

    def get_anomaly_labels(self, df: pd.DataFrame, threshold: float = 0.7) -> np.ndarray:
        """Binary anomaly labels based on threshold."""
        scores = self.predict_anomaly_scores(df)
        return (scores['combined_anomaly_score'] >= threshold).astype(int)

    def get_top_anomalies(self, df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
        """Get the most anomalous samples."""
        scores = self.predict_anomaly_scores(df)
        df_copy = df.copy()
        df_copy['anomaly_score'] = scores['combined_anomaly_score']
        df_copy['if_score'] = scores['isolation_forest_score']
        df_copy['lof_score'] = scores['lof_score']
        return df_copy.nlargest(top_n, 'anomaly_score')

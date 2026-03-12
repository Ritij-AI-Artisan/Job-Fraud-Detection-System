"""
Risk Scoring Engine
====================
Calculates final fraud risk score combining:
- NLP model probability (weight: 0.5)
- Graph anomaly score (weight: 0.3)
- Metadata risk (weight: 0.2)

Range: 0-100
Risk levels:
  0-30: Safe
  30-70: Suspicious
  70-100: High Risk

References:
- "Fake Job Post Prediction Using Data Mining" - risk categorization
- "Bridging the Gap in Phishing Detection" - multi-signal fraud scoring
"""

import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RiskAssessment:
    """Complete risk assessment result."""
    overall_score: float
    risk_level: str
    nlp_score: float
    graph_score: float
    metadata_score: float
    anomaly_score: float
    contributing_factors: List[str] = field(default_factory=list)
    explanation: Dict = field(default_factory=dict)


class FraudRiskScorer:
    """
    Computes comprehensive fraud risk scores by combining
    multiple detection signals.
    """

    RISK_LEVELS = {
        'safe': (0, 30),
        'suspicious': (30, 70),
        'high_risk': (70, 100)
    }

    WEIGHTS = {
        'nlp': 0.5,
        'graph': 0.3,
        'metadata': 0.2
    }

    def __init__(self):
        self.threshold_safe = 30
        self.threshold_suspicious = 70

    def compute_risk_score(
        self,
        nlp_probability: float = 0.0,
        graph_anomaly_score: float = 0.0,
        metadata_risk: float = 0.0,
        anomaly_score: float = 0.0
    ) -> RiskAssessment:
        """
        Compute final fraud risk score.
        All inputs should be in range [0, 1].
        """
        # Clamp inputs
        nlp_prob = np.clip(nlp_probability, 0, 1)
        graph_score = np.clip(graph_anomaly_score, 0, 1)
        meta_score = np.clip(metadata_risk, 0, 1)
        anom_score = np.clip(anomaly_score, 0, 1)

        # Weighted combination (0-1 scale)
        raw_score = (
            self.WEIGHTS['nlp'] * nlp_prob +
            self.WEIGHTS['graph'] * graph_score +
            self.WEIGHTS['metadata'] * meta_score
        )

        # Boost if anomaly detection also flags it
        if anom_score > 0.7:
            raw_score = min(raw_score * 1.15, 1.0)

        # Scale to 0-100
        final_score = round(raw_score * 100, 2)

        # Determine risk level
        if final_score < self.threshold_safe:
            risk_level = "Safe"
        elif final_score < self.threshold_suspicious:
            risk_level = "Suspicious"
        else:
            risk_level = "High Risk"

        # Identify contributing factors
        factors = self._identify_factors(nlp_prob, graph_score, meta_score, anom_score)

        return RiskAssessment(
            overall_score=final_score,
            risk_level=risk_level,
            nlp_score=round(nlp_prob * 100, 2),
            graph_score=round(graph_score * 100, 2),
            metadata_score=round(meta_score * 100, 2),
            anomaly_score=round(anom_score * 100, 2),
            contributing_factors=factors,
            explanation=self._generate_explanation(
                final_score, risk_level, nlp_prob, graph_score, meta_score, anom_score, factors
            )
        )

    def _identify_factors(self, nlp: float, graph: float,
                          meta: float, anomaly: float) -> List[str]:
        """Identify top contributing risk factors."""
        factors = []

        if nlp > 0.6:
            factors.append("Text content indicates potential fraud")
        if nlp > 0.8:
            factors.append("Strong NLP fraud signal detected")

        if graph > 0.5:
            factors.append("Connected to suspicious network cluster")
        if graph > 0.7:
            factors.append("High graph anomaly - potential coordinated fraud")

        if meta > 0.5:
            factors.append("Metadata inconsistencies detected")
        if meta > 0.7:
            factors.append("Missing critical job posting information")

        if anomaly > 0.7:
            factors.append("Unusual writing style detected")
        if anomaly > 0.9:
            factors.append("Extreme stylometric anomaly")

        if not factors:
            factors.append("No significant risk factors identified")

        return factors

    def _generate_explanation(self, score: float, level: str,
                              nlp: float, graph: float, meta: float,
                              anomaly: float, factors: List[str]) -> Dict:
        """Generate human-readable explanation."""
        return {
            'summary': f"Fraud Risk Score: {score}/100 ({level})",
            'breakdown': {
                'NLP Analysis': f"{nlp*100:.1f}% fraud probability",
                'Network Analysis': f"{graph*100:.1f}% graph anomaly",
                'Metadata Analysis': f"{meta*100:.1f}% metadata risk",
                'Style Analysis': f"{anomaly*100:.1f}% style anomaly"
            },
            'top_factors': factors[:5],
            'recommendation': self._get_recommendation(level)
        }

    def _get_recommendation(self, level: str) -> str:
        if level == "Safe":
            return "This posting appears legitimate. Standard verification recommended."
        elif level == "Suspicious":
            return ("This posting shows warning signs. Verify company details, "
                   "check official website, and never send personal/financial information.")
        else:
            return ("HIGH RISK: This posting has strong fraud indicators. "
                   "Do not share personal information. Report to authorities. "
                   "Verify through official company channels only.")

    def batch_score(self, nlp_probs: np.ndarray,
                    graph_scores: np.ndarray = None,
                    meta_scores: np.ndarray = None,
                    anomaly_scores: np.ndarray = None) -> List[RiskAssessment]:
        """Score multiple items at once."""
        n = len(nlp_probs)
        if graph_scores is None:
            graph_scores = np.zeros(n)
        if meta_scores is None:
            meta_scores = np.zeros(n)
        if anomaly_scores is None:
            anomaly_scores = np.zeros(n)

        return [
            self.compute_risk_score(nlp_probs[i], graph_scores[i],
                                   meta_scores[i], anomaly_scores[i])
            for i in range(n)
        ]

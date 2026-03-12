"""
Explainable AI Module
======================
Implements SHAP and LIME explanations for fraud detection models.

Outputs:
- Important features
- Influential words
- Model reasoning

References:
- Novel contribution: integrated explainability for multi-modal fraud ensemble
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import lime
    import lime.lime_text
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False

logger = logging.getLogger(__name__)


class FraudExplainer:
    """
    Provides explanations for fraud detection predictions using SHAP and LIME.
    """

    def __init__(self):
        self.shap_explainer = None
        self.lime_text_explainer = None
        self.lime_tabular_explainer = None

    def setup_shap_for_tabular(self, model, X_train: np.ndarray,
                                feature_names: List[str] = None):
        """Initialize SHAP explainer for tabular/metadata models."""
        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available")
            return

        try:
            # Use TreeExplainer for tree-based models
            self.shap_explainer = shap.TreeExplainer(model)
            logger.info("SHAP TreeExplainer initialized")
        except Exception:
            try:
                # Fallback to KernelExplainer
                background = shap.sample(X_train, min(100, len(X_train)))
                self.shap_explainer = shap.KernelExplainer(
                    model.predict_proba, background
                )
                logger.info("SHAP KernelExplainer initialized")
            except Exception as e:
                logger.error(f"SHAP setup failed: {e}")

    def setup_lime_text(self, class_names: List[str] = None):
        """Initialize LIME text explainer."""
        if not LIME_AVAILABLE:
            return
        self.lime_text_explainer = lime.lime_text.LimeTextExplainer(
            class_names=class_names or ['Legitimate', 'Fraudulent']
        )
        logger.info("LIME text explainer initialized")

    def setup_lime_tabular(self, X_train: np.ndarray,
                           feature_names: List[str],
                           class_names: List[str] = None):
        """Initialize LIME tabular explainer."""
        if not LIME_AVAILABLE:
            return
        self.lime_tabular_explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train,
            feature_names=feature_names,
            class_names=class_names or ['Legitimate', 'Fraudulent'],
            mode='classification'
        )
        logger.info("LIME tabular explainer initialized")

    def explain_with_shap(self, X: np.ndarray,
                          feature_names: List[str] = None) -> Dict:
        """Generate SHAP explanations."""
        if self.shap_explainer is None:
            return {'error': 'SHAP explainer not initialized'}

        try:
            shap_values = self.shap_explainer.shap_values(X)

            # Handle different output formats
            if isinstance(shap_values, list):
                sv = shap_values[1]  # Class 1 (fraud) explanations
            else:
                sv = shap_values

            if feature_names is None:
                feature_names = [f'feature_{i}' for i in range(X.shape[1])]

            # Get feature importance
            if len(sv.shape) == 1:
                importance = dict(zip(feature_names, sv.tolist()))
            else:
                importance = dict(zip(feature_names,
                                     np.abs(sv).mean(axis=0).tolist()))

            # Sort by absolute importance
            sorted_importance = dict(
                sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True)
            )

            return {
                'shap_values': sv.tolist() if isinstance(sv, np.ndarray) else sv,
                'feature_importance': sorted_importance,
                'top_features': list(sorted_importance.keys())[:10],
                'base_value': float(self.shap_explainer.expected_value[1])
                    if isinstance(self.shap_explainer.expected_value, (list, np.ndarray))
                    else float(self.shap_explainer.expected_value)
            }
        except Exception as e:
            return {'error': str(e)}

    def explain_text_with_lime(self, text: str,
                               predict_fn, num_features: int = 10) -> Dict:
        """Generate LIME explanation for a text prediction."""
        if self.lime_text_explainer is None:
            return {'error': 'LIME text explainer not initialized'}

        try:
            exp = self.lime_text_explainer.explain_instance(
                text, predict_fn, num_features=num_features
            )

            return {
                'prediction_probabilities': exp.predict_proba.tolist(),
                'important_words': exp.as_list(),
                'top_positive_words': [(w, s) for w, s in exp.as_list() if s > 0],
                'top_negative_words': [(w, s) for w, s in exp.as_list() if s < 0],
            }
        except Exception as e:
            return {'error': str(e)}

    def explain_tabular_with_lime(self, instance: np.ndarray,
                                  predict_fn,
                                  num_features: int = 10) -> Dict:
        """Generate LIME explanation for tabular prediction."""
        if self.lime_tabular_explainer is None:
            return {'error': 'LIME tabular explainer not initialized'}

        try:
            exp = self.lime_tabular_explainer.explain_instance(
                instance, predict_fn, num_features=num_features
            )

            return {
                'feature_weights': exp.as_list(),
                'prediction': exp.predict_proba.tolist() if hasattr(exp, 'predict_proba') else None,
                'intercept': float(exp.intercept[1]) if hasattr(exp, 'intercept') else None,
            }
        except Exception as e:
            return {'error': str(e)}

    def generate_fraud_explanation(self, probability: float,
                                   top_features: List[Tuple[str, float]],
                                   risk_level: str) -> Dict:
        """
        Generate a human-readable fraud explanation.
        Example output format:
        Fraud Probability: 0.87
        Top Influencing Factors:
          - registration fee request
          - suspicious domain
          - urgency language
        """
        explanation = {
            'fraud_probability': round(probability, 4),
            'risk_level': risk_level,
            'top_influencing_factors': [],
            'narrative': ''
        }

        # Map feature names to human-readable descriptions
        feature_descriptions = {
            'suspicious_phrase_count': 'Contains suspicious phrases',
            'suspicious_phrase_score': 'High suspicious phrase density',
            'urgency_score': 'Uses urgency language',
            'urgency_keyword_count': 'Contains urgency keywords',
            'domain_mismatch': 'Domain mismatch detected',
            'sentiment_polarity': 'Unusual sentiment pattern',
            'capitalization_ratio': 'Excessive capitalization',
            'excess_punctuation': 'Excessive punctuation usage',
            'completeness_score': 'Incomplete posting information',
            'has_company_logo': 'Missing company logo',
            'has_company_profile': 'Missing company profile',
            'vocabulary_richness': 'Unusual vocabulary pattern',
            'readability_score': 'Abnormal readability level',
            'external_links_count': 'External links present',
        }

        for feature_name, importance in top_features[:5]:
            desc = feature_descriptions.get(feature_name, feature_name.replace('_', ' '))
            explanation['top_influencing_factors'].append({
                'factor': desc,
                'feature': feature_name,
                'importance': round(float(importance), 4)
            })

        # Build narrative
        if probability > 0.7:
            explanation['narrative'] = (
                f"This posting has a {probability:.0%} probability of being fraudulent. "
                f"Key warning signs include: "
                + ", ".join([f['factor'] for f in explanation['top_influencing_factors'][:3]])
                + ". Exercise extreme caution."
            )
        elif probability > 0.3:
            explanation['narrative'] = (
                f"This posting shows some suspicious characteristics ({probability:.0%} fraud probability). "
                f"Notable concerns: "
                + ", ".join([f['factor'] for f in explanation['top_influencing_factors'][:3]])
                + ". Verify before proceeding."
            )
        else:
            explanation['narrative'] = (
                f"This posting appears legitimate ({probability:.0%} fraud probability). "
                "Standard verification recommended."
            )

        return explanation

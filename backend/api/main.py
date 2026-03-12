"""
FastAPI Backend for Fraud Detection System
============================================
Endpoints:
  POST /analyze_job - Analyze a job posting for fraud
  POST /analyze_email - Analyze SMS/email for scam
  POST /risk_score - Get comprehensive risk score

Returns: fraud probability, risk score, explainability output
"""

import os
import sys
import json
import logging
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from feature_engineering.feature_extractor import FeatureEngineeringPipeline
from risk_engine.risk_scorer import FraudRiskScorer
from models.explainability import FraudExplainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI-Driven Fraud Detection System",
    description="Detects fraudulent job postings, recruitment scams, phishing emails, and impersonation attacks",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
feature_pipeline = FeatureEngineeringPipeline()
risk_scorer = FraudRiskScorer()
explainer = FraudExplainer()

# Try to load trained models
trained_model = None
trained_scaler = None
feature_names = []

try:
    import joblib
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    models_dir = os.path.join(base_dir, 'backend', 'models', 'saved')

    model_path = os.path.join(models_dir, 'job_fraud_model.joblib')
    scaler_path = os.path.join(models_dir, 'job_fraud_scaler.joblib')
    features_path = os.path.join(models_dir, 'job_feature_names.json')

    if os.path.exists(model_path):
        trained_model = joblib.load(model_path)
        trained_scaler = joblib.load(scaler_path)
        with open(features_path) as f:
            feature_names = json.load(f)
        logger.info("Trained model loaded successfully")
    else:
        logger.warning("No trained model found. Run training pipeline first.")
except Exception as e:
    logger.warning(f"Could not load model: {e}")


# Pydantic models
class JobPostingRequest(BaseModel):
    title: str = Field(..., description="Job title")
    company_profile: str = Field("", description="Company profile text")
    description: str = Field("", description="Job description")
    requirements: str = Field("", description="Job requirements")
    benefits: str = Field("", description="Job benefits")
    location: str = Field("", description="Job location")
    salary_range: str = Field("", description="Salary range")
    telecommuting: int = Field(0, description="Telecommuting flag")
    has_company_logo: int = Field(0, description="Has company logo")
    has_questions: int = Field(0, description="Has screening questions")
    employment_type: str = Field("", description="Employment type")
    required_experience: str = Field("", description="Required experience")
    required_education: str = Field("", description="Required education")


class EmailRequest(BaseModel):
    message: str = Field(..., description="Email or SMS message text")
    sender: str = Field("", description="Sender address")
    subject: str = Field("", description="Email subject")


class RiskScoreRequest(BaseModel):
    text: str = Field(..., description="Text to analyze")
    context: str = Field("job", description="Context: job, email, or url")


class FraudResponse(BaseModel):
    fraud_probability: float
    risk_score: float
    risk_level: str
    explanation: Dict
    features: Dict


@app.get("/")
async def root():
    return {
        "name": "AI-Driven Fraud Detection System",
        "version": "1.0.0",
        "endpoints": ["/analyze_job", "/analyze_email", "/risk_score"],
        "model_loaded": trained_model is not None
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": trained_model is not None}


@app.post("/analyze_job", response_model=FraudResponse)
async def analyze_job(request: JobPostingRequest):
    """Analyze a job posting for potential fraud."""
    try:
        # Combine text fields
        combined_text = f"{request.title} {request.company_profile} {request.description} {request.requirements} {request.benefits}"

        # Extract features
        text_features = feature_pipeline.extract_text_features(combined_text)

        # Add metadata features
        meta_features = {
            'company_profile_length': len(request.company_profile),
            'has_company_profile': 1 if len(request.company_profile) > 10 else 0,
            'description_length': len(request.description),
            'has_description': 1 if len(request.description) > 10 else 0,
            'requirements_length': len(request.requirements),
            'has_requirements': 1 if len(request.requirements) > 10 else 0,
            'benefits_length': len(request.benefits),
            'has_benefits': 1 if len(request.benefits) > 10 else 0,
            'telecommuting': request.telecommuting,
            'has_company_logo': request.has_company_logo,
            'has_questions': request.has_questions,
            'has_salary': 1 if request.salary_range else 0,
            'has_location': 1 if request.location else 0,
            'has_employment_type': 1 if request.employment_type else 0,
            'domain_mismatch': 0,
            'completeness_score': 0.5,
        }

        all_features = {**text_features, **meta_features}

        # Predict with model if available
        if trained_model and trained_scaler and feature_names:
            X = np.array([[all_features.get(f, 0) for f in feature_names]])
            X_scaled = trained_scaler.transform(X)
            fraud_prob = float(trained_model.predict_proba(X_scaled)[0][1])
        else:
            # Heuristic fallback
            fraud_prob = _heuristic_fraud_score(all_features)

        # Risk assessment
        risk = risk_scorer.compute_risk_score(
            nlp_probability=fraud_prob,
            metadata_risk=1 - all_features.get('completeness_score', 0.5)
        )

        # Explanation
        top_features = sorted(all_features.items(),
                            key=lambda x: abs(x[1]) if isinstance(x[1], (int, float)) else 0,
                            reverse=True)[:10]
        explanation = explainer.generate_fraud_explanation(
            fraud_prob, top_features, risk.risk_level
        )

        return FraudResponse(
            fraud_probability=round(fraud_prob, 4),
            risk_score=risk.overall_score,
            risk_level=risk.risk_level,
            explanation=explanation,
            features=all_features
        )

    except Exception as e:
        logger.error(f"Error analyzing job: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze_email", response_model=FraudResponse)
async def analyze_email(request: EmailRequest):
    """Analyze an email/SMS for potential scam."""
    try:
        text = f"{request.subject} {request.message}" if request.subject else request.message
        text_features = feature_pipeline.extract_text_features(text)

        # Compute fraud probability
        fraud_prob = _heuristic_fraud_score(text_features)

        risk = risk_scorer.compute_risk_score(nlp_probability=fraud_prob)

        top_features = sorted(text_features.items(),
                            key=lambda x: abs(x[1]) if isinstance(x[1], (int, float)) else 0,
                            reverse=True)[:10]
        explanation = explainer.generate_fraud_explanation(
            fraud_prob, top_features, risk.risk_level
        )

        return FraudResponse(
            fraud_probability=round(fraud_prob, 4),
            risk_score=risk.overall_score,
            risk_level=risk.risk_level,
            explanation=explanation,
            features=text_features
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/risk_score")
async def risk_score(request: RiskScoreRequest):
    """Get comprehensive risk score for any text."""
    try:
        text_features = feature_pipeline.extract_text_features(request.text)
        fraud_prob = _heuristic_fraud_score(text_features)

        risk = risk_scorer.compute_risk_score(nlp_probability=fraud_prob)

        return {
            "overall_score": risk.overall_score,
            "risk_level": risk.risk_level,
            "nlp_score": risk.nlp_score,
            "graph_score": risk.graph_score,
            "metadata_score": risk.metadata_score,
            "contributing_factors": risk.contributing_factors,
            "explanation": risk.explanation
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def get_metrics():
    """Get stored model metrics."""
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        metrics_path = os.path.join(base_dir, 'metrics', 'all_metrics.json')
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                return json.load(f)
        return {"message": "No metrics available. Run training pipeline first."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _heuristic_fraud_score(features: Dict) -> float:
    """
    Heuristic fraud score based on feature values.
    Used when trained model is not available.
    """
    score = 0.1  # Base probability

    # Suspicious phrases
    score += min(features.get('suspicious_phrase_count', 0) * 0.08, 0.3)
    score += features.get('suspicious_phrase_score', 0) * 2

    # Urgency signals
    score += min(features.get('urgency_keyword_count', 0) * 0.05, 0.2)

    # Capitalization abuse
    cap_ratio = features.get('capitalization_ratio', 0)
    if cap_ratio > 0.3:
        score += 0.1

    # Excess punctuation
    score += features.get('excess_punctuation', 0) * 0.05

    # Extreme sentiment
    if abs(features.get('sentiment_polarity', 0)) > 0.5:
        score += 0.05

    return min(max(score, 0.0), 1.0)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

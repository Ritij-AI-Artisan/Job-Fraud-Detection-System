"""
Advanced Feature Engineering Module
=====================================
Extracts linguistic, stylometric, structural, and metadata features
for fraud detection.

References:
- "Fake Job Post Prediction Using Data Mining" - feature categories for job fraud
- "Understanding phishers' strategies of mimicking URLs" - URL structural features
- "Bridging the Gap in Phishing Detection" - metadata and content-based features
"""

import re
import math
import logging
from typing import Dict, List, Optional
from collections import Counter

import pandas as pd
import numpy as np

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

try:
    import textstat
    TEXTSTAT_AVAILABLE = True
except ImportError:
    TEXTSTAT_AVAILABLE = False

logger = logging.getLogger(__name__)

# Suspicious patterns identified from "Fake Job Post Prediction" paper
URGENCY_KEYWORDS = [
    'urgent', 'immediately', 'asap', 'hurry', 'limited time',
    'act now', 'don\'t miss', 'deadline', 'expire', 'last chance',
    'apply now', 'instant', 'right away', 'rush'
]

SUSPICIOUS_PHRASES = [
    'wire transfer', 'money order', 'western union', 'registration fee',
    'processing fee', 'advance payment', 'bank account', 'credit card',
    'social security', 'personal information', 'guaranteed income',
    'work from home', 'no experience needed', 'earn money fast',
    'unlimited earning', 'be your own boss', 'financial freedom',
    'congratulations', 'you have been selected', 'click here',
    'verify your account', 'update your information', 'free gift',
    'winner', 'lottery', 'investment opportunity'
]


class LinguisticFeatureExtractor:
    """
    Extracts linguistic features: sentiment, urgency, suspicious phrases,
    emotion polarity.
    Reference: "Fake Job Post Prediction Using Data Mining" - Section on text features.
    """

    def extract(self, text: str) -> Dict[str, float]:
        if not isinstance(text, str) or not text.strip():
            return self._empty_features()

        features = {}
        text_lower = text.lower()

        # Sentiment analysis
        if TEXTBLOB_AVAILABLE:
            blob = TextBlob(text)
            features['sentiment_polarity'] = blob.sentiment.polarity
            features['sentiment_subjectivity'] = blob.sentiment.subjectivity
        else:
            features['sentiment_polarity'] = 0.0
            features['sentiment_subjectivity'] = 0.0

        # Urgency score
        urgency_count = sum(1 for kw in URGENCY_KEYWORDS if kw in text_lower)
        features['urgency_score'] = urgency_count / max(len(text.split()), 1)
        features['urgency_keyword_count'] = urgency_count

        # Suspicious phrase score
        suspicious_count = sum(1 for ph in SUSPICIOUS_PHRASES if ph in text_lower)
        features['suspicious_phrase_count'] = suspicious_count
        features['suspicious_phrase_score'] = suspicious_count / max(len(text.split()), 1)

        # Emotion polarity (enhanced sentiment)
        features['emotion_intensity'] = abs(features['sentiment_polarity'])

        return features

    def _empty_features(self) -> Dict[str, float]:
        return {
            'sentiment_polarity': 0.0, 'sentiment_subjectivity': 0.0,
            'urgency_score': 0.0, 'urgency_keyword_count': 0,
            'suspicious_phrase_count': 0, 'suspicious_phrase_score': 0.0,
            'emotion_intensity': 0.0
        }


class StylometricFeatureExtractor:
    """
    Extracts stylometric features: sentence length, punctuation entropy,
    vocabulary richness, type-token ratio, readability.
    Novel contribution: combining stylometric anomaly detection with fraud signals.
    """

    def extract(self, text: str) -> Dict[str, float]:
        if not isinstance(text, str) or not text.strip():
            return self._empty_features()

        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        features = {}

        # Average sentence length
        if sentences:
            sent_lengths = [len(s.split()) for s in sentences]
            features['avg_sentence_length'] = np.mean(sent_lengths)
            features['std_sentence_length'] = np.std(sent_lengths) if len(sent_lengths) > 1 else 0
        else:
            features['avg_sentence_length'] = 0.0
            features['std_sentence_length'] = 0.0

        # Punctuation entropy
        punct_chars = re.findall(r'[^\w\s]', text)
        if punct_chars:
            punct_counts = Counter(punct_chars)
            total = sum(punct_counts.values())
            probs = [c / total for c in punct_counts.values()]
            features['punctuation_entropy'] = -sum(p * math.log2(p) for p in probs if p > 0)
        else:
            features['punctuation_entropy'] = 0.0

        # Vocabulary richness (hapax legomena ratio)
        word_counts = Counter(w.lower() for w in words)
        hapax = sum(1 for w, c in word_counts.items() if c == 1)
        features['vocabulary_richness'] = hapax / max(len(words), 1)

        # Type-Token Ratio
        unique_words = len(set(w.lower() for w in words))
        features['type_token_ratio'] = unique_words / max(len(words), 1)

        # Readability score
        if TEXTSTAT_AVAILABLE and len(text) > 10:
            try:
                features['readability_score'] = textstat.flesch_reading_ease(text)
                features['grade_level'] = textstat.flesch_kincaid_grade(text)
            except Exception:
                features['readability_score'] = 0.0
                features['grade_level'] = 0.0
        else:
            features['readability_score'] = 0.0
            features['grade_level'] = 0.0

        # Word length distribution
        if words:
            word_lens = [len(w) for w in words]
            features['avg_word_length'] = np.mean(word_lens)
            features['max_word_length'] = max(word_lens)
        else:
            features['avg_word_length'] = 0.0
            features['max_word_length'] = 0

        return features

    def _empty_features(self) -> Dict[str, float]:
        return {
            'avg_sentence_length': 0.0, 'std_sentence_length': 0.0,
            'punctuation_entropy': 0.0, 'vocabulary_richness': 0.0,
            'type_token_ratio': 0.0, 'readability_score': 0.0,
            'grade_level': 0.0, 'avg_word_length': 0.0, 'max_word_length': 0
        }


class StructuralFeatureExtractor:
    """
    Extracts structural features from text: links, capitalization, punctuation patterns.
    Reference: "Understanding phishers' strategies" - structural cues in phishing.
    """

    def extract(self, text: str) -> Dict[str, float]:
        if not isinstance(text, str) or not text.strip():
            return self._empty_features()

        features = {}

        # External links count
        urls = re.findall(r'http[s]?://\S+|www\.\S+', text)
        features['external_links_count'] = len(urls)

        # Email addresses count
        emails = re.findall(r'\S+@\S+\.\S+', text)
        features['email_count'] = len(emails)

        # Capitalization ratio
        alpha_chars = [c for c in text if c.isalpha()]
        if alpha_chars:
            upper = sum(1 for c in alpha_chars if c.isupper())
            features['capitalization_ratio'] = upper / len(alpha_chars)
        else:
            features['capitalization_ratio'] = 0.0

        # Excess punctuation detection
        exclamation = text.count('!')
        question = text.count('?')
        features['exclamation_ratio'] = exclamation / max(len(text), 1)
        features['question_ratio'] = question / max(len(text), 1)
        features['excess_punctuation'] = 1 if (exclamation > 3 or question > 3) else 0

        # ALL CAPS words ratio
        words = text.split()
        if words:
            all_caps = sum(1 for w in words if w.isupper() and len(w) > 1)
            features['all_caps_ratio'] = all_caps / len(words)
        else:
            features['all_caps_ratio'] = 0.0

        # Text length features
        features['char_count'] = len(text)
        features['word_count'] = len(words)

        return features

    def _empty_features(self) -> Dict[str, float]:
        return {
            'external_links_count': 0, 'email_count': 0,
            'capitalization_ratio': 0.0, 'exclamation_ratio': 0.0,
            'question_ratio': 0.0, 'excess_punctuation': 0,
            'all_caps_ratio': 0.0, 'char_count': 0, 'word_count': 0
        }


class MetadataFeatureExtractor:
    """
    Extracts metadata features specific to job postings.
    Reference: "Fake Job Post Prediction Using Data Mining" - metadata signals.
    """

    SUSPICIOUS_DOMAINS = [
        'gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com',
        'aol.com', 'mail.com', 'yandex.com', 'protonmail.com'
    ]

    def extract_job_features(self, row: pd.Series) -> Dict[str, float]:
        """Extract metadata features from a job posting row."""
        features = {}

        # Company profile length
        cp = str(row.get('company_profile', ''))
        features['company_profile_length'] = len(cp)
        features['has_company_profile'] = 1 if len(cp) > 10 else 0

        # Job description length
        desc = str(row.get('description', ''))
        features['description_length'] = len(desc)
        features['has_description'] = 1 if len(desc) > 10 else 0

        # Requirements length
        req = str(row.get('requirements', ''))
        features['requirements_length'] = len(req)
        features['has_requirements'] = 1 if len(req) > 10 else 0

        # Benefits
        ben = str(row.get('benefits', ''))
        features['benefits_length'] = len(ben)
        features['has_benefits'] = 1 if len(ben) > 10 else 0

        # Binary features from dataset
        features['telecommuting'] = int(row.get('telecommuting', 0))
        features['has_company_logo'] = int(row.get('has_company_logo', 0))
        features['has_questions'] = int(row.get('has_questions', 0))

        # Salary range
        salary = str(row.get('salary_range', ''))
        features['has_salary'] = 1 if salary and salary != 'nan' else 0

        # Location
        loc = str(row.get('location', ''))
        features['has_location'] = 1 if loc and loc != 'nan' else 0

        # Employment type
        emp_type = str(row.get('employment_type', ''))
        features['has_employment_type'] = 1 if emp_type and emp_type != 'nan' else 0

        # Domain mismatch indicator (check for free email domains in company profile)
        features['domain_mismatch'] = 0
        for domain in self.SUSPICIOUS_DOMAINS:
            if domain in cp.lower():
                features['domain_mismatch'] = 1
                break

        # Completeness score
        field_count = sum([
            features['has_company_profile'], features['has_description'],
            features['has_requirements'], features['has_benefits'],
            features['has_salary'], features['has_location'],
            features['has_company_logo'], features['has_questions']
        ])
        features['completeness_score'] = field_count / 8.0

        return features


class FeatureEngineeringPipeline:
    """
    Master feature engineering pipeline combining all extractors.
    Produces a unified feature matrix for model training.
    """

    def __init__(self):
        self.linguistic = LinguisticFeatureExtractor()
        self.stylometric = StylometricFeatureExtractor()
        self.structural = StructuralFeatureExtractor()
        self.metadata = MetadataFeatureExtractor()

    def extract_text_features(self, text: str) -> Dict[str, float]:
        """Extract all text-based features from a single text."""
        features = {}
        features.update(self.linguistic.extract(text))
        features.update(self.stylometric.extract(text))
        features.update(self.structural.extract(text))
        return features

    def extract_job_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract all features for the fake job postings dataset.
        Returns DataFrame with feature columns appended.
        """
        logger.info("Extracting features for job postings dataset...")

        # Combine text fields
        text_cols = ['title', 'company_profile', 'description', 'requirements', 'benefits']
        df['combined_text'] = df[text_cols].fillna('').agg(' '.join, axis=1)

        # Text features from combined text
        text_features = df['combined_text'].apply(self.extract_text_features)
        text_feat_df = pd.DataFrame(text_features.tolist(), index=df.index)

        # Metadata features
        meta_features = df.apply(self.metadata.extract_job_features, axis=1)
        meta_feat_df = pd.DataFrame(meta_features.tolist(), index=df.index)

        # Combine
        result = pd.concat([df, text_feat_df, meta_feat_df], axis=1)
        logger.info(f"Extracted {len(text_feat_df.columns) + len(meta_feat_df.columns)} features")
        return result

    def extract_sms_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract text features for SMS spam dataset."""
        logger.info("Extracting features for SMS spam dataset...")
        text_features = df['message'].apply(self.extract_text_features)
        text_feat_df = pd.DataFrame(text_features.tolist(), index=df.index)
        result = pd.concat([df, text_feat_df], axis=1)
        return result

    def get_feature_names(self, feature_type: str = 'all') -> List[str]:
        """Get list of feature names by type."""
        sample = "Sample text for feature extraction."
        features = self.extract_text_features(sample)
        return list(features.keys())


if __name__ == "__main__":
    pipeline = FeatureEngineeringPipeline()
    test_text = "URGENT! Apply now for this amazing work from home opportunity. No experience needed. Send registration fee to proceed."
    features = pipeline.extract_text_features(test_text)
    for name, value in sorted(features.items()):
        print(f"  {name}: {value}")

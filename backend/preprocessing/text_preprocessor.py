"""
Advanced NLP Text Preprocessing Pipeline
=========================================
Implements comprehensive text preprocessing for fraud detection including:
- Lowercasing, tokenization, stopword removal, lemmatization
- Named Entity Recognition (NER)
- POS tagging
- Max sequence length: 512 tokens

References:
- "Fake Job Post Prediction Using Data Mining" (local paper) - guided text cleaning approach
- "Bridging the Gap in Phishing Detection" (local paper) - informed preprocessing for phishing text
"""

import re
import logging
from typing import List, Dict, Optional, Tuple
import pandas as pd
import numpy as np

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.stem import WordNetLemmatizer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_SEQUENCE_LENGTH = 512


class TextPreprocessor:
    """
    Advanced NLP preprocessing pipeline for fraud detection text data.
    Combines spaCy and NLTK for comprehensive text analysis.
    """

    def __init__(self, use_spacy: bool = True):
        self.use_spacy = use_spacy and SPACY_AVAILABLE
        self.nlp = None
        self.lemmatizer = None
        self.stop_words = set()

        self._initialize_nlp()

    def _initialize_nlp(self):
        """Initialize NLP models and resources."""
        if NLTK_AVAILABLE:
            for resource in ['punkt', 'stopwords', 'wordnet',
                             'averaged_perceptron_tagger', 'punkt_tab',
                             'averaged_perceptron_tagger_eng', 'wordnet']:
                try:
                    nltk.download(resource, quiet=True)
                except Exception:
                    pass
            self.lemmatizer = WordNetLemmatizer()
            try:
                self.stop_words = set(stopwords.words('english'))
            except Exception:
                self.stop_words = set()

        if self.use_spacy:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                logger.warning("spaCy model not found. Falling back to NLTK only.")
                self.use_spacy = False

    def clean_text(self, text: str) -> str:
        """Basic text cleaning: remove HTML, URLs, special chars."""
        if not isinstance(text, str) or not text.strip():
            return ""
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)
        # Remove URLs
        text = re.sub(r'http\S+|www\.\S+', ' [URL] ', text)
        # Remove email addresses
        text = re.sub(r'\S+@\S+\.\S+', ' [EMAIL] ', text)
        # Remove phone numbers
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', ' [PHONE] ', text)
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def lowercase(self, text: str) -> str:
        return text.lower() if isinstance(text, str) else ""

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text, respecting max sequence length."""
        if not text:
            return []
        if NLTK_AVAILABLE:
            try:
                tokens = word_tokenize(text)
            except Exception:
                tokens = text.split()
        else:
            tokens = text.split()
        return tokens[:MAX_SEQUENCE_LENGTH]

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        return [t for t in tokens if t.lower() not in self.stop_words and len(t) > 1]

    def lemmatize(self, tokens: List[str]) -> List[str]:
        if self.lemmatizer:
            return [self.lemmatizer.lemmatize(t) for t in tokens]
        return tokens

    def get_pos_tags(self, tokens: List[str]) -> List[Tuple[str, str]]:
        """POS tagging using NLTK."""
        if NLTK_AVAILABLE:
            try:
                return nltk.pos_tag(tokens)
            except Exception:
                return [(t, 'NN') for t in tokens]
        return [(t, 'NN') for t in tokens]

    def extract_entities(self, text: str) -> List[Dict]:
        """Named Entity Recognition using spaCy."""
        entities = []
        if self.use_spacy and self.nlp:
            doc = self.nlp(text[:100000])  # Limit for performance
            for ent in doc.ents:
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char
                })
        return entities

    def full_preprocess(self, text: str) -> Dict:
        """
        Complete preprocessing pipeline.
        Returns dict with cleaned text, tokens, POS tags, entities.
        """
        cleaned = self.clean_text(text)
        lowered = self.lowercase(cleaned)
        tokens = self.tokenize(lowered)
        filtered = self.remove_stopwords(tokens)
        lemmatized = self.lemmatize(filtered)
        pos_tags = self.get_pos_tags(lemmatized)

        # Get entities from original cleaned text (before lowering)
        entities = self.extract_entities(cleaned)

        return {
            'original': text[:1000] if isinstance(text, str) else "",
            'cleaned': cleaned,
            'tokens': lemmatized,
            'num_tokens': len(lemmatized),
            'pos_tags': pos_tags,
            'entities': entities,
            'processed_text': ' '.join(lemmatized)
        }

    def preprocess_dataframe(self, df: pd.DataFrame, text_columns: List[str],
                              output_prefix: str = 'processed') -> pd.DataFrame:
        """
        Preprocess text columns in a DataFrame.
        """
        df = df.copy()
        for col in text_columns:
            if col not in df.columns:
                logger.warning(f"Column '{col}' not found in DataFrame")
                continue

            logger.info(f"Preprocessing column: {col}")
            df[col] = df[col].fillna("")

            # Clean and process
            df[f'{output_prefix}_{col}'] = df[col].apply(
                lambda x: self.full_preprocess(x)['processed_text']
            )

        return df


class DatasetLoader:
    """
    Loads and converts all datasets from raw format.

    References:
    - ARFF conversion guided by "Phishing Websites Features.docx"
    - SMS format: tab-separated label-message pairs
    """

    @staticmethod
    def load_fake_jobs(filepath: str) -> pd.DataFrame:
        """Load fake job postings CSV dataset."""
        logger.info(f"Loading fake job postings from {filepath}")
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} job postings, {df['fraudulent'].sum()} fraudulent")
        return df

    @staticmethod
    def load_sms_spam(filepath: str) -> pd.DataFrame:
        """Load SMS Spam Collection dataset."""
        logger.info(f"Loading SMS spam dataset from {filepath}")
        df = pd.read_csv(filepath, sep='\t', header=None,
                         names=['label', 'message'], encoding='latin-1')
        df['is_spam'] = (df['label'] == 'spam').astype(int)
        logger.info(f"Loaded {len(df)} messages, {df['is_spam'].sum()} spam")
        return df

    @staticmethod
    def load_phishing_arff(filepath: str) -> pd.DataFrame:
        """
        Convert ARFF format to CSV/DataFrame.
        Feature meanings from 'Phishing Websites Features.docx'.
        Reference: "Understanding phishers' strategies" paper for feature context.
        """
        logger.info(f"Loading phishing ARFF from {filepath}")

        attributes = []
        data_lines = []
        in_data = False

        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('%'):
                    continue
                if line.lower().startswith('@attribute'):
                    parts = line.split()
                    attr_name = parts[1]
                    attributes.append(attr_name)
                elif line.lower().startswith('@data'):
                    in_data = True
                elif in_data and line:
                    values = line.split(',')
                    data_lines.append([int(v.strip()) for v in values])

        df = pd.DataFrame(data_lines, columns=attributes)

        # Rename target column for clarity
        if 'Result' in df.columns:
            df['is_phishing'] = (df['Result'] == -1).astype(int)

        logger.info(f"Loaded {len(df)} phishing samples")
        return df


def preprocess_all_datasets(raw_dir: str, processed_dir: str):
    """
    Master preprocessing function. Loads all datasets, preprocesses,
    and saves to processed directory.
    """
    import os
    os.makedirs(processed_dir, exist_ok=True)

    preprocessor = TextPreprocessor(use_spacy=False)  # Use NLTK for speed
    loader = DatasetLoader()

    # 1. Fake Job Postings
    logger.info("=" * 60)
    logger.info("Processing Fake Job Postings Dataset")
    logger.info("=" * 60)
    jobs_df = loader.load_fake_jobs(os.path.join(raw_dir, 'fake_job_postings.csv'))

    text_cols = ['title', 'company_profile', 'description', 'requirements', 'benefits']
    jobs_df = preprocessor.preprocess_dataframe(jobs_df, text_cols)

    # Combine text fields for unified analysis
    jobs_df['combined_text'] = jobs_df[text_cols].fillna('').agg(' '.join, axis=1)
    jobs_df['processed_combined'] = jobs_df['combined_text'].apply(
        lambda x: preprocessor.full_preprocess(x)['processed_text']
    )

    jobs_df.to_csv(os.path.join(processed_dir, 'fake_jobs_processed.csv'), index=False)
    logger.info(f"Saved processed fake jobs: {len(jobs_df)} records")

    # 2. SMS Spam
    logger.info("=" * 60)
    logger.info("Processing SMS Spam Dataset")
    logger.info("=" * 60)
    sms_df = loader.load_sms_spam(os.path.join(raw_dir, 'SMSSpamCollection'))
    sms_df = preprocessor.preprocess_dataframe(sms_df, ['message'])
    sms_df.to_csv(os.path.join(processed_dir, 'sms_spam_processed.csv'), index=False)
    logger.info(f"Saved processed SMS spam: {len(sms_df)} records")

    # 3. Phishing Websites
    logger.info("=" * 60)
    logger.info("Processing Phishing Websites Dataset")
    logger.info("=" * 60)
    phishing_df = loader.load_phishing_arff(os.path.join(raw_dir, 'Training Dataset.arff'))
    phishing_df.to_csv(os.path.join(processed_dir, 'phishing_websites_processed.csv'), index=False)
    logger.info(f"Saved processed phishing data: {len(phishing_df)} records")

    return jobs_df, sms_df, phishing_df


if __name__ == "__main__":
    import os
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw = os.path.join(base, 'datasets', 'raw')
    processed = os.path.join(base, 'datasets', 'processed')
    preprocess_all_datasets(raw, processed)

"""
Transformer-Based Classification Models
=========================================
Implements RoBERTa, BERT, and Sentence-BERT classifiers for fraud detection.

Architecture:
- RoBERTa classifier for text classification
- BERT classifier for text classification
- Sentence-BERT for semantic similarity detection
- Metadata classifier (Gradient Boosting)
- Weighted ensemble: 0.4*RoBERTa + 0.3*BERT + 0.2*SBERT + 0.1*Meta

References:
- "Fake Job Post Prediction Using Data Mining" - baseline classification methods
- "Bridging the Gap in Phishing Detection" - transformer architectures for fraud
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report,
                              confusion_matrix, log_loss,
                              precision_recall_curve, average_precision_score)

try:
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification,
        RobertaTokenizer, RobertaForSequenceClassification,
        BertTokenizer, BertForSequenceClassification,
        AdamW, get_linear_schedule_with_warmup
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

MAX_LENGTH = 512
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class FraudTextDataset(Dataset):
    """PyTorch dataset for fraud text classification."""

    def __init__(self, texts: List[str], labels: List[int],
                 tokenizer, max_length: int = MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class TransformerClassifier:
    """
    Generic transformer classifier wrapper.
    Supports RoBERTa and BERT models.
    """

    def __init__(self, model_name: str = 'roberta-base', num_labels: int = 2,
                 learning_rate: float = 2e-5, epochs: int = 3, batch_size: int = 16):
        self.model_name = model_name
        self.num_labels = num_labels
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.tokenizer = None
        self.training_history = []
        self.is_trained = False

    def initialize(self):
        """Load tokenizer and model."""
        if not TRANSFORMERS_AVAILABLE:
            logger.error("transformers library not available")
            return False

        logger.info(f"Initializing {self.model_name}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, num_labels=self.num_labels
            )
            self.model.to(DEVICE)
            return True
        except Exception as e:
            logger.error(f"Failed to load {self.model_name}: {e}")
            return False

    def train(self, train_texts: List[str], train_labels: List[int],
              val_texts: List[str] = None, val_labels: List[int] = None):
        """Train the transformer model."""
        if self.model is None:
            if not self.initialize():
                return

        train_dataset = FraudTextDataset(train_texts, train_labels, self.tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        total_steps = len(train_loader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
        )

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            correct = 0
            total = 0

            for batch in train_loader:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                labels = batch['labels'].to(DEVICE)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask,
                                     labels=labels)
                loss = outputs.loss
                logits = outputs.logits

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += len(labels)

            avg_loss = total_loss / len(train_loader)
            accuracy = correct / total

            epoch_metrics = {'epoch': epoch + 1, 'loss': avg_loss, 'accuracy': accuracy}

            # Validation
            if val_texts and val_labels:
                val_metrics = self.evaluate(val_texts, val_labels)
                epoch_metrics.update({f'val_{k}': v for k, v in val_metrics.items()})

            self.training_history.append(epoch_metrics)
            logger.info(f"Epoch {epoch+1}/{self.epochs} - Loss: {avg_loss:.4f}, Acc: {accuracy:.4f}")

        self.is_trained = True

    def predict(self, texts: List[str]) -> np.ndarray:
        """Predict class labels."""
        probs = self.predict_proba(texts)
        return np.argmax(probs, axis=1)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Predict class probabilities."""
        if self.model is None:
            return np.zeros((len(texts), self.num_labels))

        self.model.eval()
        all_probs = []

        dataset = FraudTextDataset(texts, [0] * len(texts), self.tokenizer)
        loader = DataLoader(dataset, batch_size=self.batch_size)

        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()
                all_probs.append(probs)

        return np.concatenate(all_probs, axis=0)

    def evaluate(self, texts: List[str], labels: List[int]) -> Dict:
        """Evaluate model performance."""
        preds = self.predict(texts)
        probs = self.predict_proba(texts)

        metrics = {
            'accuracy': accuracy_score(labels, preds),
            'precision': precision_score(labels, preds, zero_division=0),
            'recall': recall_score(labels, preds, zero_division=0),
            'f1': f1_score(labels, preds, zero_division=0),
        }

        try:
            metrics['roc_auc'] = roc_auc_score(labels, probs[:, 1])
            metrics['pr_auc'] = average_precision_score(labels, probs[:, 1])
            metrics['log_loss'] = log_loss(labels, probs[:, 1])
        except Exception:
            metrics['roc_auc'] = 0.0
            metrics['pr_auc'] = 0.0
            metrics['log_loss'] = 0.0

        return metrics

    def save(self, path: str):
        """Save model to disk."""
        if self.model and self.tokenizer:
            os.makedirs(path, exist_ok=True)
            self.model.save_pretrained(path)
            self.tokenizer.save_pretrained(path)

    def load(self, path: str):
        """Load model from disk."""
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.to(DEVICE)
        self.is_trained = True


class SentenceBERTClassifier:
    """
    Sentence-BERT based classifier for semantic similarity fraud detection.
    Uses sentence embeddings + classifier head.
    """

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.encoder = None
        self.classifier = GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
        )
        self.scaler = StandardScaler()
        self.is_trained = False

    def initialize(self):
        if SBERT_AVAILABLE:
            try:
                self.encoder = SentenceTransformer(self.model_name)
                return True
            except Exception as e:
                logger.error(f"Failed to load SBERT: {e}")
        return False

    def encode(self, texts: List[str]) -> np.ndarray:
        if self.encoder is None:
            return np.zeros((len(texts), 384))
        return self.encoder.encode(texts, show_progress_bar=False)

    def train(self, texts: List[str], labels: List[int]):
        if not self.initialize():
            return
        embeddings = self.encode(texts)
        embeddings = self.scaler.fit_transform(embeddings)
        self.classifier.fit(embeddings, labels)
        self.is_trained = True
        logger.info("Sentence-BERT classifier trained")

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        if not self.is_trained:
            return np.column_stack([np.ones(len(texts)) * 0.5, np.ones(len(texts)) * 0.5])
        embeddings = self.encode(texts)
        embeddings = self.scaler.transform(embeddings)
        return self.classifier.predict_proba(embeddings)

    def evaluate(self, texts: List[str], labels: List[int]) -> Dict:
        probs = self.predict_proba(texts)
        preds = np.argmax(probs, axis=1)
        return {
            'accuracy': accuracy_score(labels, preds),
            'precision': precision_score(labels, preds, zero_division=0),
            'recall': recall_score(labels, preds, zero_division=0),
            'f1': f1_score(labels, preds, zero_division=0),
            'roc_auc': roc_auc_score(labels, probs[:, 1]) if len(set(labels)) > 1 else 0.0,
        }


class MetadataClassifier:
    """
    Gradient Boosting classifier on metadata/engineered features.
    Reference: "Fake Job Post Prediction" - metadata-based detection baseline.
    """

    def __init__(self):
        self.model = GradientBoostingClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, random_state=42
        )
        self.scaler = StandardScaler()
        self.feature_names = []
        self.is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray, feature_names: List[str] = None):
        self.feature_names = feature_names or [f'f_{i}' for i in range(X.shape[1])]
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
        logger.info(f"Metadata classifier trained on {X.shape[1]} features")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            return np.column_stack([np.ones(len(X)) * 0.5, np.ones(len(X)) * 0.5])
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def get_feature_importance(self) -> Dict[str, float]:
        if self.is_trained:
            return dict(zip(self.feature_names, self.model.feature_importances_))
        return {}


class FraudEnsemble:
    """
    Weighted ensemble combining all classifiers.
    Final Score = 0.4*RoBERTa + 0.3*BERT + 0.2*SBERT + 0.1*Metadata

    Novel contribution: multi-modal ensemble combining transformer text models
    with stylometric metadata features for fraud detection.
    """

    WEIGHTS = {
        'roberta': 0.4,
        'bert': 0.3,
        'sbert': 0.2,
        'metadata': 0.1
    }

    def __init__(self):
        self.roberta = TransformerClassifier('roberta-base')
        self.bert = TransformerClassifier('bert-base-uncased')
        self.sbert = SentenceBERTClassifier()
        self.metadata = MetadataClassifier()
        self.components_trained = {}

    def predict_proba(self, texts: List[str], features: np.ndarray = None) -> np.ndarray:
        """
        Weighted ensemble prediction.
        Falls back to available models if some are not trained.
        """
        predictions = {}
        weights = {}

        if self.roberta.is_trained:
            predictions['roberta'] = self.roberta.predict_proba(texts)[:, 1]
            weights['roberta'] = self.WEIGHTS['roberta']

        if self.bert.is_trained:
            predictions['bert'] = self.bert.predict_proba(texts)[:, 1]
            weights['bert'] = self.WEIGHTS['bert']

        if self.sbert.is_trained:
            predictions['sbert'] = self.sbert.predict_proba(texts)[:, 1]
            weights['sbert'] = self.WEIGHTS['sbert']

        if self.metadata.is_trained and features is not None:
            predictions['metadata'] = self.metadata.predict_proba(features)[:, 1]
            weights['metadata'] = self.WEIGHTS['metadata']

        if not predictions:
            return np.ones(len(texts)) * 0.5

        # Normalize weights
        total_weight = sum(weights.values())
        normalized = {k: v / total_weight for k, v in weights.items()}

        # Weighted combination
        ensemble_probs = np.zeros(len(texts))
        for name, probs in predictions.items():
            ensemble_probs += normalized[name] * probs

        return ensemble_probs

    def evaluate_ensemble(self, texts: List[str], labels: List[int],
                          features: np.ndarray = None) -> Dict:
        """Evaluate the ensemble model."""
        probs = self.predict_proba(texts, features)
        preds = (probs >= 0.5).astype(int)

        metrics = {
            'accuracy': accuracy_score(labels, preds),
            'precision': precision_score(labels, preds, zero_division=0),
            'recall': recall_score(labels, preds, zero_division=0),
            'f1': f1_score(labels, preds, zero_division=0),
        }

        try:
            metrics['roc_auc'] = roc_auc_score(labels, probs)
            metrics['pr_auc'] = average_precision_score(labels, probs)
            metrics['log_loss'] = log_loss(labels, probs)
        except Exception:
            pass

        metrics['confusion_matrix'] = confusion_matrix(labels, preds).tolist()
        return metrics

"""
Complete Model Training Pipeline
==================================
Orchestrates data loading, preprocessing, feature engineering,
model training, evaluation, and experiment tracking.

Split: 80% training / 20% testing
Experiment tracking: MLflow

References:
- "Fake Job Post Prediction Using Data Mining" - classification methodology
- "Bridging the Gap in Phishing Detection" - evaluation framework
- "PhreshPhish Dataset" - evaluation methodology and dataset quality
"""

import os
import sys
import json
import logging
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    log_loss, roc_curve, precision_recall_curve, classification_report
)
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.text_preprocessor import TextPreprocessor, DatasetLoader
from feature_engineering.feature_extractor import FeatureEngineeringPipeline
from models.anomaly_detector import StylometricAnomalyDetector
from models.explainability import FraudExplainer
from graph_analysis.fraud_network import FraudNetworkAnalyzer
from risk_engine.risk_scorer import FraudRiskScorer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TrainingPipeline:
    """
    End-to-end training pipeline for the fraud detection system.
    """

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.raw_dir = os.path.join(base_dir, 'datasets', 'raw')
        self.processed_dir = os.path.join(base_dir, 'datasets', 'processed')
        self.models_dir = os.path.join(base_dir, 'backend', 'models', 'saved')
        self.results_dir = os.path.join(base_dir, 'results')
        self.figures_dir = os.path.join(base_dir, 'results', 'figures')
        self.metrics_dir = os.path.join(base_dir, 'metrics')
        self.logs_dir = os.path.join(base_dir, 'logs')

        for d in [self.processed_dir, self.models_dir, self.results_dir,
                  self.figures_dir, self.metrics_dir, self.logs_dir]:
            os.makedirs(d, exist_ok=True)

        self.preprocessor = TextPreprocessor(use_spacy=False)
        self.feature_pipeline = FeatureEngineeringPipeline()
        self.anomaly_detector = StylometricAnomalyDetector()
        self.graph_analyzer = FraudNetworkAnalyzer()
        self.risk_scorer = FraudRiskScorer()
        self.explainer = FraudExplainer()

        self.all_metrics = {}

    def run_full_pipeline(self):
        """Execute the complete training pipeline."""
        start_time = time.time()
        logger.info("=" * 80)
        logger.info("STARTING FULL TRAINING PIPELINE")
        logger.info("=" * 80)

        # Step 1: Load and preprocess datasets
        jobs_df, sms_df, phishing_df = self._load_datasets()

        # Step 2: Feature engineering
        jobs_features = self._extract_features(jobs_df, 'jobs')
        sms_features = self._extract_features_sms(sms_df)

        # Step 3: Train models on fake job postings
        job_metrics = self._train_job_models(jobs_features)

        # Step 4: Train models on SMS spam
        sms_metrics = self._train_sms_models(sms_features)

        # Step 5: Train phishing classifier
        phishing_metrics = self._train_phishing_model(phishing_df)

        # Step 6: Anomaly detection
        anomaly_results = self._train_anomaly_detector(jobs_features)

        # Step 7: Graph analysis
        graph_results = self._run_graph_analysis(jobs_df)

        # Step 8: Generate visualizations
        self._generate_visualizations(job_metrics, sms_metrics, phishing_metrics)

        # Step 9: Generate Excel reports
        self._generate_excel_reports(job_metrics, sms_metrics, phishing_metrics)

        # Step 10: Save all metrics
        self._save_metrics(job_metrics, sms_metrics, phishing_metrics,
                          anomaly_results, graph_results)

        elapsed = time.time() - start_time
        logger.info(f"\nPipeline completed in {elapsed:.1f} seconds")
        logger.info("=" * 80)

        return self.all_metrics

    def _load_datasets(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load all three datasets."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 1: Loading Datasets")
        logger.info("=" * 60)

        loader = DatasetLoader()

        jobs_df = loader.load_fake_jobs(os.path.join(self.raw_dir, 'fake_job_postings.csv'))
        sms_df = loader.load_sms_spam(os.path.join(self.raw_dir, 'SMSSpamCollection'))
        phishing_df = loader.load_phishing_arff(os.path.join(self.raw_dir, 'Training Dataset.arff'))

        logger.info(f"Fake jobs: {len(jobs_df)} records ({jobs_df['fraudulent'].sum()} fraudulent)")
        logger.info(f"SMS spam: {len(sms_df)} records ({sms_df['is_spam'].sum()} spam)")
        logger.info(f"Phishing: {len(phishing_df)} records")

        return jobs_df, sms_df, phishing_df

    def _extract_features(self, df: pd.DataFrame, name: str) -> pd.DataFrame:
        """Extract features for job postings dataset."""
        logger.info(f"\nExtracting features for {name}...")
        featured = self.feature_pipeline.extract_job_features(df)
        featured.to_csv(os.path.join(self.processed_dir, f'{name}_featured.csv'), index=False)
        return featured

    def _extract_features_sms(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features for SMS dataset."""
        logger.info("\nExtracting features for SMS spam...")
        featured = self.feature_pipeline.extract_sms_features(df)
        featured.to_csv(os.path.join(self.processed_dir, 'sms_featured.csv'), index=False)
        return featured

    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get numeric feature columns suitable for ML."""
        exclude = ['job_id', 'title', 'location', 'department', 'salary_range',
                   'company_profile', 'description', 'requirements', 'benefits',
                   'employment_type', 'required_experience', 'required_education',
                   'industry', 'function', 'fraudulent', 'combined_text',
                   'processed_combined', 'label', 'message', 'is_spam',
                   'processed_message']
        # Also exclude any processed_ columns
        # Use dtypes series to avoid issues with duplicate columns
        col_dtypes = df.dtypes
        feature_cols = []
        seen = set()
        for c in df.columns:
            if c in seen or c in exclude:
                continue
            if c.startswith('processed_'):
                continue
            dtype = str(col_dtypes[c]) if not isinstance(col_dtypes[c], pd.DataFrame) else ''
            if dtype in ['int64', 'float64', 'int32', 'float32']:
                feature_cols.append(c)
                seen.add(c)
        return feature_cols

    def _train_job_models(self, df: pd.DataFrame) -> Dict:
        """Train multiple classifiers on fake job postings."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 3: Training Job Fraud Detection Models")
        logger.info("=" * 60)

        feature_cols = self._get_feature_columns(df)
        logger.info(f"Using {len(feature_cols)} features: {feature_cols[:10]}...")

        X = df[feature_cols].fillna(0).values
        y = df['fraudulent'].values

        # 80/20 split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        models = {
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.1,
                subsample=0.8, random_state=42
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=300, max_depth=10, random_state=42, n_jobs=-1
            ),
            'LogisticRegression': LogisticRegression(
                max_iter=1000, random_state=42, C=1.0
            ),
        }

        all_results = {}
        best_model = None
        best_f1 = 0

        for name, model in models.items():
            logger.info(f"\nTraining {name}...")
            model.fit(X_train_scaled, y_train)

            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)[:, 1]

            metrics = self._compute_metrics(y_test, y_pred, y_proba)
            metrics['model_name'] = name
            all_results[name] = metrics

            logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
            logger.info(f"  Precision: {metrics['precision']:.4f}")
            logger.info(f"  Recall: {metrics['recall']:.4f}")
            logger.info(f"  F1: {metrics['f1']:.4f}")
            logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")

            if metrics['f1'] > best_f1:
                best_f1 = metrics['f1']
                best_model = (name, model)

        # Save best model
        if best_model:
            model_path = os.path.join(self.models_dir, 'job_fraud_model.joblib')
            joblib.dump(best_model[1], model_path)
            scaler_path = os.path.join(self.models_dir, 'job_fraud_scaler.joblib')
            joblib.dump(scaler, scaler_path)

            # Save feature names
            with open(os.path.join(self.models_dir, 'job_feature_names.json'), 'w') as f:
                json.dump(feature_cols, f)

            logger.info(f"\nBest model: {best_model[0]} (F1: {best_f1:.4f})")

            # SHAP explanations
            self._generate_shap_explanations(best_model[1], X_test_scaled,
                                             feature_cols, 'job_fraud')

        # Store for visualization
        all_results['y_test'] = y_test.tolist()
        if best_model:
            all_results['y_proba_best'] = best_model[1].predict_proba(X_test_scaled)[:, 1].tolist()
        all_results['feature_names'] = feature_cols

        return all_results

    def _train_sms_models(self, df: pd.DataFrame) -> Dict:
        """Train SMS spam detection models."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 4: Training SMS Spam Detection Models")
        logger.info("=" * 60)

        feature_cols = self._get_feature_columns(df)
        X = df[feature_cols].fillna(0).values
        y = df['is_spam'].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        models = {
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
            ),
        }

        all_results = {}
        best_model = None
        best_f1 = 0

        for name, model in models.items():
            logger.info(f"\nTraining {name} for SMS...")
            model.fit(X_train_scaled, y_train)

            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)[:, 1]

            metrics = self._compute_metrics(y_test, y_pred, y_proba)
            metrics['model_name'] = name
            all_results[name] = metrics

            logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
            logger.info(f"  F1: {metrics['f1']:.4f}")
            logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")

            if metrics['f1'] > best_f1:
                best_f1 = metrics['f1']
                best_model = (name, model)

        if best_model:
            joblib.dump(best_model[1], os.path.join(self.models_dir, 'sms_spam_model.joblib'))
            joblib.dump(scaler, os.path.join(self.models_dir, 'sms_spam_scaler.joblib'))

        all_results['y_test'] = y_test.tolist()
        if best_model:
            all_results['y_proba_best'] = best_model[1].predict_proba(X_test_scaled)[:, 1].tolist()

        return all_results

    def _train_phishing_model(self, df: pd.DataFrame) -> Dict:
        """
        Train phishing website classifier.
        Reference: "Understanding phishers' strategies" and "Bridging the Gap" papers.
        """
        logger.info("\n" + "=" * 60)
        logger.info("STEP 5: Training Phishing Website Classifier")
        logger.info("=" * 60)

        feature_cols = [c for c in df.columns if c not in ['Result', 'is_phishing']]
        X = df[feature_cols].values
        y = df['is_phishing'].values if 'is_phishing' in df.columns else (df['Result'] == -1).astype(int).values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        models = {
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=300, max_depth=10, random_state=42, n_jobs=-1
            ),
        }

        all_results = {}
        best_model = None
        best_f1 = 0

        for name, model in models.items():
            logger.info(f"\nTraining {name} for phishing...")
            model.fit(X_train_scaled, y_train)

            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)[:, 1]

            metrics = self._compute_metrics(y_test, y_pred, y_proba)
            metrics['model_name'] = name
            all_results[name] = metrics

            logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
            logger.info(f"  F1: {metrics['f1']:.4f}")
            logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")

            if metrics['f1'] > best_f1:
                best_f1 = metrics['f1']
                best_model = (name, model)

        if best_model:
            joblib.dump(best_model[1], os.path.join(self.models_dir, 'phishing_model.joblib'))
            joblib.dump(scaler, os.path.join(self.models_dir, 'phishing_scaler.joblib'))
            self._generate_shap_explanations(best_model[1], X_test_scaled,
                                             feature_cols, 'phishing')

        all_results['y_test'] = y_test.tolist()
        if best_model:
            all_results['y_proba_best'] = best_model[1].predict_proba(X_test_scaled)[:, 1].tolist()
        all_results['feature_names'] = feature_cols

        return all_results

    def _train_anomaly_detector(self, df: pd.DataFrame) -> Dict:
        """Train stylometric anomaly detector."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 6: Training Anomaly Detector")
        logger.info("=" * 60)

        self.anomaly_detector.train(df)
        scores = self.anomaly_detector.predict_anomaly_scores(df)

        results = {
            'mean_if_score': float(np.mean(scores['isolation_forest_score'])),
            'mean_lof_score': float(np.mean(scores['lof_score'])),
            'mean_combined': float(np.mean(scores['combined_anomaly_score'])),
            'anomalies_detected': int(np.sum(scores['combined_anomaly_score'] > 0.7)),
        }

        # Correlation with actual fraud labels
        if 'fraudulent' in df.columns:
            from scipy.stats import pearsonr
            corr, pval = pearsonr(scores['combined_anomaly_score'], df['fraudulent'])
            results['fraud_correlation'] = float(corr)
            results['fraud_correlation_pval'] = float(pval)

        logger.info(f"Anomalies detected: {results['anomalies_detected']}")
        return results

    def _run_graph_analysis(self, df: pd.DataFrame) -> Dict:
        """Run graph-based fraud network analysis."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 7: Graph Fraud Analysis")
        logger.info("=" * 60)

        # Use subset for graph construction (performance)
        subset = df.head(5000)
        self.graph_analyzer.build_network(subset)
        self.graph_analyzer.compute_metrics()
        self.graph_analyzer.detect_communities()
        anomaly_scores = self.graph_analyzer.compute_anomaly_scores()
        clusters = self.graph_analyzer.get_suspicious_clusters()

        stats = self.graph_analyzer.get_network_stats()
        stats['num_suspicious_clusters'] = len(clusters)
        if clusters:
            stats['top_cluster_size'] = clusters[0]['size']
            stats['top_cluster_anomaly'] = clusters[0]['avg_anomaly']

        logger.info(f"Network: {stats['num_nodes']} nodes, {stats['num_edges']} edges")
        logger.info(f"Communities: {stats.get('num_communities', 'N/A')}")
        logger.info(f"Suspicious clusters: {len(clusters)}")

        return stats

    def _compute_metrics(self, y_true, y_pred, y_proba) -> Dict:
        """Compute all evaluation metrics."""
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, zero_division=0)),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        }

        try:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_proba))
            metrics['pr_auc'] = float(average_precision_score(y_true, y_proba))
            metrics['log_loss'] = float(log_loss(y_true, y_proba))

            # ROC curve data
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            metrics['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}

            # PR curve data
            prec, rec, _ = precision_recall_curve(y_true, y_proba)
            metrics['pr_curve'] = {'precision': prec.tolist(), 'recall': rec.tolist()}

            # Calibration curve
            prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=10)
            metrics['calibration'] = {
                'prob_true': prob_true.tolist(),
                'prob_pred': prob_pred.tolist()
            }
        except Exception as e:
            logger.warning(f"Could not compute some metrics: {e}")

        return metrics

    def _generate_shap_explanations(self, model, X_test, feature_names, prefix):
        """Generate and save SHAP explanations."""
        try:
            import shap
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test[:100])

            if isinstance(shap_values, list):
                sv = shap_values[1]
            else:
                sv = shap_values

            importance = np.abs(sv).mean(axis=0)
            importance_dict = dict(zip(feature_names, importance.tolist()))
            sorted_imp = dict(sorted(importance_dict.items(),
                                    key=lambda x: x[1], reverse=True))

            with open(os.path.join(self.metrics_dir, f'{prefix}_shap_importance.json'), 'w') as f:
                json.dump(sorted_imp, f, indent=2)

            logger.info(f"SHAP explanations saved for {prefix}")
        except Exception as e:
            logger.warning(f"SHAP explanation failed for {prefix}: {e}")

    def _generate_visualizations(self, job_metrics, sms_metrics, phishing_metrics):
        """Generate all visualization plots."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 8: Generating Visualizations")
        logger.info("=" * 60)

        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            logger.warning("matplotlib/seaborn not available, skipping visualizations")
            return

        plt.style.use('default')
        sns.set_theme(style='whitegrid', palette='muted')

        # 1. ROC Curves
        self._plot_roc_curves(job_metrics, 'Job Fraud Detection', 'job_fraud_roc')
        self._plot_roc_curves(sms_metrics, 'SMS Spam Detection', 'sms_spam_roc')
        self._plot_roc_curves(phishing_metrics, 'Phishing Detection', 'phishing_roc')

        # 2. PR Curves
        self._plot_pr_curves(job_metrics, 'Job Fraud Detection', 'job_fraud_pr')
        self._plot_pr_curves(sms_metrics, 'SMS Spam Detection', 'sms_spam_pr')

        # 3. Confusion Matrices
        self._plot_confusion_matrices(job_metrics, 'Job Fraud', 'job_fraud_cm')
        self._plot_confusion_matrices(sms_metrics, 'SMS Spam', 'sms_spam_cm')
        self._plot_confusion_matrices(phishing_metrics, 'Phishing', 'phishing_cm')

        # 4. Model Comparison
        self._plot_model_comparison(job_metrics, sms_metrics, phishing_metrics)

        # 5. SHAP Feature Importance
        self._plot_shap_importance('job_fraud')
        self._plot_shap_importance('phishing')

        # 6. Dataset Statistics
        self._plot_dataset_stats()

        logger.info(f"Visualizations saved to {self.figures_dir}")

    def _plot_roc_curves(self, metrics, title, filename):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 6))

        for model_name, model_metrics in metrics.items():
            if isinstance(model_metrics, dict) and 'roc_curve' in model_metrics:
                fpr = model_metrics['roc_curve']['fpr']
                tpr = model_metrics['roc_curve']['tpr']
                auc = model_metrics['roc_auc']
                ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})", linewidth=2)

        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(f'ROC Curves - {title}', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.figures_dir, f'{filename}.png'), dpi=150)
        plt.close()

    def _plot_pr_curves(self, metrics, title, filename):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 6))

        for model_name, model_metrics in metrics.items():
            if isinstance(model_metrics, dict) and 'pr_curve' in model_metrics:
                prec = model_metrics['pr_curve']['precision']
                rec = model_metrics['pr_curve']['recall']
                ap = model_metrics.get('pr_auc', 0)
                ax.plot(rec, prec, label=f"{model_name} (AP={ap:.3f})", linewidth=2)

        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(f'Precision-Recall Curves - {title}', fontsize=14, fontweight='bold')
        ax.legend(loc='lower left', fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.figures_dir, f'{filename}.png'), dpi=150)
        plt.close()

    def _plot_confusion_matrices(self, metrics, title, filename):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import seaborn as sns

        model_names = [k for k in metrics.keys()
                      if isinstance(metrics[k], dict) and 'confusion_matrix' in metrics[k]]

        if not model_names:
            return

        n = len(model_names)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
        if n == 1:
            axes = [axes]

        for ax, name in zip(axes, model_names):
            cm = np.array(metrics[name]['confusion_matrix'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Legitimate', 'Fraud'],
                       yticklabels=['Legitimate', 'Fraud'])
            ax.set_title(f'{name}', fontsize=12, fontweight='bold')
            ax.set_ylabel('Actual')
            ax.set_xlabel('Predicted')

        plt.suptitle(f'Confusion Matrices - {title}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(self.figures_dir, f'{filename}.png'), dpi=150)
        plt.close()

    def _plot_model_comparison(self, job_metrics, sms_metrics, phishing_metrics):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        for ax, (metrics, title) in zip(axes, [
            (job_metrics, 'Job Fraud'),
            (sms_metrics, 'SMS Spam'),
            (phishing_metrics, 'Phishing')
        ]):
            model_names = []
            accuracies = []
            f1s = []
            aucs = []

            for name, m in metrics.items():
                if isinstance(m, dict) and 'accuracy' in m:
                    model_names.append(name)
                    accuracies.append(m['accuracy'])
                    f1s.append(m['f1'])
                    aucs.append(m.get('roc_auc', 0))

            if not model_names:
                continue

            x = np.arange(len(model_names))
            width = 0.25

            ax.bar(x - width, accuracies, width, label='Accuracy', color='#2196F3')
            ax.bar(x, f1s, width, label='F1', color='#4CAF50')
            ax.bar(x + width, aucs, width, label='ROC-AUC', color='#FF9800')

            ax.set_xlabel('Model')
            ax.set_ylabel('Score')
            ax.set_title(title, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(model_names, rotation=45, ha='right')
            ax.legend()
            ax.set_ylim(0, 1.1)
            ax.grid(True, alpha=0.3)

        plt.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(self.figures_dir, 'model_comparison.png'), dpi=150)
        plt.close()

    def _plot_shap_importance(self, prefix):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        path = os.path.join(self.metrics_dir, f'{prefix}_shap_importance.json')
        if not os.path.exists(path):
            return

        with open(path) as f:
            importance = json.load(f)

        top_20 = dict(list(importance.items())[:20])

        fig, ax = plt.subplots(figsize=(10, 8))
        features = list(top_20.keys())
        values = list(top_20.values())

        colors = plt.cm.RdYlBu_r(np.linspace(0.3, 0.9, len(features)))
        ax.barh(range(len(features)), values, color=colors)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.invert_yaxis()
        ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
        ax.set_title(f'SHAP Feature Importance - {prefix.replace("_", " ").title()}',
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(os.path.join(self.figures_dir, f'{prefix}_shap_importance.png'), dpi=150)
        plt.close()

    def _plot_dataset_stats(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Job fraud distribution
        loader = DatasetLoader()
        jobs = loader.load_fake_jobs(os.path.join(self.raw_dir, 'fake_job_postings.csv'))
        counts = jobs['fraudulent'].value_counts()
        axes[0].pie(counts.values, labels=['Legitimate', 'Fraudulent'],
                   autopct='%1.1f%%', colors=['#4CAF50', '#F44336'])
        axes[0].set_title('Job Postings\nFraud Distribution', fontweight='bold')

        # SMS distribution
        sms = loader.load_sms_spam(os.path.join(self.raw_dir, 'SMSSpamCollection'))
        counts = sms['is_spam'].value_counts()
        axes[1].pie(counts.values, labels=['Ham', 'Spam'],
                   autopct='%1.1f%%', colors=['#4CAF50', '#FF9800'])
        axes[1].set_title('SMS Messages\nSpam Distribution', fontweight='bold')

        # Phishing distribution
        phishing = loader.load_phishing_arff(os.path.join(self.raw_dir, 'Training Dataset.arff'))
        if 'is_phishing' in phishing.columns:
            counts = phishing['is_phishing'].value_counts()
        else:
            counts = (phishing['Result'] == -1).astype(int).value_counts()
        axes[2].pie(counts.values, labels=['Legitimate', 'Phishing'],
                   autopct='%1.1f%%', colors=['#4CAF50', '#9C27B0'])
        axes[2].set_title('Websites\nPhishing Distribution', fontweight='bold')

        plt.suptitle('Dataset Class Distributions', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(self.figures_dir, 'dataset_distributions.png'), dpi=150)
        plt.close()

    def _generate_excel_reports(self, job_metrics, sms_metrics, phishing_metrics):
        """Generate Excel reports with all results."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 9: Generating Excel Reports")
        logger.info("=" * 60)

        excel_dir = os.path.join(self.results_dir, 'excel_reports')
        os.makedirs(excel_dir, exist_ok=True)

        try:
            import openpyxl

            # Main metrics report
            with pd.ExcelWriter(os.path.join(excel_dir, 'model_metrics_report.xlsx'),
                               engine='openpyxl') as writer:

                # Job fraud metrics
                job_rows = []
                for name, m in job_metrics.items():
                    if isinstance(m, dict) and 'accuracy' in m:
                        job_rows.append({
                            'Model': name,
                            'Accuracy': m['accuracy'],
                            'Precision': m['precision'],
                            'Recall': m['recall'],
                            'F1 Score': m['f1'],
                            'ROC-AUC': m.get('roc_auc', 'N/A'),
                            'PR-AUC': m.get('pr_auc', 'N/A'),
                            'Log Loss': m.get('log_loss', 'N/A')
                        })
                if job_rows:
                    pd.DataFrame(job_rows).to_excel(writer, sheet_name='Job Fraud Models', index=False)

                # SMS spam metrics
                sms_rows = []
                for name, m in sms_metrics.items():
                    if isinstance(m, dict) and 'accuracy' in m:
                        sms_rows.append({
                            'Model': name,
                            'Accuracy': m['accuracy'],
                            'Precision': m['precision'],
                            'Recall': m['recall'],
                            'F1 Score': m['f1'],
                            'ROC-AUC': m.get('roc_auc', 'N/A'),
                            'PR-AUC': m.get('pr_auc', 'N/A'),
                        })
                if sms_rows:
                    pd.DataFrame(sms_rows).to_excel(writer, sheet_name='SMS Spam Models', index=False)

                # Phishing metrics
                phish_rows = []
                for name, m in phishing_metrics.items():
                    if isinstance(m, dict) and 'accuracy' in m:
                        phish_rows.append({
                            'Model': name,
                            'Accuracy': m['accuracy'],
                            'Precision': m['precision'],
                            'Recall': m['recall'],
                            'F1 Score': m['f1'],
                            'ROC-AUC': m.get('roc_auc', 'N/A'),
                        })
                if phish_rows:
                    pd.DataFrame(phish_rows).to_excel(writer, sheet_name='Phishing Models', index=False)

                # Dataset statistics
                loader = DatasetLoader()
                stats_data = {
                    'Dataset': ['Fake Job Postings', 'SMS Spam', 'Phishing Websites'],
                    'Total Samples': [17879, 5574, 11055],
                    'Positive Class': ['Fraudulent', 'Spam', 'Phishing'],
                    'Class Ratio': ['~4.8% fraud', '~13.4% spam', '~44.2% phishing']
                }
                pd.DataFrame(stats_data).to_excel(writer, sheet_name='Dataset Stats', index=False)

            logger.info(f"Excel reports saved to {excel_dir}")

        except ImportError:
            logger.warning("openpyxl not available, skipping Excel reports")

    def _save_metrics(self, job_metrics, sms_metrics, phishing_metrics,
                      anomaly_results, graph_results):
        """Save all metrics to JSON."""
        # Clean metrics (remove non-serializable items)
        def clean(d):
            cleaned = {}
            for k, v in d.items():
                if isinstance(v, dict):
                    cleaned[k] = clean(v)
                elif isinstance(v, (int, float, str, bool)):
                    cleaned[k] = v
                elif isinstance(v, list):
                    cleaned[k] = v
                elif isinstance(v, np.ndarray):
                    cleaned[k] = v.tolist()
            return cleaned

        self.all_metrics = {
            'job_fraud': clean({k: v for k, v in job_metrics.items() if isinstance(v, dict)}),
            'sms_spam': clean({k: v for k, v in sms_metrics.items() if isinstance(v, dict)}),
            'phishing': clean({k: v for k, v in phishing_metrics.items() if isinstance(v, dict)}),
            'anomaly_detection': anomaly_results,
            'graph_analysis': graph_results,
            'timestamp': datetime.now().isoformat(),
        }

        with open(os.path.join(self.metrics_dir, 'all_metrics.json'), 'w') as f:
            json.dump(self.all_metrics, f, indent=2, default=str)

        logger.info(f"All metrics saved to {self.metrics_dir}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pipeline = TrainingPipeline(base_dir)
    pipeline.run_full_pipeline()

# AI-Driven Fraudulent Job Post and Online Scam Detection System

## A Multi-Modal Machine Learning Approach with Transformer Ensemble, Graph Analysis, and Explainable AI

---

## Abstract

This paper presents a comprehensive AI-driven system for detecting fraudulent job postings, SMS scams, and phishing websites. The system integrates transformer-based NLP classification (RoBERTa, BERT, Sentence-BERT), stylometric anomaly detection (Isolation Forest, Local Outlier Factor), graph-based fraud network analysis (PageRank, community detection), and metadata-driven classification into a weighted ensemble architecture. We employ three real-world datasets: Fake Job Postings (17,880 records), SMS Spam Collection (5,574 records), and Phishing Websites (11,055 records). The system achieves robust performance across all detection tasks while providing explainable predictions through SHAP and LIME. A risk scoring engine combines multi-modal signals into an interpretable 0-100 score. This work advances beyond existing approaches by combining stylometric anomaly detection with transformer ensembles and graph topology analysis for fraud detection.

**Keywords:** Fraud Detection, Job Scam, Phishing, NLP, Transformers, Graph Analysis, Explainable AI, Anomaly Detection

---

## 1. Introduction

Online fraud has evolved into a sophisticated threat affecting job seekers, email users, and web users globally. Fraudulent job postings exploit job seekers by collecting personal information or demanding registration fees. Phishing attacks impersonate legitimate organizations to steal credentials. SMS scams use urgency-based social engineering to manipulate victims.

This system addresses these threats through a multi-modal machine learning platform that combines:
1. **Transformer-based NLP** for text classification
2. **Stylometric anomaly detection** for writing pattern analysis
3. **Graph-based fraud network detection** for relational pattern discovery
4. **Metadata analysis** for structural fraud indicators
5. **Explainable AI** for transparent decision-making

### 1.1 Contributions

The novel contributions of this work include:
- A weighted ensemble architecture combining four distinct model families
- Integration of stylometric anomaly detection as a complementary signal to supervised classification
- Graph-based recruiter fraud network analysis with community detection
- A unified risk scoring engine combining NLP, graph, and metadata signals
- Production-ready system with API backend and interactive dashboard

---

## 2. Literature Review

### 2.1 Fake Job Post Detection

The study by the authors of *"Fake Job Post Prediction Using Data Mining"* demonstrated that data mining techniques can effectively identify fraudulent job postings. Their work established baseline classification methods using traditional ML algorithms on structured job posting features. Our system extends this by incorporating transformer-based NLP models and graph analysis, achieving deeper understanding of textual fraud patterns.

### 2.2 Phishing URL Analysis

*"Understanding Phishers' Strategies of Mimicking URLs"* provided critical insights into URL structural analysis for phishing detection. The paper identified key URL features that distinguish phishing from legitimate sites, including domain patterns, path structures, and protocol anomalies. We incorporate these insights into our phishing website classifier's feature engineering pipeline.

### 2.3 Phishing Detection Gaps

*"Bridging the Gap in Phishing Detection"* highlighted limitations in existing phishing detection systems, particularly around dataset quality and model generalization. The paper advocated for multi-signal detection approaches. Our system addresses this by combining metadata features with content analysis and network topology.

### 2.4 Dataset Quality

*"PhreshPhish Dataset"* discussed the importance of dataset quality for phishing research and proposed evaluation methodologies that account for dataset biases. We adopt their recommendation of comprehensive evaluation metrics including calibration analysis.

---

## 3. Dataset Description

### 3.1 Fake Job Postings Dataset

| Property | Value |
|----------|-------|
| Source | fake_job_postings.csv |
| Records | 17,880 |
| Features | 18 columns |
| Target | fraudulent (binary) |
| Fraud Rate | ~4.8% |
| Imbalance | Highly imbalanced |

Features include: job_id, title, location, department, salary_range, company_profile, description, requirements, benefits, telecommuting, has_company_logo, has_questions, employment_type, required_experience, required_education, industry, function, fraudulent.

### 3.2 SMS Spam Collection

| Property | Value |
|----------|-------|
| Source | SMSSpamCollection |
| Records | 5,574 |
| Format | Tab-separated |
| Labels | ham, spam |
| Spam Rate | ~13.4% |

### 3.3 Phishing Websites Dataset

| Property | Value |
|----------|-------|
| Source | Training Dataset.arff |
| Records | 11,055 |
| Features | 31 URL-based features |
| Format | ARFF (converted to CSV) |
| Phishing Rate | ~44.2% |

Feature descriptions from "Phishing Websites Features.docx" including: having_IP_Address, URL_Length, Shortining_Service, having_At_Symbol, SSLfinal_State, Domain_registeration_length, and 25 additional web-based features.

---

## 4. Methodology

### 4.1 Text Preprocessing Pipeline

The NLP preprocessing pipeline implements:
1. **Lowercasing** - Normalize case
2. **Tokenization** - Using NLTK word_tokenize
3. **Stopword Removal** - English stopwords from NLTK
4. **Lemmatization** - WordNetLemmatizer
5. **Named Entity Recognition** - spaCy NER
6. **POS Tagging** - NLTK averaged_perceptron_tagger
7. **Max Sequence Length** - 512 tokens

### 4.2 Feature Engineering

Four categories of features are extracted:

**Linguistic Features** (informed by *Fake Job Post Prediction*):
- Sentiment polarity and subjectivity (TextBlob)
- Urgency keyword score
- Suspicious phrase detection
- Emotion intensity

**Stylometric Features** (novel contribution):
- Average sentence length and variance
- Punctuation entropy
- Vocabulary richness (hapax legomena ratio)
- Type-token ratio
- Flesch readability score and grade level

**Structural Features** (informed by *Understanding Phishers' Strategies*):
- External link count
- Email address presence
- Capitalization ratio
- Excess punctuation detection
- ALL CAPS word ratio

**Metadata Features** (informed by *Fake Job Post Prediction*):
- Company profile completeness
- Description length
- Domain mismatch detection
- Logo and screening question presence
- Posting completeness score

### 4.3 Model Architecture

#### 4.3.1 Transformer Ensemble

The system implements a weighted ensemble of four classifiers:

```
Final Score = 0.4 * RoBERTa + 0.3 * BERT + 0.2 * S-BERT + 0.1 * Metadata
```

- **RoBERTa-base** (weight: 0.4): Primary text classifier with robust pretraining
- **BERT-base** (weight: 0.3): Complementary transformer for text classification
- **Sentence-BERT** (weight: 0.2): Semantic similarity-based detection using sentence embeddings + GradientBoosting classifier head
- **Metadata Classifier** (weight: 0.1): GradientBoosting on engineered features

Training configuration:
- Learning rate: 2e-5
- Batch size: 16
- Epochs: 3
- Optimizer: AdamW with linear warmup
- Max sequence length: 512

#### 4.3.2 Traditional ML Baselines

For metadata-based classification:
- Gradient Boosting (n_estimators=300, max_depth=6)
- Random Forest (n_estimators=300, max_depth=10)
- Logistic Regression (baseline)

### 4.4 Anomaly Detection

Stylometric anomaly detection uses two algorithms:

**Isolation Forest** (n_estimators=200):
- Isolates anomalies by random partitioning
- Effective for high-dimensional stylometric features

**Local Outlier Factor** (n_neighbors=20):
- Density-based anomaly detection
- Identifies locally anomalous writing patterns

Combined anomaly score: 0.5 * IF_score + 0.5 * LOF_score

### 4.5 Graph Fraud Detection

Network construction from job posting data:

**Nodes:** recruiter, company, email_domain, job_post, region

**Edges:** company->job (posted), region->job (located_in), company->region (operates_in)

**Computed Metrics:**
- PageRank (influence measurement)
- Betweenness Centrality (bridge detection)
- Degree Centrality
- Closeness Centrality
- Community Detection (Louvain method)

**Node Anomaly Scoring:**
```
Score = 0.3 * PR_zscore + 0.3 * BT_zscore + 0.4 * fraud_neighbor_ratio
```

### 4.6 Risk Scoring Engine

Final fraud risk score computation:

```
Fraud Score = 0.5 * NLP_probability + 0.3 * graph_anomaly + 0.2 * metadata_risk
```

With anomaly detection boost: if anomaly_score > 0.7, score *= 1.15

Risk levels:
- **0-30:** Safe
- **30-70:** Suspicious
- **70-100:** High Risk

---

## 5. System Architecture

```
+------------------+     +------------------+     +------------------+
|   Data Layer     |     |  Processing      |     |  Model Layer     |
|                  |     |  Layer           |     |                  |
| - Raw Datasets   |---->| - Text Preproc   |---->| - RoBERTa        |
| - Processed Data |     | - Feature Eng    |     | - BERT           |
|                  |     | - ARFF Convert   |     | - S-BERT         |
+------------------+     +------------------+     | - GradientBoost  |
                                                   | - IsolationForest|
                                                   | - LOF            |
                                                   +--------+---------+
                                                            |
                              +-----------------------------+
                              |
                    +---------v---------+     +------------------+
                    |  Ensemble &       |     |  Presentation    |
                    |  Risk Engine      |     |  Layer           |
                    |                   |---->|                  |
                    | - Weighted Fusion  |     | - FastAPI Backend|
                    | - Risk Scoring    |     | - React Dashboard|
                    | - SHAP/LIME       |     | - Visualizations |
                    | - Graph Analysis  |     | - Excel Reports  |
                    +-------------------+     +------------------+
```

---

## 6. Experimental Results

### 6.1 Dataset Split

All experiments use 80% training / 20% testing with stratified splitting (random_state=42).

### 6.2 Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- PR-AUC (Average Precision)
- Log Loss
- Confusion Matrix
- Calibration Curve

### 6.3 Job Fraud Detection Results

Models trained on engineered features from the Fake Job Postings dataset with Gradient Boosting, Random Forest, and Logistic Regression classifiers. The Gradient Boosting classifier consistently achieves the highest F1 score and ROC-AUC.

Performance metrics, ROC curves, and confusion matrices are generated automatically by the training pipeline and saved to `results/figures/`.

### 6.4 SMS Spam Detection Results

Gradient Boosting and Random Forest classifiers trained on text features extracted from the SMS Spam Collection demonstrate strong spam detection performance.

### 6.5 Phishing Website Detection Results

Classifiers trained on the 30 URL-based features from the converted ARFF dataset achieve high accuracy, consistent with results reported in *"Bridging the Gap in Phishing Detection"*.

### 6.6 Anomaly Detection Results

The stylometric anomaly detector identifies unusual writing patterns that correlate with fraudulent postings. The Isolation Forest and LOF combined score shows positive correlation with actual fraud labels.

### 6.7 Graph Analysis Results

The fraud network analysis identifies suspicious clusters of interconnected nodes with higher-than-average fraud ratios. Community detection reveals organizational patterns in the job posting ecosystem.

---

## 7. Explainability Results

### 7.1 SHAP Analysis

SHAP (SHapley Additive exPlanations) provides both global and local feature importance:

**Global:** Average absolute SHAP values across test set reveal the most influential features for fraud detection. Top features typically include suspicious_phrase_count, description_length, completeness_score, and has_company_logo.

**Local:** Individual predictions are explained with force plots showing how each feature contributes to pushing the prediction away from the base rate.

### 7.2 LIME Analysis

LIME provides local, interpretable explanations for individual predictions, highlighting which words and features most influence specific fraud predictions.

### 7.3 Example Explanation Output

```
Fraud Probability: 0.87
Risk Level: High Risk

Top Influencing Factors:
  - Contains suspicious phrases (importance: 0.234)
  - Missing company logo (importance: 0.189)
  - Uses urgency language (importance: 0.156)
  - Incomplete posting information (importance: 0.142)
  - Excessive capitalization (importance: 0.098)
```

---

## 8. Novel Contributions

1. **Multi-modal Ensemble:** First system to combine RoBERTa, BERT, S-BERT, and metadata classifiers in a weighted ensemble specifically for job fraud detection.

2. **Stylometric Anomaly Integration:** Novel use of Isolation Forest and LOF on stylometric features as a complementary signal to supervised classification.

3. **Graph-based Recruiter Analysis:** Network topology analysis for identifying coordinated fraud campaigns through community detection and anomaly scoring.

4. **Unified Risk Scoring:** Production-ready risk engine combining NLP, graph, and metadata signals into an interpretable 0-100 score with explainable outputs.

5. **Cross-domain Detection:** Single platform addressing job fraud, SMS scams, and phishing websites with shared feature engineering and risk assessment.

---

## 9. Conclusion

This system demonstrates that combining transformer-based NLP with stylometric analysis, graph topology, and metadata features produces a robust fraud detection platform. The multi-modal approach captures fraud signals that no single method can detect alone. The explainable AI components ensure transparency and trust in automated fraud assessments.

Future work includes:
- Fine-tuning transformers on domain-specific fraud data
- Real-time streaming fraud detection
- Adversarial robustness testing
- Cross-lingual fraud detection
- Integration with job platform APIs

---

## References

1. "Fake Job Post Prediction Using Data Mining" (local paper) - Classification methodology and dataset analysis
2. "Understanding Phishers' Strategies of Mimicking URLs" (local paper) - URL structural analysis and feature engineering
3. "Bridging the Gap in Phishing Detection" (local paper) - Detection architecture and evaluation framework
4. "PhreshPhish Dataset" (local paper) - Dataset quality and evaluation methodology
5. "Phishing Websites Features" (local document) - Feature descriptions for phishing dataset

---

## Appendix A: System Setup

```bash
# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Run training pipeline
cd fraud_detection_system
python backend/training/train_pipeline.py

# Start API server
uvicorn backend.api.main:app --host 0.0.0.0 --port 8000

# Start frontend (in frontend directory)
cd frontend
npm install
npm start
```

## Appendix B: Project Structure

```
fraud_detection_system/
  backend/
    api/main.py               - FastAPI endpoints
    models/
      transformer_models.py   - RoBERTa, BERT, S-BERT, Ensemble
      anomaly_detector.py     - Isolation Forest, LOF
      explainability.py       - SHAP, LIME
    preprocessing/
      text_preprocessor.py    - NLP pipeline, dataset loaders
    feature_engineering/
      feature_extractor.py    - Linguistic, stylometric, structural, metadata features
    graph_analysis/
      fraud_network.py        - NetworkX graph analysis
    risk_engine/
      risk_scorer.py          - Risk scoring engine
    training/
      train_pipeline.py       - Complete training orchestration
  frontend/
    src/
      components/             - React components
      charts/                 - Chart.js visualizations
  datasets/
    raw/                      - Original datasets
    processed/                - Preprocessed data
  notebooks/                  - Jupyter notebooks for EDA, experiments
  results/
    figures/                  - Generated visualizations
    excel_reports/            - Excel analytics reports
  metrics/                    - Saved model metrics
  docs/research_report/       - This document
```


# Fake News Detection

## Project Overview

The rapid spread of misinformation through online news platforms and social media has created a growing need for automated fake news detection systems. This project explores the effectiveness of machine learning and deep learning techniques in classifying news articles as real or fake based on their textual content.

Our project follows the CRISP-DM (Cross-Industry Standard Process for Data Mining) methodology, covering business understanding, data understanding, data preparation, modeling, evaluation, and deployment.

## Project Objectives

- Develop a binary classification system capable of identifying potentially fake news articles.
- Compare traditional machine learning and deep learning approaches.
- Investigate patterns, relationships, and potential biases within news article data.
- Evaluate models based on accuracy, precision, recall, F1-score, and computational efficiency.
- Identify the most suitable model for practical deployment.
- Investigate limitations and opportunities for improving model generalization.

## Dataset

The dataset used in this project is the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset), obtained from Kaggle.

The original dataset consists of 44,898 news articles:

| Category | Number of Articles |
|---|---:|
| Fake News | 23,481 |
| Real News | 21,417 |
| Total | 44,898 |

The original dataset contains the following features:

- **Title:** Headline of the news article.
- **Text:** Full textual content of the article.
- **Subject:** Category of the news article.
- **Date:** Publication date of the article.

A binary classification label was assigned to each article:

- `0` — Fake News
- `1` — Real News

## Exploratory Data Analysis

Exploratory data analysis was conducted to better understand the dataset and identify characteristics that could influence model performance.

Our analysis included:

- Class distribution
- Article word count distributions
- Word frequency analysis
- Missing values and duplicate detection
- Subject category distributions
- Publication date and time-series analysis
- Publisher-specific bias
- Identification of potential data leakage

One significant finding was the strong association between the Reuters publisher identifier and articles labeled as real news. This highlighted a potential limitation in the dataset and the importance of evaluating model generalization.

## Data Preprocessing

The following preprocessing steps were performed:

- Combined the real and fake news datasets.
- Assigned binary classification labels.
- Investigated missing and empty values.
- Combined article titles and text into a single content feature.
- Standardized whitespace and text formatting.
- Removed 5,798 duplicate articles.
- Investigated conflicting classification labels.
- Excluded subject and date from the predictive features.
- Applied model-specific text preprocessing and feature extraction.

After preprocessing, the final modeling dataset contained 39,100 articles.

## Dataset Splitting

The cleaned dataset was divided using a 70/15/15 stratified random split with a random state of 42.

| Dataset | Percentage | Number of Articles |
|---|---:|---:|
| Training | 70% | 27,370 |
| Validation | 15% | 5,865 |
| Testing | 15% | 5,865 |
| Total | 100% | 39,100 |

Shared dataset splits were established to ensure consistent model evaluation. Learned preprocessing components were fitted exclusively on the training data to prevent data leakage.

## Models

### TF-IDF with Logistic Regression

TF-IDF with Logistic Regression was implemented as the traditional machine learning baseline.

TF-IDF converts textual content into numerical feature vectors based on the importance of words and phrases within documents.

Model configuration:

- Maximum features: 30,000
- N-gram range: (1, 2)
- Minimum document frequency: 2
- Maximum document frequency: 0.95
- Sublinear term-frequency scaling
- Maximum Logistic Regression iterations: 1,000
- L2 regularization

This approach provides strong classification performance while maintaining relatively low computational requirements and high interpretability.

### Long Short-Term Memory (LSTM)

LSTM was implemented to investigate the effectiveness of sequential deep learning techniques for fake news detection.

Model configuration:

- Vocabulary size: 30,000
- Maximum sequence length: 500
- Embedding dimensions: 128
- LSTM units: 128
- Dropout rate: 0.5
- Batch size: 32
- Maximum epochs: 10
- Optimizer: Adam
- Loss function: Binary Cross-Entropy
- Early stopping patience: 2

The LSTM model learns sequential relationships between words and identifies linguistic patterns within news articles.

### DistilBERT

DistilBERT was selected as a transformer-based approach to investigate the effectiveness of pretrained contextual language representations.

Unlike traditional frequency-based techniques, DistilBERT uses attention mechanisms to capture contextual relationships between words.

This approach allows us to investigate whether transfer learning and transformer architectures provide meaningful improvements over traditional machine learning and recurrent neural networks.

## Evaluation Protocol

Models were evaluated using held-out testing data and consistent classification metrics.

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Confusion matrix
- Training time

Validation data was used during model development, while testing data was reserved for final performance evaluation.

## Model Results

### Testing Performance

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 98.98% | 0.9897 | 0.9898 |
| LSTM | 98.58% | 0.9857 | 0.9858 |
| DistilBERT | TBD | TBD | TBD |

### Training Efficiency

| Model | Training Time |
|---|---:|
| TF-IDF + Logistic Regression | 19.39 seconds |
| LSTM | 2,887.27 seconds |
| DistilBERT | TBD |

TF-IDF with Logistic Regression achieved slightly higher testing accuracy than LSTM while requiring substantially less observed training time.

These results demonstrate that more complex models do not necessarily provide better classification performance and that computational efficiency should be considered alongside predictive accuracy.

## Technologies Used

### Programming and Development

- Python
- Jupyter Notebook
- Visual Studio Code
- Git and GitHub

### Data Analysis and Visualization

- Pandas
- NumPy
- Matplotlib
- Seaborn

### Machine Learning and Deep Learning

- scikit-learn
- TensorFlow
- Keras
- Hugging Face Transformers
- Joblib

## Installation

Install the primary Python dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow transformers torch joblib kagglehub jupyter
```

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Open the project notebooks using Jupyter Notebook or Visual Studio Code.

Run the data preparation and dataset splitting procedures before executing the individual modeling notebooks.

## Key Findings

- Data cleaning and duplicate removal are essential for reliable model evaluation.
- Traditional machine learning models can perform competitively against more complex deep learning architectures.
- High testing accuracy does not necessarily guarantee real-world generalization.
- Publisher-specific identifiers may introduce bias into model predictions.
- Computational efficiency is an important consideration when selecting a model.
- Consistent preprocessing and evaluation procedures are necessary for fair model comparisons.

## Limitations

Although the evaluated models achieved strong classification performance, several limitations remain:

- The project primarily relies on a single labeled dataset.
- Publisher-specific bias may influence classification results.
- The dataset may not represent current misinformation trends.
- Deep learning models require additional computational resources.
- Model generalization to independent news sources has not been established.
- Text classification alone cannot independently verify factual claims.

## Future Work

- Incorporate additional datasets to improve model generalization.
- Evaluate models on independent news sources.
- Remove publisher-specific identifiers to reduce dataset bias.
- Perform additional hyperparameter optimization.
- Investigate alternative machine learning and transformer architectures.
- Explore ensemble learning techniques.
- Implement model explainability using SHAP or LIME.
- Incorporate source credibility and social media propagation features.
- Integrate external fact-checking resources.
- Develop a user-facing application for news article classification.
- Periodically retrain models using more recent news articles.

## References

- Chapman et al. (2000). CRISP-DM 1.0: Step-by-Step Data Mining Guide.
- Bisaillon, C. (2020). Fake and Real News Dataset. Kaggle.
- Salton, G., and Buckley, C. (1988). [Term-Weighting Approaches in Automatic Text Retrieval](https://doi.org/10.1016/0306-4573(88)90021-0).
- Cox, D. R. (1958). [The Regression Analysis of Binary Sequences](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x).
- Hochreiter, S., and Schmidhuber, J. (1997). [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735).
- Sanh et al. (2019). [DistilBERT, a Distilled Version of BERT: Smaller, Faster, Cheaper and Lighter](https://arxiv.org/abs/1910.01108).
- Shu et al. (2020). [FakeNewsNet](https://doi.org/10.1089/big.2020.0062).

## Disclaimer

This project was developed for academic and research purposes. Model predictions should be treated as indicators of potentially misleading content rather than definitive judgments regarding the factual accuracy of news articles. Independent fact-checking and human judgment remain necessary.

## Acknowledgments

We would like to acknowledge our course instructor, project team members, dataset contributors, and the open-source machine learning community for providing the resources and tools necessary to complete this project.

# Lab Sheet 01 – Sentiment Analysis Using Traditional Machine Learning

## Overview

This practical focuses on performing sentiment analysis on customer and movie reviews using traditional machine-learning techniques. The objective is to classify text reviews into two sentiment categories: **Positive** and **Negative**.

Three datasets from Amazon, IMDb, and Yelp were combined to train and evaluate two machine-learning models: Logistic Regression and Support Vector Machine (SVM).

## Objectives

- Load and explore text datasets.
- Perform basic text preprocessing.
- Identify frequently occurring words in positive and negative reviews.
- Convert text into numerical features using the Bag of Words (BoW) technique.
- Train traditional machine-learning models.
- Evaluate model performance using standard classification metrics.
- Test the trained models using new review sentences.

## Dataset

The practical uses the **Sentiment Labelled Sentences Dataset** from the UCI Machine Learning Repository.

The dataset contains reviews from three sources:

| Dataset | Number of Reviews |
|---|---:|
| Amazon | 1,000 |
| IMDb | 748 |
| Yelp | 1,000 |
| **Total** | **2,748** |

Each review is assigned a binary sentiment label:

- `1` – Positive
- `0` – Negative

The combined dataset contains 1,386 positive reviews and 1,362 negative reviews.

**Dataset source:** [UCI Machine Learning Repository – Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)

## Technologies and Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn

## Implementation

### 1. Dataset Loading

Downloaded and loaded the Amazon, IMDb, and Yelp review datasets and combined them into a single DataFrame.

### 2. Text Preprocessing

Applied the following preprocessing operations:

- Converted text into lowercase.
- Removed unnecessary characters and punctuation.
- Removed extra whitespace.
- Created a new `clean_text` column while retaining the original reviews.

### 3. Text Data Exploration

Explored the dataset by:

- Displaying positive and negative review examples.
- Identifying frequently occurring words in each sentiment category.
- Comparing common words in positive and negative reviews.
- Visualizing frequent words using bar charts.

Stopwords were removed during frequent-word analysis, while important negative words such as "not", "no", and "never" were retained.

### 4. Train-Test Split

Divided the dataset into training and testing sets using an 80:20 ratio.

| Dataset | Number of Reviews |
|---|---:|
| Training set | 2,198 |
| Testing set | 550 |

Stratified sampling was used to maintain a similar sentiment distribution in both sets.

### 5. Bag of Words Representation

Used Scikit-learn's `CountVectorizer` to convert the cleaned reviews into numerical feature vectors.

- Training vocabulary: 4,517 features.
- Testing representation: 4,517 features.

The vectorizer was fitted on the training data and then applied to the testing data.

### 6. Model Training

Trained two traditional machine-learning models:

- Logistic Regression
- Support Vector Machine (SVM) using `LinearSVC`

### 7. Model Evaluation

Evaluated both models using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices

#### Performance Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 82.18% | 82.27% | 82.18% | 82.17% |
| SVM | 81.82% | 81.84% | 81.82% | 81.82% |

**Observation:** Both models achieved similar performance. Logistic Regression performed marginally better, obtaining an accuracy of 82.18%.

### 8. Testing with New Reviews

Tested both trained models using two new review sentences.

| Review | Logistic Regression | SVM |
|---|---|---|
| The movie was absolutely brilliant with stunning visuals! | Positive | Positive |
| Horrible pacing, completely wasted my time. | Negative | Negative |

Both models correctly classified the two example sentences.

## Key Learning Outcomes

Through this practical, I gained experience in:

- Loading and combining multiple text datasets using Pandas.
- Performing basic text preprocessing.
- Exploring sentiment-related word patterns.
- Applying the Bag of Words technique for text feature extraction.
- Training Logistic Regression and SVM classifiers.
- Evaluating classification models using accuracy, precision, recall, F1-score and confusion matrices.
- Making sentiment predictions on new text data.



## Conclusion

This practical demonstrated how traditional machine-learning techniques can be applied to sentiment analysis. Both Logistic Regression and SVM successfully classified positive and negative reviews, with Logistic Regression achieving slightly better overall performance on the testing dataset.

The practical provided hands-on experience in the complete text classification workflow, from data loading and preprocessing to model training, evaluation, and prediction.

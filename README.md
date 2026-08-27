# Online Gambling Promotion Comment Detection System

## Overview

The **Online Gambling Promotion Comment Detection System** is a machine learning-based application designed to automatically classify text comments into two categories:

- **Gambling**: Comments that contain online gambling promotion, advertisements, or related content.
- **Non-Gambling**: Comments that do not contain online gambling promotion.

The system applies Natural Language Processing (NLP) techniques to preprocess Indonesian text comments and uses machine learning models to perform the classification.

The final application is deployed using **Streamlit**, allowing users to enter a comment and receive a prediction directly through a web interface.

---

## Model Development

Several machine learning algorithms were evaluated during the model development process:

- Support Vector Machine (SVM)
- Logistic Regression
- Naive Bayes

The models were evaluated using two main performance metrics:

- **Accuracy**
- **F1-Score**

### Model Performance Comparison

| Model | Accuracy | F1-Score |
|---|---:|---:|
| Support Vector Machine | **0.9626** | **0.9628** |
| Logistic Regression | 0.9601 | 0.9603 |
| Naive Bayes | 0.9053 | 0.9093 |

Based on the evaluation results, the **Support Vector Machine (SVM)** achieved the best overall performance. Therefore, the SVM model was selected as the final model for deployment.

---

## Model Architecture

The overall prediction process can be summarized as follows:

```text
Input Comment
      │
      ▼
Text Preprocessing
      │
      ▼
Tokenization
      │
      ▼
TF-IDF Vectorization
      │
      ▼
Support Vector Machine (SVM)
      │
      ▼
Predicted Label
(Gambling / Non-Gambling)
```

---

## Text Preprocessing

The system performs several preprocessing steps before sending the text to the machine learning model.

### 1. Unicode Normalization

Text is normalized using Unicode normalization to handle different representations of similar characters.

### 2. Removal of Zero-Width Characters

Invisible characters, such as zero-width spaces, are removed from the text.

### 3. Unicode Confusable Character Handling

The application converts visually similar Unicode characters into their standard Latin alphabet equivalents. This helps detect attempts to disguise gambling-related keywords using characters from other writing systems.

For example, the system handles confusable characters from:

- Greek characters
- Cyrillic characters
- Letterlike symbols
- Squared letters
- Other visually similar Unicode characters

### 4. Decorative Character Processing

Decorative character patterns, such as enclosed characters, are processed and merged into standard text representations.

### 5. Unicode to ASCII Conversion

Unicode characters are converted into a more standardized ASCII representation when possible.

### 6. Lowercasing

All text is converted into lowercase to maintain consistency.

### 7. Removal of Unnecessary Information

The preprocessing process removes:

- Timestamps
- Dates
- Years
- URLs
- User mentions
- Emojis
- Unnecessary punctuation and special characters

### 8. Tokenization

The cleaned text is tokenized using NLTK and then converted back into a normalized text representation.

---

## Feature Extraction

The system uses **TF-IDF (Term Frequency-Inverse Document Frequency)** to transform text into numerical features.

TF-IDF helps represent the importance of words in each comment relative to the entire dataset.

The trained TF-IDF vectorizer is saved and reused during deployment to ensure that incoming comments are transformed consistently with the training process.

---

## Final Model

The final deployed model is:

**Support Vector Machine (SVM)**

The model receives TF-IDF features and predicts one of the following labels:

```text
Gambling
Non_Gambling
```

The SVM model achieved the highest performance among the evaluated models:

- **Accuracy: 96.26%**
- **F1-Score: 96.28%**

---

## Deployment

The application is deployed using **Streamlit**.

Users can:

1. Enter a comment manually.
2. Select an example comment from the provided samples.
3. Click the prediction button.
4. View the classification result.

The application displays:

- **Gambling** when the comment is predicted to contain online gambling promotion.
- **Non_Gambling** when the comment is predicted not to contain online gambling promotion.

---

## Project Structure

```text
deployment/
│
├── app.py
├── requirements.txt
├── test_data.csv
│
└── model/
    ├── tfidf_vectorizer.pkl
    ├── svm_model.pkl
    └── label_encoder.pkl
```

### Description

- **app.py**: Main Streamlit application.
- **requirements.txt**: Contains the Python dependencies required to run the application.
- **test_data.csv**: Contains test data used to provide sample comments in the application.
- **model/tfidf_vectorizer.pkl**: Saved TF-IDF vectorizer used for feature extraction.
- **model/svm_model.pkl**: Saved Support Vector Machine model used for classification.
- **model/label_encoder.pkl**: Saved label encoder used to convert numerical predictions back into their original class labels.

---

## Installation

Clone or download this project and navigate to the project directory.

### 1. Create a Virtual Environment

```bash
python -m venv venv
```

### 2. Activate the Virtual Environment

#### Windows

```bash
venv\Scripts\activate
```

#### macOS/Linux

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

Run the Streamlit application using:

```bash
streamlit run app.py
```

After running the command, Streamlit will start the application and provide a local URL that can be opened in a web browser.

---

## Technologies Used

This project uses the following technologies and libraries:

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- NLTK
- Unidecode
- Joblib

---

## Model Performance

The comparison of the evaluated machine learning models shows that Support Vector Machine provides the best performance for this dataset.

| Model | Accuracy | F1-Score |
|---|---:|---:|
| **Support Vector Machine** | **96.26%** | **96.28%** |
| Logistic Regression | 96.01% | 96.03% |
| Naive Bayes | 90.53% | 90.93% |

The small difference between the SVM and Logistic Regression results indicates that both models perform well. However, SVM achieved the highest Accuracy and F1-Score and was therefore selected as the final model.

---

## Conclusion

This project demonstrates the implementation of a machine learning-based system for detecting online gambling promotion comments. The system combines text preprocessing, Unicode normalization, TF-IDF feature extraction, and Support Vector Machine classification to identify potentially harmful promotional content.

With an Accuracy of **96.26%** and an F1-Score of **96.28%**, the selected SVM model provides strong performance for distinguishing between gambling-related and non-gambling comments.

The Streamlit deployment allows the trained model to be used interactively for real-time comment classification.

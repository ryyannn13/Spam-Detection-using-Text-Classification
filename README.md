# 📧 Spam Detection Using NLP & Naive Bayes Model

This project is a **Spam Detection System** built using **Natural Language Processing (NLP)** and the **Naive Bayes Classifier**.
It classifies emails/text messages as either **spam** or **not spam**.

The project demonstrates text preprocessing, feature extraction using **TF-IDF**, and training a machine learning model to detect spam messages with high accuracy.

---

## 🧠 Project Overview

* **Goal:** Detect whether an SMS message is spam or not.
* **Approach:** Use NLP for preprocessing and a Naive Bayes classifier for prediction.
* **Concepts Used:** Term Frequency, Naïve Bayes, Preprocessing
* **Tools:** Python, Scikit-learn, NLTK
* **Dataset:** `spam.csv`
* **Model:** Trained and saved as `spam_classifier_model.joblib`

---

## ⚙️ Installation and Setup

1. **Clone this repository**

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run on Streamlit**

   ```bash
   streamlit run app.py
   ```

---

## 🧩 How It Works

### 🔹 Data Preprocessing

* Removes punctuation, stopwords, and converts text to lowercase.
* Tokenizes messages and performs stemming or lemmatization.

### 🔹 Feature Extraction

* Converts text into numerical vectors using **TF-IDF** or **CountVectorizer**.

### 🔹 Model Training

* Trains a **Naive Bayes Classifier**.
* Evaluates the model using **accuracy**, **precision**, **recall**, and **confusion matrix**.

### 🔹 Model Saving

* Saves the trained model using **joblib** for later predictions.

---

## 📊 Results

* High accuracy in classifying spam messages.
* Robust performance on unseen data.
* Lightweight and easy to deploy.
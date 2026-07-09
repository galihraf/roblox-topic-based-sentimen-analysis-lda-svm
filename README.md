# 🎮 Topic-Based Sentiment Analysis on Roblox Application Reviews

## 📌 Project Overview
This project presents a comprehensive NLP pipeline designed to extract hidden themes and evaluate user satisfaction from **reviews of the Roblox application**. By integrating **Latent Dirichlet Allocation (LDA)** for unsupervised topic modeling and a **Support Vector Machine (SVM)** for supervised sentiment classification, this system goes beyond traditional sentiment analysis. It maps specific emotional responses (positive/negative) directly to the operational issues discussed by users, providing highly actionable insights for application developers.

**Tech Stack:** Python, Scikit-Learn, NLTK, Sastrawi, Pandas, Machine Learning (SVM), Topic Modeling (LDA), NLP.

## 🎯 Business Value & Objectives
*   **Data-Driven Feedback:** To automatically scrape, clean, and process a massive volume of user-generated reviews into structured data.
*   **Topic Discovery:** To identify the core subjects of user discussions without predefined categories using LDA.
*   **Sentiment Classification:** To accurately classify user sentiment into Positive and Negative categories using SVM.
*   **Actionable Insights:** To cross-reference topics with sentiment, revealing exactly *what* users love and *where* the application fails.

## 📊 Dataset & Preprocessing Pipeline
*   **Data Source:** 40,089 Indonesian-language reviews scraped from the Google Play Store.
*   **Timeframe:** The dataset strictly captures user reviews submitted between **October 7, 2025, and November 7, 2025**.
*   **Ground Truth Labeling:** Sentiment labeling was mapped directly from user-provided star ratings (Ratings 1 & 2 = Negative; Ratings 4 & 5 = Positive; Rating 3 dropped as neutral) to ensure absolute objectivity.
*   **Text Preprocessing:** The raw text underwent rigorous cleaning, case folding, normalization (utilizing a custom dictionary of 4,384 slang/gaming terms), tokenization, stopword removal, and stemming (via Sastrawi).
*   **Feature Extraction:** 
    *   **Bag of Words (BoW):** Matrix of 40,089 x 1,000 features utilized for LDA Topic Modeling.
    *   **TF-IDF:** Matrix of 40,089 x 5,000 features utilized for SVM Classification.

## 🧠 Model Training & Evaluation

### 1. Topic Modeling (Latent Dirichlet Allocation)
Iterative testing was conducted from K=2 to K=10 topics. The optimal model was identified at **K=4** by balancing coherence and perplexity metrics:
*   **Coherence Score:** 0.5547
*   **Perplexity:** 191.57

<img width="989" height="590" alt="Image" src="https://github.com/user-attachments/assets/691b401a-6a2e-4e0c-9f34-52bd92522426" />

**Extracted Topics:**
1.  **Account Issues & Technical Glitches** *(Masalah Akun dan Gangguan Teknis)*: Dominated by terms like *tolong, bug, masuk, akun, hilang*.
2.  **Gameplay Experience & Social Interaction** *(Pengalaman Bermain dan Interaksi Sosial)*: Dominated by terms like *main, seru, map, teman, mabar*.
3.  **Item Features, Avatars & Monetization** *(Fitur Item, Avatar, dan Monetisasi)*: Dominated by terms like *suka, item, beli, baju, ava*.
4.  **App Performance & Network Connection** *(Performa Aplikasi dan Koneksi Jaringan)*: Dominated by terms like *lambat, jaring, wifi, lancar, putus*.

### 2. Sentiment Classification (Support Vector Machine)
A Linear Kernel SVM was trained with `class_weight='balanced'` to counter class imbalance (82.79% Positive vs. 17.21% Negative). Tested across multiple splits, the **70:30 Data Split** yielded the most robust generalization:
#### Classification Report:
| Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- |
| 85.22% | 89% | 85% | 86% |

#### Confusion Matrix
<img width="518" height="393" alt="Image" src="https://github.com/user-attachments/assets/8464940b-2e35-45f4-adca-bc265ab947e4" />

## 📈 Key Findings (Integrated Insights)
<img width="1176" height="690" alt="Image" src="https://github.com/user-attachments/assets/9a37fbe3-d472-4dbd-a110-5ec6312c225d" />

By merging the SVM sentiment predictions with the LDA topic clusters, the system mapped the exact pain points and success drivers of the Roblox app in Indonesia:
*   🟢 **Primary Satisfaction Driver:** The platform excels in social features; Topic 2 (Gameplay & Social) garnered a massive **87.2% Positive Sentiment**.
*   🔴 **Critical Pain Point:** Topic 1 (Account Issues & Technical Glitches) is the major source of user frustration, accumulating the highest dissatisfaction rate at **59.6% Negative Sentiment**. 
*   **Conclusion for Developers:** To improve user retention, immediate engineering priority must be directed toward stabilizing the authentication system, fixing login bugs, and optimizing network stability for average Indonesian internet speeds.

## 📄 Documentation & Resources
*   **Jupyter Notebook:** The complete Python codebase encompassing the KDD methodology (Scraping, Preprocessing, Modeling, Evaluation, and Visualization) is available in [here](roblox-sentiment-analysis-lda-svm.ipynb).
*   **Published Research:** For an in-depth academic breakdown of the methodology, mathematical foundations, and extensive visual maps, please refer to the published journal article.
    *   **DOI:** [Read the full paper here (https://doi.org/10.23960/jitet.v14i2.9336)](https://doi.org/10.23960/jitet.v14i2.9336)
---
*Developed by Galih Rafianto*

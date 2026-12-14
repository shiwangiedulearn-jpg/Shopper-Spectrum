# 🛍️ Shopper Spectrum
### Customer Segmentation and Product Recommendations in E-Commerce

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit-red?logo=streamlit)](https://shopper-spectrum-ecommerce.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-black?logo=github)](https://github.com/shiwangiedulearn-jpg/Shopper-Spectrum)

## 🚀 Live Application

**Try the application:** https://shopper-spectrum-ecommerce.streamlit.app/

## 📌 Project Overview

Shopper Spectrum is a machine learning-based e-commerce analytics application designed to understand customer purchasing behaviour and generate product recommendations.

The project combines customer segmentation using RFM analysis and K-Means clustering with an item-based collaborative filtering recommendation system.

## ✨ Key Features

### 1. Customer Segmentation
- Uses Recency, Frequency, and Monetary (RFM) analysis.
- Applies log transformation and StandardScaler.
- Uses the Elbow Method and Silhouette Score to evaluate cluster numbers.
- Implements K-Means clustering.
- Identifies four customer segments:
  - Recent / New Customers
  - At-Risk / Inactive Customers
  - High-Value Loyal Customers
  - Potential Loyal Customers
- Provides business strategies for each segment.

### 2. Product Recommendation System
- Implements item-based collaborative filtering.
- Creates a Customer-Product interaction matrix.
- Uses cosine similarity to identify similar products.
- Recommends the top five similar products.
- Displays product similarity scores.

## 🧠 Machine Learning Techniques

| Component | Technique |
|---|---|
| Customer Segmentation | RFM Analysis |
| Clustering | K-Means |
| Cluster Evaluation | Elbow Method |
| Cluster Validation | Silhouette Score |
| Feature Transformation | Log Transformation |
| Feature Scaling | StandardScaler |
| Product Recommendation | Item-Based Collaborative Filtering |
| Similarity Measurement | Cosine Similarity |

## 🛠️ Technology Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Sparse Matrix Operations:** SciPy
- **Visualization:** Matplotlib, Seaborn
- **Model Serialization:** Joblib
- **Web Application:** Streamlit

## 📊 Dataset

The project uses the Online Retail dataset containing transaction-level e-commerce information.

Important features include:
- InvoiceNo
- StockCode
- Description
- Quantity
- InvoiceDate
- UnitPrice
- CustomerID
- Country

Data preprocessing includes duplicate removal, handling missing customer IDs, removing cancelled invoices, and filtering invalid quantities and prices.

## 📁 Project Structure

```text
Shopper-Spectrum/
│
├── app.py
├── requirements.txt
│
├── cleaned_retail.csv
├── online_retail.csv
│
├── kmeans.pkl
├── scaler.pkl
├── recommendation_model.pkl
├── product_names.pkl
├── product_sparse.pkl
│
├── customer_segmentation.ipynb
└── data_processing.ipynb
```

## ⚙️ Run Locally

1. Clone the repository:

```bash
git clone https://github.com/shiwangiedulearn-jpg/Shopper-Spectrum.git
```

2. Navigate to the project directory:

```bash
cd Shopper-Spectrum
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## 🎯 Project Objective

The objective is to demonstrate how machine learning can help e-commerce businesses understand customer behaviour, identify valuable customer groups, improve customer engagement, and support product discovery through personalized recommendations.

## 👩‍💻 Author

**Shiwangi**

[GitHub Profile](https://github.com/shiwangiedulearn-jpg)

---

⭐ If you find this project interesting, consider giving the repository a star!
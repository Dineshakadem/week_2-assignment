# 💳 Credit Approval Prediction System — *LoanLogic*

### 📘 Overview
**LoanLogic** is a machine learning project that predicts **whether a credit application will be approved or denied** based on applicant information such as income, credit score, employment, and previous defaults.

This system uses a **Logistic Regression** model wrapped in a robust **scikit-learn pipeline**, performing full data preprocessing, exploratory analysis, model training, evaluation, and visualization.

---
kaggle dataset link : **https://www.kaggle.com/datasets/samuelcortinhas/credit-card-approval-clean-data**

## 🧠 Key Features
✅ Automatic detection of target column (`Approved`, `Label`, etc.)  
✅ Complete preprocessing pipeline (imputation, encoding, scaling)  
✅ Exploratory Data Analysis (EDA) with 10+ plots  
✅ Threshold optimization (selects best F1 score)  
✅ Saves trained model & feature coefficients with odds ratios  
✅ Generates **interactive visualizations** and **PPT-ready figures**

---

## 🗂️ Project Structure

Credit Approval Prediction System/
│
├── data/
│ └── clean_dataset.csv # cleaned credit dataset
│
├── figures/ # generated plots and reports
│ ├── numeric_histograms.png
│ ├── numeric_correlation_matrix.png
│ ├── plot_histograms_top_numeric.png
│ ├── plot_boxplot_debt_by_approved.png
│ ├── plot_approval_rate_by_industry.png
│ ├── plot_scatter_creditscore_income.png
│ ├── plot_roc_curve_display.png
│ ├── plot_precision_recall_display.png
│ ├── plot_top10_coefficients.png
│ ├── plot_correlation_heatmap.png
│ └── coefficients_odds_ratios.csv
│
├── models/
│ └── logreg_model.joblib # saved trained pipeline
│
├── src/
│ ├── main.py # main training + evaluation pipeline
│ └── plots.py (optional) # optional separate plotting script
│
├── .gitignore
└── README.md


---

## ⚙️ Setup & Installation

### 🧩 Requirements
Make sure Python ≥ 3.8 is installed. Then run:

```bash
pip install numpy pandas scikit-learn matplotlib joblib
🖥️ Run Instructions

Clone or copy this project folder.

Place your dataset as:

data/clean_dataset.csv


1. Activate your virtual environment (if any):
   python -m venv .venv
   .venv\Scripts\activate      # Windows

2.pip install -r requirements.txt   

Run the project:

3. python src/main.py


You will see EDA summaries, model evaluation metrics, and a set of plots displayed and saved to the figures/ directory.

📊 Exploratory Data Analysis (EDA)

EDA highlights are automatically generated and saved:

Plot	Description
🧱 numeric_histograms.png	Distribution of all numeric features
🔗 numeric_correlation_matrix.png	Correlation matrix of numeric variables
📈 plot_histograms_top_numeric.png	First six numeric feature histograms
📦 plot_boxplot_debt_by_approved.png	Boxplot: Debt vs Approval Status
🏭 plot_approval_rate_by_industry.png	Approval rate by Industry
💰 plot_scatter_creditscore_income.png	Income vs CreditScore colored by approval
📉 plot_roc_curve_display.png	ROC curve for model performance
🪜 plot_precision_recall_display.png	Precision–Recall trade-off
⚖️ plot_top10_coefficients.png	Most influential model features
🧮 plot_correlation_heatmap.png	Full correlation heatmap

🤖 Model Overview
Step	Description
Imputation	Numeric: median, Categorical: most frequent
Scaling	StandardScaler on numeric features
Encoding	OneHotEncoder on categorical features
Classifier	LogisticRegression (auto-balances if needed)
Evaluation	Accuracy, Precision, Recall, F1, ROC-AUC
Thresholding	Chooses F1-optimal cutoff


🧾 Example Output Summary
=== Evaluation (threshold=0.5) ===
Confusion matrix:
 [[68  9]
 [ 8 53]]
Accuracy: 0.8768
Precision: 0.8548
Recall: 0.8689
F1-score: 0.8618
ROC-AUC: 0.9602

Best threshold: 0.180 (F1=0.8971)
Accuracy: 0.8986 | Recall: 1.0000 | Precision: 0.8133 | ROC-AUC: 0.9602

📈 Top Predictive Features (Positive Impact)
Feature	Coefficient	Odds Ratio
PriorDefault	+1.49	4.45
Income	+1.46	4.33
Industry__Utilities	+1.39	4.04
Citizen__Temporary	+0.91	2.49
BankCustomer	+0.86	2.38
CreditScore	+0.56	1.75

Interpretation:
Applicants with higher income, no prior default, utility/IT jobs, and bank accounts are more likely to be approved.

🚫 Negative Predictors (Decrease Approval Odds)
Feature	Coefficient	Odds Ratio
Industry__Healthcare	-1.14	0.32
Industry__ConsumerDiscretionary	-0.64	0.53
Married	-0.58	0.56
Citizen__ByBirth	-0.57	0.56
Ethnicity__Latino	-0.50	0.60


🧮 Threshold Optimization

Default threshold (0.5) → balanced precision/recall

Optimal threshold (0.18) → highest F1-score

Adjust based on your business goal:

Increase threshold → fewer false approvals

Decrease threshold → fewer missed good customers

🧰 Outputs
File	Description
models/logreg_model.joblib	Saved trained Logistic Regression pipeline
figures/*.png	Visual reports (EDA, evaluation, feature importance)
figures/coefficients_odds_ratios.csv	Detailed feature coefficients and odds ratios

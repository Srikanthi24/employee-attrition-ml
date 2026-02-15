\# Employee Attrition Prediction using Machine Learning



\## 1. Problem Statement



The objective of this project is to build multiple machine learning classification models to predict whether an employee is likely to leave the organization (Attrition) based on demographic, job-related, and performance-related attributes.



Employee attrition prediction helps organizations take proactive measures to improve employee retention and reduce hiring and training costs.



---



\## 2. Dataset Description



The dataset used in this project is the IBM HR Analytics Employee Attrition \& Performance dataset.



\- Total Records: 1470

\- Total Features (after preprocessing): 44

\- Target Variable: Attrition (1 = Yes, 0 = No)

\- No missing values in dataset

\- Categorical features were converted using One-Hot Encoding



Key features include:

\- Age

\- MonthlyIncome

\- Department

\- JobRole

\- JobSatisfaction

\- YearsAtCompany

\- OverTime

\- DistanceFromHome

\- etc.



---



\## 3. Machine Learning Models Implemented



The following classification models were implemented:



1\. Logistic Regression

2\. Decision Tree Classifier

3\. K-Nearest Neighbor (KNN)

4\. Naive Bayes (Gaussian)

5\. Random Forest (Ensemble Model)

6\. XGBoost (Ensemble Model)



---



\## 4. Evaluation Metrics



Each model was evaluated using:



\- Accuracy

\- AUC Score

\- Precision

\- Recall

\- F1 Score

\- Matthews Correlation Coefficient (MCC)



---



\## 5. Model Comparison Table



| Model | Accuracy | AUC | Precision | Recall | F1 | MCC |

|-------|----------|-----|----------|--------|----|-----|

| Logistic Regression | 0.8605 | 0.8079 | 0.6153 | 0.3404 | 0.4383 | 0.3871 |

| Decision Tree | 0.7585 | 0.5978 | 0.2931 | 0.3617 | 0.3238 | 0.1802 |

| KNN | 0.8469 | 0.6361 | 0.6250 | 0.1063 | 0.1818 | 0.2122 |

| Naive Bayes | 0.6156 | 0.6956 | 0.2500 | 0.7021 | 0.3687 | 0.2220 |

| Random Forest | 0.8333 | 0.7888 | 0.4167 | 0.1063 | 0.1694 | 0.1445 |

| XGBoost | 0.8503 | 0.7598 | 0.5789 | 0.2340 | 0.3333 | 0.3006 |



---



\## 6. Observations



\- Logistic Regression achieved the highest overall accuracy and balanced performance among all models.

\- Random Forest and XGBoost performed well but had lower recall for attrition detection.

\- Naive Bayes showed high recall but lower precision and accuracy.

\- Decision Tree and KNN showed comparatively weaker performance.

\- The dataset is slightly imbalanced, which affects recall performance for attrition cases.



Overall, Logistic Regression performed best for this dataset.




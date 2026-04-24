# Breast Cancer Classification using basic ML algorithm

#### Overview of the Project:

In this mini project, I applied machine learning models on the Breast Cancer Wisconsin dataset to classify breast tumors as ""malignant"" or ""benign"".
The goal is to explore model performance, compare different approaches and understand basic experimental workflows used in ML research.


### Main Objectives:
1) Implement baseline and non-linear models
2) Perform data preprocessing and normalization
3) Evaluate models using standard metrics
4) Compare performance and analyze results


### Models that I Used:
1) Logistic Regression (Baseline)
2) K-Nearest Neighbors (KNN)


### Dataset:
1) Source: 'sklearn.datasets.load_breast_cancer'
2) Features: 30 numeric features computed from images
3) Target:
  i) 0 = malignant
  ii) 1 = benign


### Methodology:
1. Data loading
2. Train-test split (80/20)
3. Feature scaling using StandardScaler
4. Model training
5. Evaluation using:
   - Accuracy
   - Confusion Matrix


### Results:

| Model               | Accuracy    |
|---------------------|-------------|
| Logistic Regression | 97.36%      |
| KNN                 | 94.73%      |



### Sample Output:

Confusion Matrix (Logistic Regression): 
[[41  2]
 [ 1 70]]

Confusion Matrix (KNN):
[[40  3]
 [ 3 68]]


### Key Observations
1) Performance of the Logistic Regression is stronger on structured data
2) KNN is sensitive to feature scaling and distance metrics
3) Proper data preprocessing significantly impacts the overall performance


### How to Run:

1. Clone the repository
2. Install dependencies
3. Run the script


### Future Improvements:
1) Add Decision Tree / Random Forest
2) Hyperparameter tuning
3) Cross-validation
4) Try Neural Networks
5) Apply to other medical datasets


### Author
Sharmila Dev Nath

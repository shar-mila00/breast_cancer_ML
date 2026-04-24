from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


def main():
    # Load dataset
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Logistic Regression
    lr = LogisticRegression(max_iter=5000)
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)

    # KNN
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    y_pred_knn = knn.predict(X_test)

    # Results
    print("=== Results ===\n")

    print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))
    print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))

    print("\nConfusion Matrix (Logistic Regression):")
    print(confusion_matrix(y_test, y_pred_lr))

    print("\nConfusion Matrix (KNN):")
    print(confusion_matrix(y_test, y_pred_knn))


if __name__ == "__main__":
    main()
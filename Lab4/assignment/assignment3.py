from data_preprocess import get_data
from svm import SVM

if __name__ == "__main__":
    X_train, y_train = get_data("train")
    X_test, y_test = get_data("test")

    model = SVM(C=1.0, epochs=20, lr=1e-5)
    model.fit(X_train, y_train)

    precision, recall, f1 = model.evaluate(X_test, y_test)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
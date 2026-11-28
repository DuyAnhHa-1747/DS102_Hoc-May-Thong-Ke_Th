import time
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_score, recall_score, f1_score

from data_preprocess import get_data
from svm import SVM


def evaluate_predictions(y_true, y_pred):
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return precision, recall, f1


if __name__ == "__main__":
    X_train, y_train = get_data("train")
    X_test, y_test = get_data("test")

    start = time.time()
    custom_svm = SVM(C=1.0, epochs=20, lr=1e-5, random_state=42)
    custom_svm.fit(X_train, y_train)
    custom_time = time.time() - start
    custom_p, custom_r, custom_f1 = custom_svm.evaluate(X_test, y_test)

    start = time.time()
    sklearn_svm = LinearSVC(C=1.0, max_iter=1000, random_state=42)
    sklearn_svm.fit(X_train, y_train)
    sklearn_time = time.time() - start
    y_pred_sklearn = sklearn_svm.predict(X_test)
    sk_p, sk_r, sk_f1 = evaluate_predictions(y_test, y_pred_sklearn)

    print(f"{'Model':<25} | {'Precision':>9} | {'Recall':>9} | {'F1-score':>9} | {'Time (s)':>9}")
    print("-" * 73)
    print(f"{'NumPy SGD SVM':<25} | {custom_p:>9.4f} | {custom_r:>9.4f} | {custom_f1:>9.4f} | {custom_time:>9.2f}")
    print(f"{'sklearn LinearSVC':<25} | {sk_p:>9.4f} | {sk_r:>9.4f} | {sk_f1:>9.4f} | {sklearn_time:>9.2f}")

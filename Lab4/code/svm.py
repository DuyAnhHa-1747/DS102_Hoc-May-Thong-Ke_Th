import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score


class SVM:
    def __init__(self, C: float = 1.0, epochs: int = 100, lr: float = 1e-5, random_state: int = 42):
        self.C = C
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        X: (N, d)
        y: (N, )
        """
        N, d = X.shape
        self.w = np.zeros((d, ), dtype=np.float64)
        self.b = 0.0
        rng = np.random.default_rng(self.random_state)

        for epoch in range(self.epochs):
            indices = rng.permutation(N)
            for i in indices:
                x_i = X[i] # (d, )
                a_i = y[i]
                score = float(x_i @ self.w + self.b)

                if a_i * score >= 1.0:
                    delta_w = self.w
                    delta_b = 0.0
                else:
                    delta_w = self.w - self.C * a_i * x_i
                    delta_b = -self.C * a_i

                self.w -= self.lr * delta_w
                self.b -= self.lr * delta_b

    def evaluate(self, X: np.ndarray, y_true: np.ndarray):
        y_predict = self.predict(X)
        precision = precision_score(y_true, y_predict, zero_division=0)
        recall = recall_score(y_true, y_predict, zero_division=0)
        f1 = f1_score(y_true, y_predict, zero_division=0)
        return precision, recall, f1

    def decision_function(self, X: np.ndarray):
        """
        X: (N, d)
        """
        return X @ self.w + self.b # (N, )

    def loss_fn(self, X: np.ndarray, y_true: np.ndarray):
        scores = self.decision_function(X)
        hinge = np.maximum(0.0, 1.0 - y_true * scores)
        return float(0.5 * (self.w @ self.w) + self.C * hinge.sum())

    def predict(self, X: np.ndarray):
        """
        X: (N, d)
        """
        y = self.decision_function(X) # (N, )
        y = np.where(y >= 0, 1, -1)

        return y
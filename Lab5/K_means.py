import numpy as np


class KMeans:

    def __init__(self, n_clusters: int = 3, max_iter: int = 100, tol: float = 1e-6, random_state: int = 42):
        self.K = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.mu = None       # (K, D) - tâm các cụm (mu_k)
        self.r = None        # (N, K) - ma trận chỉ báo (r_{nk})
        self.labels = None   # (N, )  - nhãn cụm của từng điểm
        self.losses = []     # lịch sử giá trị hàm mục tiêu J

    def _e_step(self, X: np.ndarray):
        N = X.shape[0]
        dists_sq = np.sum((X[:, np.newaxis, :] - self.mu[np.newaxis, :, :]) ** 2, axis=2)
        labels = np.argmin(dists_sq, axis=1)

        r = np.zeros((N, self.K), dtype=float)
        r[np.arange(N), labels] = 1.0

        J = float(np.sum(r * dists_sq))
        return r, labels, J

    def _m_step(self, X: np.ndarray, r: np.ndarray) -> np.ndarray:
        new_mu = self.mu.copy()
        for k in range(self.K):
            count_k = np.sum(r[:, k])
            if count_k > 0:
                new_mu[k] = np.sum(r[:, k:k + 1] * X, axis=0) / count_k
        return new_mu

    def fit(self, X: np.ndarray):
        N, D = X.shape
        rng = np.random.default_rng(self.random_state)

        indices = rng.choice(N, size=self.K, replace=False)
        self.mu = X[indices].astype(float)
        self.losses = []

        for _ in range(self.max_iter):
            r, labels, J = self._e_step(X)
            self.losses.append(J)

            new_mu = self._m_step(X, r)
            shift = np.linalg.norm(new_mu - self.mu)
            self.mu = new_mu

            if shift <= self.tol:
                break

        self.r, self.labels, final_J = self._e_step(X)
        self.losses.append(final_J)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        _, labels, _ = self._e_step(X)
        return labels

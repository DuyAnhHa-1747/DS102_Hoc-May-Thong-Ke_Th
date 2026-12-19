import numpy as np


class GMM:

    def __init__(self, n_components: int = 3, max_iter: int = 100, tol: float = 1e-4, reg_covar: float = 1e-6, random_state: int = 42):
        self.K = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state

        self.pi = None         
        self.mu = None         
        self.sigma = None      
        self.log_likelihoods = []

    def _log_gaussian(self, X: np.ndarray, mu_k: np.ndarray, sigma_k: np.ndarray) -> np.ndarray:
        D = X.shape[1]
        cov = sigma_k + self.reg_covar * np.eye(D)
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            cov = cov + 1e-3 * np.eye(D)
            _, logdet = np.linalg.slogdet(cov)

        diff = X - mu_k  
        inv_cov = np.linalg.inv(cov)
        maha = np.sum((diff @ inv_cov) * diff, axis=1) 
        return -0.5 * (D * np.log(2.0 * np.pi) + logdet + maha)

    def _e_step(self, X: np.ndarray):
        N = X.shape[0]
        log_weighted = np.zeros((N, self.K))
        for k in range(self.K):
            log_pi = np.log(np.clip(self.pi[k], 1e-12, None))
            log_weighted[:, k] = log_pi + self._log_gaussian(X, self.mu[k], self.sigma[k])

        max_log = np.max(log_weighted, axis=1, keepdims=True)
        log_norm = max_log + np.log(np.sum(np.exp(log_weighted - max_log), axis=1, keepdims=True))
        gamma = np.exp(log_weighted - log_norm)
        log_likelihood = float(np.sum(log_norm))
        return gamma, log_likelihood

    def _m_step(self, X: np.ndarray, gamma: np.ndarray):
        N, D = X.shape
        N_k = np.sum(gamma, axis=0) + 1e-12  # (K, )

        self.mu = (gamma.T @ X) / N_k[:, np.newaxis]

        for k in range(self.K):
            diff = X - self.mu[k]
            self.sigma[k] = (gamma[:, k:k + 1] * diff).T @ diff / N_k[k] + self.reg_covar * np.eye(D)

        self.pi = N_k / N

    def log_likelihood(self, X: np.ndarray) -> float:
        _, ll = self._e_step(X)
        return ll

    def fit(self, X: np.ndarray):
        """
        X: (N, D)
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, np.newaxis]

        N, D = X.shape
        rng = np.random.default_rng(self.random_state)

        indices = rng.choice(N, size=self.K, replace=False)
        self.mu = X[indices].copy()
        cov_init = np.cov(X, rowvar=False)
        if D == 1:
            cov_init = np.array([[float(cov_init)]])
        self.sigma = np.array([cov_init + self.reg_covar * np.eye(D) for _ in range(self.K)])
        self.pi = np.full(self.K, 1.0 / self.K)

        old_ll = self.log_likelihood(X)
        self.log_likelihoods = [old_ll]

        for _ in range(self.max_iter):
            gamma, _ = self._e_step(X)
            self._m_step(X, gamma)
            new_ll = self.log_likelihood(X)
            self.log_likelihoods.append(new_ll)

            if abs(new_ll - old_ll) <= self.tol:
                break
            old_ll = new_ll

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, np.newaxis]
        gamma, _ = self._e_step(X)
        return gamma

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

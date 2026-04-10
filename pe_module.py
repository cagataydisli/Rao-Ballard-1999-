"""
Predictive Estimator (PE) Modülü.
Rao & Ballard (1999), Fig 1b ve Methods bölümü.

Her PE modülü şunları içerir:
- r: nöron yanıtları (katsayılar, internal estimate)
- U: baz vektör matrisi (sinaptik ağırlıklar)
- Tahmin hesaplama: f(Ur)
- Hata hesaplama: I - f(Ur)
- r güncelleme: Denklem 7/8
- U güncelleme: Denklem 9
"""

import numpy as np
import config


class PEModule:
    def __init__(self, input_dim, num_neurons, alpha=1.0, activation="linear",
                 prior="gaussian", rng=None):
        """
        Args:
            input_dim: Girdi boyutu (Level-1 için 256 = 16×16)
            num_neurons: Bu modüldeki nöron sayısı (r'nin boyutu)
            alpha: Prior dağılımı sabiti
            activation: "linear" veya "tanh"
            prior: "gaussian" veya "kurtotic"
        """
        if rng is None:
            rng = np.random.RandomState()

        self.input_dim = input_dim
        self.num_neurons = num_neurons
        self.alpha = alpha
        self.activation = activation
        self.prior = prior

        # U: baz vektör matrisi (input_dim × num_neurons)
        # Her sütun bir baz vektörü (nöronun receptive field'ı)
        self.U = rng.randn(input_dim, num_neurons) * 0.1
        # Sütunları normalize et
        self._normalize_columns()

        # r: nöron yanıtları
        self.r = np.zeros(num_neurons)

        # r_td: üst seviyeden gelen top-down tahmin
        self.r_td = np.zeros(num_neurons)

    def _normalize_columns(self):
        """U sütunlarını birim norma normalize et."""
        norms = np.linalg.norm(self.U, axis=0, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        self.U = self.U / norms

    def f(self, x):
        """Aktivasyon fonksiyonu f(x)."""
        if self.activation == "linear":
            return x
        elif self.activation == "tanh":
            return np.tanh(x)

    def f_deriv(self, x):
        """∂f/∂x — aktivasyon fonksiyonunun türevi.
        Denklem 7'deki ∂f^T/∂x terimi için gerekli."""
        if self.activation == "linear":
            return np.ones_like(x)
        elif self.activation == "tanh":
            return 1.0 - np.tanh(x) ** 2

    def g_prime(self, r):
        """Prior dağılımının türevi g'(r).
        Gaussian: g'(r_i) = 2α·r_i
        Kurtotic: g'(r_i) = 2α·r_i / (1 + r_i²)"""
        if self.prior == "gaussian":
            return 2.0 * self.alpha * r
        elif self.prior == "kurtotic":
            return 2.0 * self.alpha * r / (1.0 + r ** 2)

    def compute_prediction(self):
        """f(Ur) — bu modülün alt seviyeye gönderdiği tahmin."""
        return self.f(self.U @ self.r)

    def compute_error(self, I):
        """I - f(Ur) — bottom-up residual error."""
        return I - self.compute_prediction()

    def reset_r(self, rng=None):
        """r'yi sıfırla (yeni girdi için)."""
        if rng is not None:
            self.r = rng.randn(self.num_neurons) * 0.01
        else:
            self.r = np.zeros(self.num_neurons)

    def update_r(self, I, r_td=None, dt=None):
        """Denklem 7:

        dr/dt = k1/2 · U^T · (∂f^T/∂x) · (I - f(Ur))
              + k1/σ_td² · (r_td - r)
              - k1/2 · g'(r)

        NOT: Denklem 8'deki W·r terimi AYRI bir terim değil —
        U^T·(I - Ur) = U^T·I - W·r olarak açılımın bir parçası.
        Dolayısıyla Terim 1 zaten lateral inhibition'ı içeriyor.

        Args:
            I: Girdi vektörü (bu seviyenin girdisi)
            r_td: Top-down tahmin (üst seviyeden). None ise kullanılmaz.
            dt: Adım büyüklüğü. None ise config'den alınır.
        """
        if dt is None:
            dt = config.INFERENCE_DT

        k1 = config.K1
        sigma_td_sq = config.SIGMA_TD_SQ

        # x = U·r
        x = self.U @ self.r

        # Bottom-up hata: I - f(Ur)
        error = I - self.f(x)

        # ∂f^T/∂x
        df_dx = self.f_deriv(x)

        # Terim 1: Bottom-up gradient (lateral inhibition dahil)
        # k1/2 · U^T · diag(∂f/∂x) · error
        term1 = (k1 / 2.0) * (self.U.T @ (df_dx * error))

        # Terim 2: Top-down hata
        if r_td is not None:
            self.r_td = r_td
            term2 = (k1 / sigma_td_sq) * (r_td - self.r)
        else:
            term2 = 0.0

        # Terim 3: Prior decay
        term3 = (k1 / 2.0) * self.g_prime(self.r)

        # dr/dt
        dr = term1 + term2 - term3

        # Euler integrasyonu
        self.r = self.r + dt * dr

        return error

    def update_U(self, I, k2=None):
        """Denklem 9 — Hebbian sinaptik öğrenme:

        dU/dt = (k2/2) · (∂f^T/∂x) · (I - f(Ur)) · r^T - k2 · λ · U

        Args:
            I: Girdi vektörü
            k2: Öğrenme oranı. None ise config'den alınır.
        """
        if k2 is None:
            k2 = config.K2_INIT

        x = self.U @ self.r
        error = I - self.f(x)
        df_dx = self.f_deriv(x)

        # Hebbian term: (k2/2) · (∂f/∂x ⊙ error) · r^T
        # Weight decay: k2 · λ · U
        dU = (k2 / 2.0) * np.outer(df_dx * error, self.r) - k2 * config.LAMBDA * self.U

        self.U = self.U + dU

    def infer_closed_form(self, I, r_td=None):
        """Linear+Gaussian durumda analitik çözüm.
        Denklem 7'den dr/dt=0 koşulu:
            (1/2) U^T U r + (1/σ_td² + α) r = (1/2) U^T I + (1/σ_td²) r_td
        """
        assert self.activation == "linear" and self.prior == "gaussian"
        UtU = self.U.T @ self.U  # (N, N)
        UtI = self.U.T @ I       # (N,)

        if r_td is None:
            # L1-only: r* = (U^T U + 2α I)^-1 U^T I
            A = UtU + 2.0 * self.alpha * np.eye(self.num_neurons)
            b = UtI
        else:
            self.r_td = r_td
            inv_std = 1.0 / config.SIGMA_TD_SQ
            A = 0.5 * UtU + (inv_std + self.alpha) * np.eye(self.num_neurons)
            b = 0.5 * UtI + inv_std * r_td

        self.r = np.linalg.solve(A, b)
        return I - self.f(self.U @ self.r)

    def equalize_variance(self):
        """U sütunlarının varyansını eşitle.
        Makale: 'the gain of each basis vector in U was adapted so as to
        maintain equal variance on each r_j'"""
        norms = np.linalg.norm(self.U, axis=0, keepdims=True)
        mean_norm = np.mean(norms)
        if mean_norm > 1e-10:
            self.U = self.U * (mean_norm / np.maximum(norms, 1e-10))

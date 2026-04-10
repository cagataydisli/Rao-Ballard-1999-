"""
Hiyerarşik Predictive Coding Ağı.
Rao & Ballard (1999), Fig 1c.

3 seviyeli hiyerarşi:
- Level 0: Girdi görüntü patch'leri (3 adet 16×16)
- Level 1: 3 PE modülü (her biri 32 nöron)
- Level 2: 1 PE modülü (128 nöron), 3 Level-1 modülünün çıktılarını birleştirir
"""

import numpy as np
from pe_module import PEModule
import config


class HierarchicalNetwork:
    def __init__(self, activation="linear", prior="gaussian", seed=42):
        """
        Args:
            activation: "linear" veya "tanh"
            prior: "gaussian" veya "kurtotic"
            seed: Rastgele tohum
        """
        self.rng = np.random.RandomState(seed)
        self.activation = activation
        self.prior = prior

        # --- Level 1: 3 PE modülü ---
        self.level1_modules = []
        for _ in range(config.NUM_LEVEL1_MODULES):
            module = PEModule(
                input_dim=config.INPUT_DIM_L1,     # 256
                num_neurons=config.NUM_NEURONS_L1,  # 32
                alpha=config.ALPHA_L1,
                activation=activation,
                prior=prior,
                rng=self.rng
            )
            self.level1_modules.append(module)

        # --- Level 2: 1 PE modülü ---
        # Level 2 girdi boyutu = 3 modül × 32 nöron = 96
        level2_input_dim = config.NUM_LEVEL1_MODULES * config.NUM_NEURONS_L1
        self.level2_module = PEModule(
            input_dim=level2_input_dim,              # 96
            num_neurons=config.NUM_NEURONS_L2,       # 128
            alpha=config.ALPHA_L2,
            activation=activation,
            prior=prior,
            rng=self.rng
        )

        # Öğrenme oranı
        self.k2 = config.K2_INIT
        self.train_step_count = 0

    def reset_activities(self):
        """Tüm nöron aktivitelerini sıfırla (yeni girdi için)."""
        for module in self.level1_modules:
            module.reset_r(rng=self.rng)
        self.level2_module.reset_r(rng=self.rng)

    def inference(self, input_patches, num_steps=None, record_errors=False):
        """Verilen girdi için r'leri yakınsama noktasına getir.

        Makale: 'the prediction and error-correction cycles occur concurrently
        throughout the hierarchy'

        Args:
            input_patches: 3 elemanlı tuple/list, her biri (256,) vektör
            num_steps: İterasyon sayısı
            record_errors: True ise her adımdaki hataları kaydet

        Returns:
            error_history: (record_errors=True ise) her adımdaki hata listesi
        """
        if num_steps is None:
            num_steps = config.INFERENCE_STEPS

        self.reset_activities()

        error_history = [] if record_errors else None

        for step in range(num_steps):
            # --- Level 2 → Level 1: Top-down tahmin (feedback) ---
            # Level 2'nin tahmini: f(U2 · r2)
            level2_prediction = self.level2_module.compute_prediction()

            # Bu tahmini 3 parçaya böl (her Level-1 modülü için)
            n = config.NUM_NEURONS_L1  # 32
            for i, module in enumerate(self.level1_modules):
                r_td_i = level2_prediction[i * n:(i + 1) * n]
                module.r_td = r_td_i

            # --- Level 1: r güncelleme ---
            level1_errors = []
            for i, module in enumerate(self.level1_modules):
                error = module.update_r(
                    I=input_patches[i],
                    r_td=module.r_td
                )
                level1_errors.append(error)

            # --- Level 1 → Level 2: Feedforward (r yanıtları) ---
            # Level 2'nin girdisi = tüm Level-1 modüllerinin r'leri birleştirilmiş
            level2_input = np.concatenate([m.r for m in self.level1_modules])

            # --- Level 2: r güncelleme ---
            # Level 2 için top-down tahmin yok (en üst seviye)
            self.level2_module.update_r(
                I=level2_input,
                r_td=None
            )

            if record_errors:
                total_error = sum(np.sum(e**2) for e in level1_errors)
                error_history.append(total_error)

        return error_history

    def inference_l1_only(self, input_patches, num_steps=None):
        """Sadece Level-1 inference (Level-2 feedback olmadan).
        Faz 1 eğitimi için: Level-1 baz vektörlerini öğren.

        Makale: 'Level-1 basis vectors were learned first'
        """
        if num_steps is None:
            num_steps = config.INFERENCE_STEPS

        # Sadece Level-1 r'leri sıfırla
        for module in self.level1_modules:
            module.reset_r(rng=self.rng)

        for step in range(num_steps):
            # Top-down yok — sadece bottom-up
            for i, module in enumerate(self.level1_modules):
                module.update_r(I=input_patches[i], r_td=None)

    def train_step_l1_fast(self, input_patches):
        """Hızlı Faz 1 eğitimi: closed-form inference (linear+gaussian).
        L1 modülleri bağımsız olduğundan (L2 yok), her biri analitik çözülür.
        """
        for i, module in enumerate(self.level1_modules):
            module.infer_closed_form(input_patches[i], r_td=None)
            module.update_U(input_patches[i], k2=self.k2)
            module.equalize_variance()

        self.train_step_count += 1
        if self.train_step_count % config.K2_DECAY_INTERVAL == 0:
            self.k2 /= config.K2_DECAY_FACTOR

    def train_step_l2_fast(self, input_patches):
        """Hızlı Faz 2: L1 dondurulmuş, L2 closed-form ile eğit.
        Hiyerarşide L1 ve L2 çiftli, bu yüzden 5 alternatif adım."""
        # L1'i ilk tahmine göre ilkle (top-down sıfır)
        for i, module in enumerate(self.level1_modules):
            module.infer_closed_form(input_patches[i], r_td=None)

        # Level 2 ilk çözüm
        level2_input = np.concatenate([m.r for m in self.level1_modules])
        self.level2_module.infer_closed_form(level2_input, r_td=None)

        # Alternatif güncellemeler (hızlı yakınsama)
        for _ in range(5):
            level2_pred = self.level2_module.compute_prediction()
            n = config.NUM_NEURONS_L1
            for i, module in enumerate(self.level1_modules):
                r_td_i = level2_pred[i * n:(i + 1) * n]
                module.infer_closed_form(input_patches[i], r_td=r_td_i)
            level2_input = np.concatenate([m.r for m in self.level1_modules])
            self.level2_module.infer_closed_form(level2_input, r_td=None)

        # Sadece L2 U güncelle
        level2_input = np.concatenate([m.r for m in self.level1_modules])
        self.level2_module.update_U(level2_input, k2=self.k2)
        self.level2_module.equalize_variance()

        self.train_step_count += 1
        if self.train_step_count % config.K2_DECAY_INTERVAL == 0:
            self.k2 /= config.K2_DECAY_FACTOR

    def train_step_l1(self, input_patches):
        """Faz 1 eğitim adımı: Sadece Level-1 U güncelle.

        Makale: 'Level-1 basis vectors were learned first'
        """
        # 1. Level-1-only inference (feedback yok)
        self.inference_l1_only(input_patches)

        # 2. Sadece Level 1 U güncelleme
        for i, module in enumerate(self.level1_modules):
            module.update_U(input_patches[i], k2=self.k2)

        # 3. Varyans eşitleme
        for module in self.level1_modules:
            module.equalize_variance()

        # 4. k2 decay
        self.train_step_count += 1
        if self.train_step_count % config.K2_DECAY_INTERVAL == 0:
            self.k2 /= config.K2_DECAY_FACTOR

    def train_step_l2(self, input_patches):
        """Faz 2 eğitim adımı: Level-1 dondur, Level-2 U güncelle.

        Makale: 'followed by the level-2 basis vectors'
        """
        # 1. Tam inference (Level-1 r'leri güncelle ama U'yu değiştirme)
        self.inference(input_patches)

        # 2. Sadece Level 2 U güncelleme
        level2_input = np.concatenate([m.r for m in self.level1_modules])
        self.level2_module.update_U(level2_input, k2=self.k2)

        # 3. Varyans eşitleme (sadece L2)
        self.level2_module.equalize_variance()

        # 4. k2 decay
        self.train_step_count += 1
        if self.train_step_count % config.K2_DECAY_INTERVAL == 0:
            self.k2 /= config.K2_DECAY_FACTOR

    def train_step(self, input_patches):
        """Eşzamanlı eğitim adımı (eski yöntem, geriye uyumluluk)."""
        self.inference(input_patches)

        for i, module in enumerate(self.level1_modules):
            module.update_U(input_patches[i], k2=self.k2)

        level2_input = np.concatenate([m.r for m in self.level1_modules])
        self.level2_module.update_U(level2_input, k2=self.k2)

        for module in self.level1_modules:
            module.equalize_variance()
        self.level2_module.equalize_variance()

        self.train_step_count += 1
        if self.train_step_count % config.K2_DECAY_INTERVAL == 0:
            self.k2 /= config.K2_DECAY_FACTOR

    def get_level1_receptive_fields(self, module_idx=0):
        """Level-1 modülünün U matrisini döndür (RF görselleştirme için)."""
        return self.level1_modules[module_idx].U.copy()

    def get_level2_receptive_fields(self):
        """Level-2 modülünün U matrisini döndür."""
        return self.level2_module.U.copy()

    def inference_with_feedback_control(self, input_patches, num_steps=None,
                                        use_feedback=True):
        """Feedback açık/kapalı inference (Fig 5 deneyi için).

        Args:
            use_feedback: False ise Level 2 → Level 1 feedback kesilir
        """
        if num_steps is None:
            num_steps = config.INFERENCE_STEPS

        self.reset_activities()

        for step in range(num_steps):
            if use_feedback:
                level2_prediction = self.level2_module.compute_prediction()
                n = config.NUM_NEURONS_L1
                for i, module in enumerate(self.level1_modules):
                    module.r_td = level2_prediction[i * n:(i + 1) * n]
            else:
                for module in self.level1_modules:
                    module.r_td = np.zeros(config.NUM_NEURONS_L1)

            for i, module in enumerate(self.level1_modules):
                r_td = module.r_td if use_feedback else None
                module.update_r(I=input_patches[i], r_td=r_td)

            level2_input = np.concatenate([m.r for m in self.level1_modules])
            self.level2_module.update_r(I=level2_input, r_td=None)

    def get_error_responses(self, input_patches, module_idx=1, use_feedback=True,
                            num_steps=None):
        """Belirli bir Level-1 modülünün error-detecting nöron yanıtlarını döndür.
        Endstopping ve extra-classical RF deneyleri için.

        Returns:
            error: (input_dim,) boyutunda hata vektörü
            r: (num_neurons,) boyutunda nöron yanıtları
            r_td: (num_neurons,) boyutunda top-down tahmin
        """
        self.inference_with_feedback_control(input_patches,
                                             num_steps=num_steps,
                                             use_feedback=use_feedback)

        module = self.level1_modules[module_idx]
        error = module.compute_error(input_patches[module_idx])
        return error, module.r.copy(), module.r_td.copy()

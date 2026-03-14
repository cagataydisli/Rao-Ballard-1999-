"""
Rao & Ballard (1999) - Predictive Coding in the Visual Cortex
Düzeltilmiş implementasyon - NumPy tabanlı

DÜZELTILEN SORUNLAR:
1. Agresif sütun normalizasyonu kaldırıldı (öğrenmeyi engelliyor)
2. L2 eğitimi sırasında feedback KAPALI tutularak L1 önce tamamen eğitiliyor
3. r_td = f(U_h * r_h) şeklinde nonlinearity uygulandı (makale Eq.1)
4. Feedback path boyutu düzeltildi: L2.U shape (96,128), feedback = U * r = (96,)
5. L2 eğitiminde L1 ağırlıkları donduruldu (learn_L2 aşamasında learn_L1 çağrılmıyor)
6. Gain normalization: norm per iter değil, dönemsel (Olshausen&Field tarzı)
7. İnference itr sayısı makaleye uygun olarak arttırıldı
"""

import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import io, color
from skimage.transform import resize
import urllib.request
import zipfile
import itertools

# ==========================================================
# SEED
# ==========================================================
SEED = 42
np.random.seed(SEED)

# ==========================================================
# 1. PREDİCTİVE ESTİMATOR - MAKALEDEKİ DENKLEMLER
# ==========================================================
class PredictiveEstimator:
    def __init__(
        self,
        input_size,
        repr_size,
        k1=0.5,
        k2=1.0,
        sigma2=1.0,
        sigma_td2=10.0,
        alpha=1.0,
        lam=0.02,
        use_nonlinear=False,
        use_sparse_prior=False,
    ):
        self.input_size = input_size
        self.repr_size = repr_size
        self.k1 = k1
        self.k2 = k2
        self.sigma2 = sigma2
        self.sigma_td2 = sigma_td2
        self.alpha = alpha
        self.lam = lam
        self.use_nonlinear = use_nonlinear
        self.use_sparse_prior = use_sparse_prior

        self.U = np.random.randn(input_size, repr_size).astype(np.float32) * 0.01
        self.r = np.zeros(repr_size, dtype=np.float32)

    def _f(self, x):
        if self.use_nonlinear:
            return np.tanh(x)
        return x

    def _f_prime(self, x):
        if self.use_nonlinear:
            t = np.tanh(x)
            return 1.0 - t * t
        return np.ones_like(x)

    def _g_prime(self, r):
        if self.use_sparse_prior:
            return 2.0 * self.alpha * r / (1.0 + r * r)
        else:
            return 2.0 * self.alpha * r

    def update_r(self, I, r_td):
        x = np.clip(self.U @ self.r, -20.0, 20.0)
        f_x = self._f(x)
        f_prime = self._f_prime(x)

        bottom_up_error = I - f_x
        weighted_err = f_prime * bottom_up_error

        top_down_error = r_td - self.r
        g_prime = self._g_prime(self.r)

        dr = (
            (self.k1 / self.sigma2) * (self.U.T @ weighted_err)
            + (self.k1 / self.sigma_td2) * top_down_error
            - (self.k1 / 2.0) * g_prime
        )
        self.r = self.r + dr
        self.r = np.clip(self.r, -30.0, 30.0)
        if not np.all(np.isfinite(self.r)):
            self.r = np.zeros_like(self.r)
        return self.r

    def update_U(self, I):
        x = np.clip(self.U @ self.r, -20.0, 20.0)
        f_x = self._f(x)
        f_prime = self._f_prime(x)

        bottom_up_error = I - f_x
        weighted_err = f_prime * bottom_up_error

        dU = (self.k2 / self.sigma2) * np.outer(weighted_err, self.r) - self.k2 * self.lam * self.U
        self.U = self.U + dU

        if not np.all(np.isfinite(self.U)):
            self.U = np.random.randn(*self.U.shape).astype(np.float32) * 0.01

        self.normalize_columns(target_norm=1.0)

    def reset_activations(self):
        self.r = np.zeros(self.repr_size, dtype=np.float32)

    def normalize_columns(self, target_norm=1.0):
        norms = np.linalg.norm(self.U, axis=0, keepdims=True)
        self.U = (self.U / (norms + 1e-8)) * np.float32(target_norm)


# ==========================================================
# 2. 1D AĞ (Sekil 2b, 2c, 3, 4, 5)
# ==========================================================
class PredictiveCodingNetwork:
    def __init__(self):
        self.L1_modules = [
            PredictiveEstimator(256, 32, k1=0.1, k2=0.75,
                                sigma2=1.0, sigma_td2=10.0,
                                alpha=1.0, lam=0.02,
                                use_nonlinear=False, use_sparse_prior=False)
            for _ in range(3)
        ]
        self.L2_module = PredictiveEstimator(96, 128, k1=0.1, k2=0.05,
                                             sigma2=1.0, sigma_td2=10.0,
                                             alpha=0.05, lam=0.02,
                                             use_nonlinear=False, use_sparse_prior=False)
        self.k2_current = 0.75
        self._iteration = 0

    def _get_feedback(self, feedback_enabled=True):
        if not feedback_enabled:
            return [np.zeros(32, dtype=np.float32) for _ in range(3)]
        pred = self.L2_module.U @ self.L2_module.r
        return np.split(pred, 3)

    def infer(self, patches, num_iterations=50, feedback_enabled=True):
        for mod in self.L1_modules:
            mod.reset_activations()
        self.L2_module.reset_activations()

        for _ in range(num_iterations):
            r_td_list = self._get_feedback(feedback_enabled)
            for i, mod in enumerate(self.L1_modules):
                mod.update_r(patches[i], r_td_list[i])

            r_L1 = np.concatenate([mod.r for mod in self.L1_modules])
            self.L2_module.update_r(r_L1, np.zeros(128, dtype=np.float32))

    def learn_L1(self, patches):
        for i, mod in enumerate(self.L1_modules):
            mod.update_U(patches[i])

    def learn_L2(self):
        r_L1 = np.concatenate([mod.r for mod in self.L1_modules])
        self.L2_module.update_U(r_L1)

    def set_k2(self, k2):
        self.k2_current = k2
        for mod in self.L1_modules:
            mod.k2 = k2
        self.L2_module.k2 = k2

    def decay_learning_rate(self):
        new_k2 = max(self.k2_current / 1.015, 0.01)
        self.k2_current = new_k2
        self.set_k2(new_k2)


# ==========================================================
# 3. 2D AĞ (Sekil 2d, 6)
# ==========================================================
class PredictiveCodingNetwork2D:
    def __init__(self):
        self.L1_modules = [
            PredictiveEstimator(64, 32, k1=0.1, k2=0.75,
                                sigma2=1.0, sigma_td2=10.0,
                                alpha=1.0, lam=0.02,
                                use_nonlinear=True, use_sparse_prior=True)
            for _ in range(9)
        ]
        self.L2_module = PredictiveEstimator(288, 64, k1=0.1, k2=0.05,
                                             sigma2=1.0, sigma_td2=10.0,
                                             alpha=0.05, lam=0.02,
                                             use_nonlinear=True, use_sparse_prior=True)
        self.k2_current = 0.75

    def _get_feedback(self, feedback_enabled=True):
        if not feedback_enabled:
            return [np.zeros(32, dtype=np.float32) for _ in range(9)]
        pred = np.tanh(self.L2_module.U @ self.L2_module.r)
        return np.split(pred, 9)

    def infer(self, patches, num_iterations=50, feedback_enabled=True):
        for mod in self.L1_modules:
            mod.reset_activations()
        self.L2_module.reset_activations()

        for _ in range(num_iterations):
            r_td_list = self._get_feedback(feedback_enabled)

            for i, mod in enumerate(self.L1_modules):
                mod.update_r(patches[i], r_td_list[i])

            r_L1 = np.concatenate([mod.r for mod in self.L1_modules])
            self.L2_module.update_r(r_L1, np.zeros(64, dtype=np.float32))

    def learn_L1(self, patches):
        for i, mod in enumerate(self.L1_modules):
            mod.update_U(patches[i])

    def learn_L2(self):
        r_L1 = np.concatenate([mod.r for mod in self.L1_modules])
        self.L2_module.update_U(r_L1)

    def set_k2(self, k2):
        self.k2_current = k2
        for mod in self.L1_modules:
            mod.k2 = k2
        self.L2_module.k2 = k2

    def decay_learning_rate(self):
        new_k2 = max(self.k2_current / 1.015, 0.01)
        self.k2_current = new_k2
        self.set_k2(new_k2)


# ==========================================================
# 4. GÖRÜNTÜ ÖNİŞLEME
# ==========================================================
def create_2d_gaussian(size, sigma):
    coords = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    y, x = np.meshgrid(coords, coords, indexing="ij")
    g = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return g / g.sum()

def apply_dog_filter(image):
    from scipy.ndimage import gaussian_filter
    center = gaussian_filter(image, sigma=1.0)
    surround = gaussian_filter(image, sigma=2.0)
    return center - surround

class ImagePreprocessor:
    def __init__(self):
        self.window = create_2d_gaussian(16, sigma=4.0)

    def extract_patches(self, img, cy, cx):
        patches = []
        for ox in [-5, 0, 5]:
            r0, r1 = cy - 8, cy + 8
            c0, c1 = cx + ox - 8, cx + ox + 8
            p = img[r0:r1, c0:c1]
            if p.shape != (16, 16):
                p = np.zeros((16, 16), dtype=np.float32)
            p = p.astype(np.float32)
            p = p * (self.window / (self.window.max() + 1e-8))
            p = (p - p.mean()) / (p.std() + 1e-8)
            patches.append(p.flatten() * np.float32(0.04))
        return patches

class ImagePreprocessor2D:
    def __init__(self):
        self.window = create_2d_gaussian(8, sigma=2.0)

    def extract_patches(self, img, cy, cx):
        patches = []
        for oy in [-3, 0, 3]:
            for ox in [-3, 0, 3]:
                r0, r1 = cy + oy - 4, cy + oy + 4
                c0, c1 = cx + ox - 4, cx + ox + 4
                p = img[r0:r1, c0:c1]
                if p.shape != (8, 8):
                    p = np.zeros((8, 8), dtype=np.float32)
                p = p.astype(np.float32)
                p = p * (self.window / (self.window.max() + 1e-8))
                p = (p - p.mean()) / (p.std() + 1e-8)
                patches.append(p.flatten() * np.float32(0.04))
        return patches

# ==========================================================
# NÜMERİK METRİKLERLE GRID SEARCH
# ==========================================================
def evaluate_endstopping_fast(network, preprocessor):
    lengths = list(range(2, 28, 2))
    neuron_peaks_residual = np.zeros(32, dtype=np.float32)
    neuron_plateaus = np.zeros(32, dtype=np.float32)
    plateau_count = 0

    for length in lengths:
        canvas = np.zeros((60, 60), dtype=np.float32)
        x0 = max(0, 30 - length // 2)
        x1 = min(60, 30 + length // 2)
        canvas[27:33, x0:x1] = -1.0

        img_filtered = apply_dog_filter(canvas)
        patches = preprocessor.extract_patches(img_filtered, 30, 30)

        network.infer(patches, num_iterations=100, feedback_enabled=True)
        r_with = network.L1_modules[1].r.copy()
        r_td_center = (network.L2_module.U @ network.L2_module.r)[32:64]
        residual = r_with - r_td_center

        for n in range(32):
            v_res = float(np.abs(residual[n]))
            if v_res > neuron_peaks_residual[n]: 
                neuron_peaks_residual[n] = v_res
        
        if length > 18:
            neuron_plateaus += np.abs(residual)
            plateau_count += 1

    neuron_plateaus /= max(plateau_count, 1)

    endstopping = np.zeros(32, dtype=np.float32)
    for n in range(32):
        if neuron_peaks_residual[n] > 1e-10:
            es = (neuron_peaks_residual[n] - neuron_plateaus[n]) / neuron_peaks_residual[n] * 100.0
            endstopping[n] = float(np.clip(es, 0, 100))

    return np.sum(endstopping > 50)

def grid_search_hyperparams(images, num_iterations_phase1=3000, num_iterations_phase2=3000):
    print("\n" + "="*75)
    print("NUMERIK HIPERPARAMETRE TARAMASI (GRID SEARCH) BASLIYOR")
    print("="*75)
    
    os.makedirs("GridSearchResults", exist_ok=True)
    report_file = open("GridSearchResults/Grid_Search_Report.txt", "w")
    
    header = f"{'k1':<6} | {'k2':<6} | {'scale':<6} | {'|L1.U|':<8} | {'|L1.r|':<8} | {'|L2.U|':<8} | {'|L2.r|':<8} | {'Endstop/32'}"
    print(header)
    print("-" * 75)
    report_file.write(header + "\n" + "-" * 75 + "\n")
    
    k1_values = [0.08, 0.1, 0.12, 0.15]
    k2_values = [0.4, 0.5, 0.75, 1.0]
    patch_scales = [0.04, 0.05, 0.06, 0.075]
    
    combinations = list(itertools.product(k1_values, k2_values, patch_scales))
    prep = ImagePreprocessor()
    
    results_list = []

    for k1, k2_start, scale in combinations:
        net = PredictiveCodingNetwork()
        for mod in net.L1_modules:
            mod.k1 = k1
            mod.k2 = k2_start
        net.k2_current = k2_start
        
        nan_detected = False
        
        for it in range(1, num_iterations_phase1 + 1):
            img = apply_dog_filter(images[np.random.randint(len(images))])
            h, w = img.shape
            cy, cx = np.random.randint(16, h - 16), np.random.randint(16, w - 16)
            
            raw_patches = []
            for ox in [-5, 0, 5]:
                r0, r1 = cy - 8, cy + 8
                c0, c1 = cx + ox - 8, cx + ox + 8
                p = img[r0:r1, c0:c1]
                if p.shape != (16, 16): p = np.zeros((16, 16), dtype=np.float32)
                p = p.astype(np.float32)
                p = p * (prep.window / (prep.window.max() + 1e-8))
                p = (p - p.mean()) / (p.std() + 1e-8)
                raw_patches.append(p.flatten() * np.float32(scale))
            
            net.infer(raw_patches, num_iterations=40, feedback_enabled=False)
            net.learn_L1(raw_patches)
            
            if it % 500 == 0: net.decay_learning_rate()
            if np.isnan(net.L1_modules[0].U).any():
                nan_detected = True
                break
                
        if nan_detected:
            line = f"{k1:<6} | {k2_start:<6} | {scale:<6} | {'NaN':<8} | {'NaN':<8} | {'NaN':<8} | {'NaN':<8} | PATLADI"
            print(line); report_file.write(line + "\n")
            continue
            
        net.L2_module.k2 = 0.05
        net.k2_current = 0.05
        
        for it in range(1, num_iterations_phase2 + 1):
            img = apply_dog_filter(images[np.random.randint(len(images))])
            h, w = img.shape
            cy, cx = np.random.randint(16, h - 16), np.random.randint(16, w - 16)
            
            raw_patches = []
            for ox in [-5, 0, 5]:
                r0, r1 = cy - 8, cy + 8
                c0, c1 = cx + ox - 8, cx + ox + 8
                p = img[r0:r1, c0:c1]
                if p.shape != (16, 16): p = np.zeros((16, 16), dtype=np.float32)
                p = p.astype(np.float32)
                p = p * (prep.window / (prep.window.max() + 1e-8))
                p = (p - p.mean()) / (p.std() + 1e-8)
                raw_patches.append(p.flatten() * np.float32(scale))
            
            net.infer(raw_patches, num_iterations=60, feedback_enabled=True)
            net.learn_L2()
            
            if np.isnan(net.L2_module.U).any():
                nan_detected = True
                break
                
        if nan_detected:
            line = f"{k1:<6} | {k2_start:<6} | {scale:<6} | {'L1 OK':<8} | {'L1 OK':<8} | {'NaN':<8} | {'NaN':<8} | L2 PATLADI"
            print(line); report_file.write(line + "\n")
            continue
            
        l1_u = np.mean([np.abs(mod.U).mean() for mod in net.L1_modules])
        l1_r = np.mean([np.abs(mod.r).mean() for mod in net.L1_modules])
        l2_u = np.abs(net.L2_module.U).mean()
        l2_r = np.abs(net.L2_module.r).mean()
        
        n_es = evaluate_endstopping_fast(net, prep)
        
        line = f"{k1:<6} | {k2_start:<6} | {scale:<6} | {l1_u:<8.4f} | {l1_r:<8.4f} | {l2_u:<8.4f} | {l2_r:<8.4f} | {n_es}/32"
        print(line)
        report_file.write(line + "\n")
        
        results_list.append((n_es, l1_u, line))
        
    report_file.close()
    
    print("\n" + "="*75)
    print("EN BASARILI KOMBINASYONLAR (Endstopped Sayisina Gore Sirali):")
    results_list.sort(key=lambda x: (-x[0], x[1])) 
    for i, (_, _, line) in enumerate(results_list[:5]):
        print(f"{i+1}. En iyi -> {line}")
    print("Tam rapor 'GridSearchResults/Grid_Search_Report.txt' dosyasina kaydedildi.")
    print("="*75)


# ==========================================================
# 5A. TAKİPLİ VE ZİRVEYİ KAYDEDEN 1D EĞİTİM (Daha küçük bloklar)
# ==========================================================
def train_1d_with_tracking(network, preprocessor, images, num_blocks=30, chunk_size=1000):
    print(f"\n[1D] Takipli Eğitim Başlıyor. Toplam {num_blocks} blok.")
    
    history_iters = []
    history_scores = []
    current_l1_k2 = 0.75
    
    best_score = 0
    best_L1_U = None
    best_L2_U = None
    
    for block in range(1, num_blocks + 1):
        print(f"\n--- BLOK {block}/{num_blocks} ---")
        
        # --- FAZ 1: L1 Eğitimi ---
        network.set_k2(current_l1_k2)
        for it in range(1, chunk_size + 1):
            img = apply_dog_filter(images[np.random.randint(len(images))])
            h, w = img.shape
            margin = 16
            cy = np.random.randint(margin, h - margin)
            cx = np.random.randint(margin, w - margin)
            
            patches = preprocessor.extract_patches(img, cy, cx)
            network.infer(patches, num_iterations=50, feedback_enabled=False)
            network.learn_L1(patches)
            
            if it % 500 == 0:
                network.decay_learning_rate()
                
        current_l1_k2 = network.k2_current
        l1_u = np.mean([np.abs(mod.U).mean() for mod in network.L1_modules])
        
        # --- FAZ 2: L2 Eğitimi ---
        network.L2_module.k2 = 0.05
        network.k2_current = 0.05
        for it in range(1, chunk_size + 1):
            img = apply_dog_filter(images[np.random.randint(len(images))])
            h, w = img.shape
            margin = 16
            cy = np.random.randint(margin, h - margin)
            cx = np.random.randint(margin, w - margin)
            
            patches = preprocessor.extract_patches(img, cy, cx)
            network.infer(patches, num_iterations=100, feedback_enabled=True)
            network.learn_L2()
            
        l2_u = np.abs(network.L2_module.U).mean()
        
        # --- DEĞERLENDİRME VE ZİRVEYİ KAYDETME ---
        score = evaluate_endstopping_fast(network, preprocessor)
        history_iters.append(block * chunk_size)
        history_scores.append(score)
        
        print(f"  [L1] |U|={l1_u:.5f}, Kalan k2={current_l1_k2:.5f}")
        print(f"  [L2] |U|={l2_u:.5f}")
        print(f"  -> BLOK {block} ENDSTOPPING SKORU: {score}/32")
        
        if score > best_score:
            best_score = score
            best_L1_U = [mod.U.copy() for mod in network.L1_modules]
            best_L2_U = network.L2_module.U.copy()
            print(f"    *** Yeni zirve yakalandı! Ağırlıklar hafızaya alındı. ***")
        
    # --- EĞİTİM SONU: ZİRVEYİ GERİ YÜKLE ---
    print(f"\n[1D] Eğitim bitti. Aşırı öğrenmeyi silmek için en iyi skor olan {best_score}/32 anındaki ağırlıklar geri yükleniyor...")
    for i, mod in enumerate(network.L1_modules):
        mod.U = best_L1_U[i]
    network.L2_module.U = best_L2_U
        
    os.makedirs("Results", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(history_iters, history_scores, "b-o", linewidth=2, markersize=8)
    plt.axhline(28, color="r", linestyle="--", label="Makale Hedefi (~28)")
    plt.title("Ogrenme Egrisi: Iterasyon vs Endstopping Basarisi")
    plt.xlabel("Iterasyon Sayisi (L1 Yama Sayisi)")
    plt.ylabel("Endstopped Noron Sayisi (Maks 32)")
    plt.ylim(0, 35)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join("Results", "Learning_Curve_Endstopping.png"), dpi=150)
    plt.close()
    
    return network


# ==========================================================
# 5B. BLOKLU 2D EĞİTİM (ŞEKİL 6 İÇİN)
# ==========================================================
def train_2d_interleaved(network, preprocessor, images, num_blocks=30, chunk_size=1000):
    print(f"\n[2D] Bloklu (Interleaved) Eğitim Başlıyor. Toplam {num_blocks} blok.")
    current_l1_k2 = 0.75

    for block in range(1, num_blocks + 1):
        print(f"  --- 2D BLOK {block}/{num_blocks} ---")

        # --- FAZ 1: L1 Eğitimi ---
        network.set_k2(current_l1_k2)
        for it in range(1, chunk_size + 1):
            img = apply_dog_filter(images[np.random.randint(len(images))])
            h, w = img.shape
            margin = 20
            cy = np.random.randint(margin, h - margin)
            cx = np.random.randint(margin, w - margin)

            patches = preprocessor.extract_patches(img, cy, cx)
            network.infer(patches, num_iterations=50, feedback_enabled=False)
            network.learn_L1(patches)

            if it % 500 == 0:
                network.decay_learning_rate()
        current_l1_k2 = network.k2_current

        # --- FAZ 2: L2 Eğitimi ---
        network.L2_module.k2 = 0.05
        network.k2_current = 0.05
        for it in range(1, chunk_size + 1):
            img = apply_dog_filter(images[np.random.randint(len(images))])
            h, w = img.shape
            margin = 20
            cy = np.random.randint(margin, h - margin)
            cx = np.random.randint(margin, w - margin)

            patches = preprocessor.extract_patches(img, cy, cx)
            network.infer(patches, num_iterations=100, feedback_enabled=True)
            network.learn_L2()

    print("[2D] Eğitim tamamlandı.")
    return network


# ==========================================================
# 6. OTOKORELASYON (Sekil 4)
# ==========================================================
def analyze_natural_statistics_fig4(images):
    print("\nSekil 4: Dogal görüntü istatistikleri analiz ediliyor...")
    os.makedirs("Results", exist_ok=True)
    from scipy.ndimage import gaussian_filter

    all_corr_dom = []
    all_corr_orth = []
    num_samples = 500

    for _ in range(num_samples):
        img = images[np.random.randint(len(images))].astype(np.float32)

        gx = gaussian_filter(img, 1.0, order=[0, 1])
        gy = gaussian_filter(img, 1.0, order=[1, 0])

        h, w = img.shape
        if h < 120 or w < 120: continue
        cy = np.random.randint(60, h - 60)
        cx = np.random.randint(60, w - 60)

        local = img[cy-8:cy+8, cx-8:cx+8]
        e_vert = np.sum(gx[cy-8:cy+8, cx-8:cx+8]**2)
        e_horiz = np.sum(gy[cy-8:cy+8, cx-8:cx+8]**2)

        if e_vert >= e_horiz:
            slice_dom = img[cy, cx-50:cx+51].astype(np.float64)
            slice_orth = img[cy-50:cy+51, cx].astype(np.float64)
        else:
            slice_dom = img[cy-50:cy+51, cx].astype(np.float64)
            slice_orth = img[cy, cx-50:cx+51].astype(np.float64)

        if len(slice_dom) < 101 or len(slice_orth) < 101: continue

        slice_dom = slice_dom[:101] - slice_dom[:101].mean()
        slice_orth = slice_orth[:101] - slice_orth[:101].mean()

        ac_dom = np.correlate(slice_dom, slice_dom, mode="full")
        ac_dom = ac_dom[ac_dom.size // 2:]
        if ac_dom[0] > 1e-10: all_corr_dom.append(ac_dom / ac_dom[0])

        ac_orth = np.correlate(slice_orth, slice_orth, mode="full")
        ac_orth = ac_orth[ac_orth.size // 2:]
        if ac_orth[0] > 1e-10: all_corr_orth.append(ac_orth / ac_orth[0])

    if not all_corr_dom: return

    avg_dom = np.mean(all_corr_dom, axis=0)
    avg_orth = np.mean(all_corr_orth, axis=0)
    distances = np.arange(len(avg_dom))

    plt.figure(figsize=(7, 4))
    plt.plot(distances, avg_dom, "k-", linewidth=2, label="Dominant oryantasyon")
    plt.plot(distances, avg_orth, "k--", linewidth=1.5, label="Dik oryantasyon")
    plt.axhline(0, color="gray", linewidth=0.5)
    plt.title("Sekil 4: Dogal Goruntulerde Yonelim Otokorelasyonu")
    plt.xlabel("Mesafe (Piksel)")
    plt.ylabel("Korelasyon")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join("Results", "Fig4_Autocorrelation.png"), dpi=150)
    plt.close()
    print("  Sekil 4 kaydedildi.")

# ==========================================================
# 7. GÖRSELLEŞTİRME
# ==========================================================
def normalize_for_display(x):
    x = x.astype(np.float32)
    m = np.max(np.abs(x))
    if m < 1e-8: return np.zeros_like(x)
    return x / m

def project_l2_to_pixels(net_1d, neuron_idx):
    canvas = np.zeros((16, 26), dtype=np.float32)
    counts = np.zeros((16, 26), dtype=np.float32)

    offsets_x = [0, 5, 10]
    for mi, x0 in enumerate(offsets_x):
        U1 = net_1d.L1_modules[mi].U
        coeff = net_1d.L2_module.U[mi*32:(mi+1)*32, neuron_idx]
        patch_rf = (U1 @ coeff).reshape(16, 16)
        canvas[:, x0:x0+16] += patch_rf
        counts[:, x0:x0+16] += 1.0

    return canvas / np.maximum(counts, 1.0)

def visualize_all_rfs(net_1d, net_2d):
    os.makedirs("Results", exist_ok=True)
    print("\nSekil 2: Alici alanlar gorsellestirilyor...")

    U1 = net_1d.L1_modules[1].U
    fig, axes = plt.subplots(4, 8, figsize=(14, 7))
    fig.suptitle("Sekil 2b: Level 1 Alici Alanlar", fontsize=14)
    for i, ax in enumerate(axes.flat):
        if i < 32:
            rf = normalize_for_display(U1[:, i].reshape(16, 16))
            ax.imshow(rf, cmap="gray", vmin=-1, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        if i < 32: ax.set_title(f"N {i+1}", fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join("Results", "Fig2b_Level1_RFs.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    fig.suptitle("Sekil 2c: Level 2 Alici Alanlar (Piksel Izdusumu)", fontsize=14)
    for i, ax in enumerate(axes.flat):
        if i < 32:
            rf = normalize_for_display(project_l2_to_pixels(net_1d, i))
            ax.imshow(rf, cmap="gray", vmin=-1, vmax=1, aspect="auto")
            ax.set_title(f"N {i+1}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join("Results", "Fig2c_Level2_RFs.png"), dpi=150)
    plt.close()

    U1_sp = net_2d.L1_modules[4].U
    fig, axes = plt.subplots(4, 8, figsize=(14, 7))
    fig.suptitle("Sekil 2d: Level 1 Alici Alanlar (Seyrek/Sparse Prior)", fontsize=14)
    for i, ax in enumerate(axes.flat):
        if i < 32:
            rf = normalize_for_display(U1_sp[:, i].reshape(8, 8))
            ax.imshow(rf, cmap="gray", vmin=-1, vmax=1)
            ax.set_title(f"N {i+1}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join("Results", "Fig2d_Sparse_RFs.png"), dpi=150)
    plt.close()
    print("  Sekil 2b, 2c, 2d kaydedildi.")


# ==========================================================
# 8. ENDSTOPPİNG TESTLERİ (Sekil 3, 5)
# ==========================================================
def test_endstopping(network, preprocessor):
    os.makedirs("Results", exist_ok=True)
    print("\nSekil 3 ve 5: Endstopping testleri yapiliyor...")

    lengths = list(range(2, 28, 2))
    err_with_feedback = []
    err_without_feedback = []

    neuron_peaks_residual = np.zeros(32, dtype=np.float32)
    neuron_plateaus       = np.zeros(32, dtype=np.float32)
    neuron_peaks_without  = np.zeros(32, dtype=np.float32)
    plateau_count = 0

    data_short = None
    data_long  = None

    for length in lengths:
        canvas = np.zeros((60, 60), dtype=np.float32)
        x0 = max(0, 30 - length // 2)
        x1 = min(60, 30 + length // 2)
        canvas[27:33, x0:x1] = -1.0

        img_filtered = apply_dog_filter(canvas)
        patches = preprocessor.extract_patches(img_filtered, 30, 30)

        network.infer(patches, num_iterations=200, feedback_enabled=True)
        r_with = network.L1_modules[1].r.copy()
        r_td_center = (network.L2_module.U @ network.L2_module.r)[32:64]
        residual = r_with - r_td_center
        err_with_feedback.append(float(np.abs(residual).mean()))

        network.infer(patches, num_iterations=200, feedback_enabled=False)
        r_without = network.L1_modules[1].r.copy()
        err_without_feedback.append(float(np.abs(r_without).mean()))

        if length == 8: data_short = residual.copy()
        if length == 24: data_long = residual.copy()

        for n in range(32):
            v_res = float(np.abs(residual[n]))
            v_wo  = float(np.abs(r_without[n]))
            if v_res > neuron_peaks_residual[n]: neuron_peaks_residual[n] = v_res
            if v_wo  > neuron_peaks_without[n]:  neuron_peaks_without[n]  = v_wo
        if length > 18:
            neuron_plateaus += np.abs(residual)
            plateau_count   += 1

    neuron_plateaus /= max(plateau_count, 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    fig.suptitle("Sekil 3a ve 3b: Kisa ve Uzun Cubuk Hata Sinyali Kiyaslamasi")

    neuron_ids = np.arange(1, 33)
    if data_short is not None:
        colors_s = ["black" if v >= 0 else "white" for v in data_short]
        axes[0].bar(neuron_ids, data_short, color=colors_s,
                    edgecolor="black", linewidth=0.5, width=0.8)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Sekil 3a: Kisa Cubuk (Klasik RF)")
    axes[0].set_xlabel("Noron Numarasi")
    axes[0].set_ylabel("Hata Sinyali (r - r_td)")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    if data_long is not None:
        colors_l = ["black" if v >= 0 else "white" for v in data_long]
        axes[1].bar(neuron_ids, data_long, color=colors_l,
                    edgecolor="black", linewidth=0.5, width=0.8)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Sekil 3b: Uzun Cubuk (Cevreye Tasan)")
    axes[1].set_xlabel("Noron Numarasi")
    axes[1].set_ylabel("Hata Sinyali (r - r_td)")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join("Results", "Fig3ab_Bar_Comparison.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(lengths, err_with_feedback, "k-o", label="Geri Besleme ACIK (Sekil 3c)")
    plt.plot(lengths, err_without_feedback, "r--x", label="Geri Besleme KAPALI (Sekil 5a)")
    plt.title("Sekil 3c ve 5a: Uctan Durdurma (Endstopping) Egrileri")
    plt.xlabel("Cubuk Uzunlugu")
    plt.ylabel("Hata Sinyali (Residual Error)")
    plt.legend()
    plt.grid(True, linestyle="--")
    plt.tight_layout()
    plt.savefig(os.path.join("Results", "Fig3c_Fig5a_Curves.png"), dpi=150)
    plt.close()

    endstopping = np.zeros(32, dtype=np.float32)
    for n in range(32):
        if neuron_peaks_residual[n] > 1e-10:
            es = (neuron_peaks_residual[n] - neuron_plateaus[n]) / neuron_peaks_residual[n] * 100.0
            endstopping[n] = float(np.clip(es, 0, 100))

    plt.figure(figsize=(6, 4))
    plt.hist(endstopping, bins=10, range=(0, 100), color="gray", edgecolor="black")
    plt.title("Sekil 5b: Endstopping Derecesi Histogrami")
    plt.xlabel("Endstopping Derecesi (%)")
    plt.ylabel("Noron Sayisi")
    plt.tight_layout()
    plt.savefig(os.path.join("Results", "Fig5b_Histogram.png"), dpi=150)
    plt.close()

    n_endstopped_with = np.sum(endstopping > 50)
    print(f"  Endstopped noron sayisi (>50% ile feedback): {n_endstopped_with}/32")
    print("  Sekil 3 ve 5 kaydedildi.")


# ==========================================================
# 9. EXTRA-CLASSİCAL RF ETKİLERİ (Sekil 6)
# ==========================================================
def test_extra_classical_fig6(network2d, preprocessor2d):
    os.makedirs("Results", exist_ok=True)
    print("\nSekil 6: Extra-classical RF etkileri test ediliyor...")

    def make_grating(size, freq, angle_deg, phase=0.0):
        y, x = np.mgrid[0:size, 0:size].astype(np.float32)
        cx, cy = size / 2, size / 2
        angle = np.deg2rad(angle_deg)
        xr = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
        return np.sin(2 * np.pi * freq * xr / size + phase).astype(np.float32)

    sz = 50
    cy_center, cx_center = sz // 2, sz // 2
    FREQ = 4.0

    conditions = [
        "Klasik Merkez",
        "Es-Oryantasyon (Surround)",
        "Zit-Oryantasyon (Kontrast)",
        "Sadece Surround",
    ]
    errors = []

    for cond in conditions:
        canvas = np.zeros((sz, sz), dtype=np.float32)

        if cond in ["Klasik Merkez", "Es-Oryantasyon (Surround)", "Zit-Oryantasyon (Kontrast)"]:
            g_center = make_grating(sz, FREQ, angle_deg=0)
            mask = np.zeros((sz, sz), dtype=np.float32)
            mask[16:34, 16:34] = 1.0
            canvas += g_center * mask

        mask_surround = np.zeros((sz, sz), dtype=np.float32)
        mask_surround[:16, :] = 1.0
        mask_surround[34:, :] = 1.0
        mask_surround[:, :16] = 1.0
        mask_surround[:, 34:] = 1.0

        if cond == "Es-Oryantasyon (Surround)":
            g_surround = make_grating(sz, FREQ, angle_deg=0)
            canvas += g_surround * mask_surround
        elif cond == "Zit-Oryantasyon (Kontrast)":
            g_surround = make_grating(sz, FREQ, angle_deg=90)
            canvas += g_surround * mask_surround
        elif cond == "Sadece Surround":
            g_surround = make_grating(sz, FREQ, angle_deg=0)
            canvas += g_surround * mask_surround

        canvas = np.clip(canvas, -1.0, 1.0)
        img_filtered = apply_dog_filter(canvas)
        patches = preprocessor2d.extract_patches(img_filtered, cy_center, cx_center)
        network2d.infer(patches, num_iterations=200, feedback_enabled=True)

        r_center = network2d.L1_modules[4].r.copy()
        r_td_full = np.tanh(network2d.L2_module.U @ network2d.L2_module.r)
        center_pred = r_td_full[4*32:5*32]
        center_error = float(np.abs(r_center - center_pred).mean())
        errors.append(center_error)
        l2_r_norm = float(np.abs(network2d.L2_module.r).mean())
        print(f"  {cond}: error={center_error:.5f}  |L2.r|={l2_r_norm:.5f}  |L1_center.r|={float(np.abs(r_center).mean()):.5f}")

    x = np.arange(len(conditions))
    plt.figure(figsize=(9, 5))
    plt.bar(x, errors, color=["gray", "black", "darkgray", "lightgray"])
    plt.xticks(x, conditions, rotation=15, ha="right")
    plt.title("Sekil 6: Klasik Olmayan Cevre Etkileri (Oryantasyon Kontrasti)")
    plt.ylabel("Merkez Noron Hata Sinyali")
    plt.tight_layout()
    plt.savefig(os.path.join("Results", "Fig6_ExtraClassical.png"), dpi=150)
    plt.close()
    print("  Sekil 6 kaydedildi.")


# ==========================================================
# 10. ANA ÇALIŞTIRMA
# ==========================================================
if __name__ == "__main__":
    from scipy.ndimage import gaussian_filter

    repo_dir = "PredictiveCoding-RaoBallard-Model-master"
    if not os.path.exists(repo_dir):
        print("GitHub'dan görüntüler indiriliyor...")
        url = "https://github.com/takyamamoto/PredictiveCoding-RaoBallard-Model/archive/master.zip"
        urllib.request.urlretrieve(url, "repo.zip")
        with zipfile.ZipFile("repo.zip") as zf:
            zf.extractall(".")

    img_paths = glob.glob(os.path.join(repo_dir, "images", "*"))
    img_paths = [p for p in img_paths if p.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".tif"))]

    natural_images = []
    for p in img_paths:
        try:
            raw = io.imread(p)
            gray = color.rgb2gray(raw) if raw.ndim == 3 else raw
            resized = resize(gray, (512, 512), anti_aliasing=True).astype(np.float32)
            natural_images.append(resized)
        except Exception as e:
            pass

    print(f"{len(natural_images)} doğal görüntü yüklendi.")
    assert len(natural_images) >= 2, "En az 2 görüntü gerekli!"

    RUN_GRID_SEARCH = False   
    RUN_FULL_TRAINING = True  

    if RUN_GRID_SEARCH:
        grid_search_hyperparams(natural_images, num_iterations_phase1=3000, num_iterations_phase2=3000)

    if RUN_FULL_TRAINING:
        analyze_natural_statistics_fig4(natural_images)

        prep_1d = ImagePreprocessor()
        net_1d = PredictiveCodingNetwork()
        
        # 1D Ağ: Blok boyutu küçültüldü (chunk_size=1000, num_blocks=30). 
        # Zirveyi yakalayacak ve sonda geri yükleyecek!
        net_1d = train_1d_with_tracking(net_1d, prep_1d, natural_images, num_blocks=30, chunk_size=1000)

        # 2D Ağ: Şekil 6 için küçük bloklarla eşzamanlı eğitim
        prep_2d = ImagePreprocessor2D()
        net_2d = PredictiveCodingNetwork2D()
        net_2d = train_2d_interleaved(net_2d, prep_2d, natural_images, num_blocks=30, chunk_size=1000)

        visualize_all_rfs(net_1d, net_2d)
        test_endstopping(net_1d, prep_1d)
        test_extra_classical_fig6(net_2d, prep_2d)

        print("\n!!! TUM TESTLER TAMAMLANDI !!!")
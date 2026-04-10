"""
Rao & Ballard (1999) - Hierarchical Predictive Coding
Makale parametreleri (Methods bölümü, sayfa 86)
"""

# --- Ağ Mimarisi ---
NUM_LEVEL1_MODULES = 3        # Level 1'deki PE modülü sayısı
NUM_NEURONS_L1 = 32           # Her Level-1 modülündeki nöron sayısı
NUM_NEURONS_L2 = 128          # Level-2 modülündeki nöron sayısı
NUM_FEEDBACK_L2 = 96          # Level-2 feedback nöron sayısı

# --- Görüntü Patch Boyutları ---
PATCH_SIZE = 16               # 16x16 piksel patch
PATCH_OFFSET = 5              # Yatay örtüşme offseti (piksel)
INPUT_DIM_L1 = PATCH_SIZE * PATCH_SIZE  # 256 (Level-1 girdi boyutu)

# --- Nöron Dinamikleri (Denklem 7-8) ---
K1 = 0.5                     # Nöron dinamikleri hız sabiti
SIGMA_SQ = 1.0               # Bottom-up gürültü varyansı (σ²)
SIGMA_TD_SQ = 10.0            # Top-down gürültü varyansı (σ_td²)
ALPHA_L1 = 1.0               # Level-1 prior sabiti (α)
ALPHA_L2 = 0.05              # Level-2 prior sabiti (α)
LAMBDA = 0.02                # Weight decay sabiti (λ)

# --- Sinaptik Öğrenme (Denklem 9) ---
# Makale: "k2 was initially set to 1 and decreased gradually by
# dividing with 1.015 after every 40 training inputs"
K2_INIT = 0.02                # Başlangıç öğrenme oranı (biraz daha yüksek)
                              # (Makale k2=1, ama Eq 9'da k2/2 faktörü var
                              #  ve unit-std patch'lerle ölçek farklı)
K2_DECAY_FACTOR = 1.015      # Decay faktörü
K2_DECAY_INTERVAL = 2000     # Her 2000 adımda decay (yavaş — uzun eğitim için)

# --- Eğitim ---
NUM_TRAINING_EPOCHS = 600     # Eğitim epoch sayısı (Faz 1 + Faz 2)
PATCHES_PER_EPOCH = 200       # Her epoch'ta örneklenen patch sayısı
INFERENCE_STEPS = 300         # Her girdi için inference iterasyon sayısı
INFERENCE_DT = 0.05           # Inference adım büyüklüğü

# --- Aktivasyon Fonksiyonu ---
ACTIVATION = "linear"

# --- Prior Dağılımı ---
PRIOR = "gaussian"

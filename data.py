"""
Veri hazırlama: Doğal görüntü yükleme, DoG filtresi, patch çıkarma.
Rao & Ballard (1999), Methods - Simulations bölümü.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
import os
import config


def load_natural_images(image_dir="images"):
    """Doğal görüntüleri grayscale olarak yükle ve normalize et."""
    images = []
    if not os.path.exists(image_dir):
        print(f"'{image_dir}' klasörü bulunamadı. Sentetik doğal görüntüler oluşturuluyor...")
        return generate_synthetic_images()

    valid_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    for fname in sorted(os.listdir(image_dir)):
        if fname.lower().endswith(valid_ext):
            path = os.path.join(image_dir, fname)
            img = Image.open(path).convert('L')
            img_array = np.array(img, dtype=np.float64) / 255.0
            images.append(img_array)

    if len(images) == 0:
        print("Görüntü bulunamadı. Sentetik doğal görüntüler oluşturuluyor...")
        return generate_synthetic_images()

    print(f"{len(images)} doğal görüntü yüklendi.")
    return images


def generate_synthetic_images(num_images=5, size=256):
    """Eğitim için 1/f spektrumlu sentetik doğal görüntüler oluştur.
    Doğal görüntüler 1/f güç spektrumuna sahiptir."""
    images = []
    rng = np.random.RandomState(42)
    for _ in range(num_images):
        # 1/f noise: doğal görüntülerin istatistiklerini yaklaşık olarak taklit eder
        freq_x = np.fft.fftfreq(size).reshape(1, -1)
        freq_y = np.fft.fftfreq(size).reshape(-1, 1)
        freq_mag = np.sqrt(freq_x**2 + freq_y**2)
        freq_mag[0, 0] = 1.0  # DC bileşeninde sıfıra bölmeyi önle

        # Rastgele faz ile 1/f spektrum
        phase = rng.uniform(0, 2 * np.pi, (size, size))
        spectrum = (1.0 / freq_mag) * np.exp(1j * phase)
        spectrum[0, 0] = 0  # DC = 0

        img = np.real(np.fft.ifft2(spectrum))
        # [0, 1] aralığına normalize et
        img = (img - img.min()) / (img.max() - img.min() + 1e-10)
        images.append(img)

    print(f"{num_images} sentetik 1/f görüntü oluşturuldu.")
    return images


def apply_dog_filter(image, sigma1=1.0, sigma2=4.0):
    """Center-surround Difference-of-Gaussians (DoG) filtresi.
    Retina/LGN işlemeyi simüle eder.
    Makale: 'five natural images were first filtered using a center-surround
    difference-of-Gaussians operator'"""
    g1 = gaussian_filter(image, sigma=sigma1)
    g2 = gaussian_filter(image, sigma=sigma2)
    dog = g1 - g2
    return dog


def create_gaussian_window(size, sigma=None):
    """Patch çıkarma için 2D Gaussian pencere oluştur.
    Makale: 'Gaussian-windowed image patches'"""
    if sigma is None:
        sigma = size / 4.0
    x = np.arange(size) - (size - 1) / 2.0
    y = np.arange(size) - (size - 1) / 2.0
    xx, yy = np.meshgrid(x, y)
    window = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return window


def extract_training_patches(images, num_patches, patch_size=None, use_gaussian_window=True, rng=None):
    """Doğal görüntülerden rastgele eğitim patch'leri çıkar.

    Makale mimarisi: 3 örtüşen Level-1 modülü, her biri 16x16 patch analiz eder,
    yatay olarak 5 piksel offset ile. Bu fonksiyon tek bir eğitim örneği için
    3 komşu patch döndürür.

    Returns:
        list of (patch_left, patch_center, patch_right) tuples
    """
    if patch_size is None:
        patch_size = config.PATCH_SIZE
    if rng is None:
        rng = np.random.RandomState()

    offset = config.PATCH_OFFSET
    total_width = patch_size + 2 * offset  # 3 örtüşen patch için gereken genişlik: 26

    gaussian_win = create_gaussian_window(patch_size) if use_gaussian_window else None

    training_samples = []
    for _ in range(num_patches):
        # Rastgele görüntü seç
        img = images[rng.randint(len(images))]
        h, w = img.shape

        # Rastgele konum seç (3 patch'in de sığacağı yer)
        max_y = h - patch_size
        max_x = w - total_width
        if max_y <= 0 or max_x <= 0:
            continue

        y = rng.randint(0, max_y)
        x = rng.randint(0, max_x)

        # 3 örtüşen patch çıkar
        patches = []
        for i in range(3):
            px = x + i * offset
            patch = img[y:y + patch_size, px:px + patch_size].copy()

            if gaussian_win is not None:
                patch = patch * gaussian_win

            # Vektöre dönüştür, ortalamayı çıkar, birim standart sapmaya normalize et
            patch_vec = patch.flatten()
            patch_vec = patch_vec - np.mean(patch_vec)
            std = np.std(patch_vec)
            if std > 1e-10:
                patch_vec = patch_vec / std
            patches.append(patch_vec)

        training_samples.append(tuple(patches))

    return training_samples


def preprocess_images(images):
    """Tüm görüntülere DoG filtresi uygula."""
    return [apply_dog_filter(img) for img in images]


def prepare_training_data(image_dir="images", num_patches=None, use_gaussian_window=True, seed=42):
    """Tam eğitim pipeline'ı: yükle → DoG → patch çıkar."""
    if num_patches is None:
        num_patches = config.PATCHES_PER_EPOCH

    images = load_natural_images(image_dir)
    filtered = preprocess_images(images)
    rng = np.random.RandomState(seed)
    patches = extract_training_patches(filtered, num_patches,
                                       use_gaussian_window=use_gaussian_window, rng=rng)
    print(f"{len(patches)} eğitim örneği hazırlandı (her biri 3 patch).")
    return patches

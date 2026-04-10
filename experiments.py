"""
Deneyler: Makale sonuçlarını reprodüse etmek için stimulus oluşturma ve analiz.
Rao & Ballard (1999), Fig 3-6.
"""

import numpy as np
from data import apply_dog_filter, create_gaussian_window
import config


def _normalize_patch(patch_vec):
    """Eğitimde kullanılan normalizasyonu uygula: mean-subtract + unit-std."""
    patch_vec = patch_vec - np.mean(patch_vec)
    std = np.std(patch_vec)
    if std > 1e-10:
        patch_vec = patch_vec / std
    return patch_vec


# ============================================================
# Stimulus Oluşturma
# ============================================================

def create_bar_stimulus(length, orientation=90, width=2, patch_size=None,
                        bar_value=-1.0, total_width=None):
    """Farklı uzunluklarda çubuk stimulus oluştur (endstopping deneyi için).

    Makale Fig 3: 'the image of a short dark bar lying within their RF'

    Args:
        length: Çubuk uzunluğu (piksel)
        orientation: Çubuk yönelimi (derece, 90=dikey)
        width: Çubuk genişliği (piksel)
        patch_size: Her patch'in boyutu
        bar_value: Çubuk piksel değeri (negatif = koyu)
        total_width: Toplam stimulus genişliği (3 patch için)

    Returns:
        patches: 3 elemanlı liste, her biri (patch_size²,) vektör
    """
    if patch_size is None:
        patch_size = config.PATCH_SIZE
    offset = config.PATCH_OFFSET
    if total_width is None:
        total_width = patch_size + 2 * offset  # 26

    # Boş stimulus (3 patch genişliğinde)
    stimulus = np.zeros((patch_size, total_width))

    # Çubuğu merkeze yerleştir
    center_y = patch_size // 2
    center_x = total_width // 2

    if orientation == 90:  # Dikey çubuk
        half_len = length // 2
        y_start = max(0, center_y - half_len)
        y_end = min(patch_size, center_y + half_len + 1)
        x_start = max(0, center_x - width // 2)
        x_end = min(total_width, center_x + width // 2 + 1)
        stimulus[y_start:y_end, x_start:x_end] = bar_value
    elif orientation == 0:  # Yatay çubuk
        half_len = length // 2
        x_start = max(0, center_x - half_len)
        x_end = min(total_width, center_x + half_len + 1)
        y_start = max(0, center_y - width // 2)
        y_end = min(patch_size, center_y + width // 2 + 1)
        stimulus[y_start:y_end, x_start:x_end] = bar_value

    # DoG filtresi uygula
    stimulus = apply_dog_filter(stimulus)

    # 3 patch'e böl
    gaussian_win = create_gaussian_window(patch_size)
    patches = []
    for i in range(3):
        px = i * offset
        patch = stimulus[:, px:px + patch_size].copy()
        patch = patch * gaussian_win
        patch_vec = _normalize_patch(patch.flatten())
        patches.append(patch_vec)

    return patches


def create_grating_stimulus(orientation=0, frequency=0.25, phase=0,
                            patch_size=None, center_only=False,
                            surround_orientation=None):
    """Yönelimli sinüzoidal grating stimulus oluştur (orientation contrast deneyi).

    Makale Fig 6a: oriented gratings in classical and extra-classical RF.

    Args:
        orientation: Grating yönelimi (derece)
        frequency: Uzamsal frekans (cycle/piksel)
        phase: Faz (radyan)
        center_only: True ise sadece merkez patch'te grating
        surround_orientation: Çevre grating yönelimi (None ise çevre boş)

    Returns:
        patches: 3 elemanlı liste
    """
    if patch_size is None:
        patch_size = config.PATCH_SIZE
    offset = config.PATCH_OFFSET
    total_width = patch_size + 2 * offset

    stimulus = np.zeros((patch_size, total_width))

    theta = np.radians(orientation)
    y_coords, x_coords = np.mgrid[0:patch_size, 0:total_width]
    y_centered = y_coords - patch_size / 2
    x_centered = x_coords - total_width / 2

    grating = np.sin(2 * np.pi * frequency *
                     (x_centered * np.cos(theta) + y_centered * np.sin(theta)) + phase)

    if center_only:
        # Sadece merkez patch bölgesine grating koy
        cx_start = offset
        cx_end = offset + patch_size
        center_mask = np.zeros_like(stimulus, dtype=bool)
        center_mask[:, cx_start:cx_end] = True
        stimulus[center_mask] = grating[center_mask]

        if surround_orientation is not None:
            theta_s = np.radians(surround_orientation)
            surround_grating = np.sin(2 * np.pi * frequency *
                                       (x_centered * np.cos(theta_s) +
                                        y_centered * np.sin(theta_s)) + phase)
            stimulus[~center_mask] = surround_grating[~center_mask]
    else:
        stimulus = grating

    # DoG filtresi
    stimulus = apply_dog_filter(stimulus)

    # Patch'lere böl
    gaussian_win = create_gaussian_window(patch_size)
    patches = []
    for i in range(3):
        px = i * offset
        patch = stimulus[:, px:px + patch_size].copy()
        patch = patch * gaussian_win
        patches.append(_normalize_patch(patch.flatten()))

    return patches


def create_texture_stimulus(texture_type="homogeneous", orientation=0,
                            frequency=0.25, patch_size=None):
    """Texture stimulus oluştur (Fig 6b,c deneyi).

    Args:
        texture_type: "homogeneous", "orientation_contrast", veya "pop_out"
        orientation: Ana yönelim (derece)
        frequency: Uzamsal frekans
    """
    if patch_size is None:
        patch_size = config.PATCH_SIZE
    offset = config.PATCH_OFFSET
    total_width = patch_size + 2 * offset

    if texture_type == "homogeneous":
        # Tüm alan aynı yönelimde grating
        return create_grating_stimulus(orientation, frequency)
    elif texture_type == "orientation_contrast":
        # Merkez ve çevre farklı yönelimde
        return create_grating_stimulus(orientation, frequency,
                                       center_only=True,
                                       surround_orientation=orientation + 90)
    elif texture_type == "pop_out":
        # Pop-out: merkez farklı, çevre homojen
        return create_grating_stimulus(orientation + 90, frequency,
                                       center_only=True,
                                       surround_orientation=orientation)


# ============================================================
# Deney Fonksiyonları
# ============================================================

def run_endstopping_experiment(network, bar_lengths=None, orientation=90):
    """Endstopping deneyi (Fig 3).

    Farklı uzunluklarda çubuklar sunarak error-detecting nöronların
    yanıtlarını ölç.

    Returns:
        results: dict with 'lengths', 'error_responses', 'r_responses', 'r_td_responses'
    """
    if bar_lengths is None:
        bar_lengths = list(range(1, 26))

    error_responses = []
    r_responses = []
    r_td_responses = []

    for length in bar_lengths:
        patches = create_bar_stimulus(length, orientation=orientation)
        error, r, r_td = network.get_error_responses(
            patches, module_idx=1, use_feedback=True
        )
        # Makale: error-detecting nöronlar (r - r_td) taşır
        td_error_energy = np.sqrt(np.sum((r - r_td) ** 2))
        r_energy = np.sqrt(np.sum(r ** 2))
        r_td_energy = np.sqrt(np.sum(r_td ** 2))

        error_responses.append(td_error_energy)
        r_responses.append(r_energy)
        r_td_responses.append(r_td_energy)

    return {
        'lengths': bar_lengths,
        'error_responses': np.array(error_responses),
        'r_responses': np.array(r_responses),
        'r_td_responses': np.array(r_td_responses),
    }


def run_feedback_comparison(network, bar_lengths=None, orientation=90):
    """Feedback etkisi deneyi (Fig 5).

    Feedback açık ve kapalı durumda length tuning karşılaştır.

    Returns:
        results: dict with feedback/no_feedback error responses
    """
    if bar_lengths is None:
        bar_lengths = list(range(1, 21))

    errors_with_fb = []
    errors_without_fb = []

    for length in bar_lengths:
        patches = create_bar_stimulus(length, orientation=orientation)

        # Feedback açık
        _, r_fb, r_td_fb = network.get_error_responses(
            patches, module_idx=1, use_feedback=True
        )
        errors_with_fb.append(np.sqrt(np.sum((r_fb - r_td_fb) ** 2)))

        # Feedback kapalı
        _, r_no_fb, r_td_no_fb = network.get_error_responses(
            patches, module_idx=1, use_feedback=False
        )
        errors_without_fb.append(np.sqrt(np.sum((r_no_fb - r_td_no_fb) ** 2)))

    return {
        'lengths': bar_lengths,
        'with_feedback': np.array(errors_with_fb),
        'without_feedback': np.array(errors_without_fb),
    }


def run_endstopping_distribution(network, bar_lengths=None, orientation=90):
    """Tüm Level-1 error-detecting nöronların endstopping derecesini hesapla (Fig 5b).

    Endstopping = (peak - plateau) / peak × 100

    Returns:
        degrees_fb: Feedback açık endstopping dereceleri
        degrees_no_fb: Feedback kapalı endstopping dereceleri
    """
    if bar_lengths is None:
        bar_lengths = list(range(1, 26))

    module_idx = 1  # Merkez modül
    module = network.level1_modules[module_idx]
    num_neurons = module.num_neurons

    def get_neuron_tuning(use_feedback):
        """Her nöron için length tuning eğrisi."""
        tuning = np.zeros((num_neurons, len(bar_lengths)))
        for j, length in enumerate(bar_lengths):
            patches = create_bar_stimulus(length, orientation=orientation)
            _, r, r_td = network.get_error_responses(
                patches, module_idx=module_idx, use_feedback=use_feedback
            )
            # Her error-detecting nöronun yanıtı: |r_i - r_td_i|
            tuning[:, j] = np.abs(r - r_td)
        return tuning

    tuning_fb = get_neuron_tuning(use_feedback=True)
    tuning_no_fb = get_neuron_tuning(use_feedback=False)

    def compute_endstopping_degree(tuning_curve):
        peak = np.max(tuning_curve)
        if peak < 1e-10:
            return 0.0
        # Plateau: 18 pikselden uzun çubuklar için ortalama yanıt
        long_idx = [i for i, l in enumerate(bar_lengths) if l > 18]
        if len(long_idx) == 0:
            return 0.0
        plateau = np.mean(tuning_curve[long_idx])
        return (peak - plateau) / peak * 100.0

    degrees_fb = [compute_endstopping_degree(tuning_fb[n]) for n in range(num_neurons)]
    degrees_no_fb = [compute_endstopping_degree(tuning_no_fb[n]) for n in range(num_neurons)]

    return np.array(degrees_fb), np.array(degrees_no_fb)


def run_orientation_contrast_experiment(network, orientations=None):
    """Orientation contrast deneyi (Fig 6a).

    Returns:
        results: dict with orientation conditions and responses
    """
    if orientations is None:
        orientations = [0, 45, 90, 135]

    results = {}

    for ori in orientations:
        # 1. Sadece merkez RF'de grating
        patches_center = create_grating_stimulus(ori, center_only=True)
        _, r_c, r_td_c = network.get_error_responses(
            patches_center, module_idx=1, use_feedback=True
        )
        results[f'center_only_{ori}'] = np.sqrt(np.sum((r_c - r_td_c) ** 2))

        # 2. Merkez + aynı yönelimde çevre (iso-orientation suppression)
        patches_same = create_grating_stimulus(ori, center_only=True,
                                                surround_orientation=ori)
        _, r_s, r_td_s = network.get_error_responses(
            patches_same, module_idx=1, use_feedback=True
        )
        results[f'same_surround_{ori}'] = np.sqrt(np.sum((r_s - r_td_s) ** 2))

        # 3. Merkez + dik yönelimde çevre (cross-orientation)
        patches_cross = create_grating_stimulus(ori, center_only=True,
                                                 surround_orientation=ori + 90)
        _, r_x, r_td_x = network.get_error_responses(
            patches_cross, module_idx=1, use_feedback=True
        )
        results[f'cross_surround_{ori}'] = np.sqrt(np.sum((r_x - r_td_x) ** 2))

    return results


def run_texture_experiment(network, num_iterations=70):
    """Texture yanıt deneyi (Fig 6b,c).

    Homojen vs orientation-contrast texture'a zamana bağlı yanıt.

    Returns:
        results: dict with temporal responses
    """
    # Homojen texture
    patches_homo = create_texture_stimulus("homogeneous", orientation=0)
    # Orientation contrast texture
    patches_contrast = create_texture_stimulus("orientation_contrast", orientation=0)

    # Zamana bağlı yanıtları kaydet
    homo_responses = []
    contrast_responses = []

    # Homojen
    network.reset_activities()
    for step in range(num_iterations):
        # Manuel inference adımı
        level2_pred = network.level2_module.compute_prediction()
        n = config.NUM_NEURONS_L1
        for i, module in enumerate(network.level1_modules):
            module.r_td = level2_pred[i * n:(i + 1) * n]
            module.update_r(I=patches_homo[i], r_td=module.r_td)

        level2_input = np.concatenate([m.r for m in network.level1_modules])
        network.level2_module.update_r(I=level2_input, r_td=None)

        mod = network.level1_modules[1]
        homo_responses.append(np.sqrt(np.sum((mod.r - mod.r_td) ** 2)))

    # Orientation contrast
    network.reset_activities()
    for step in range(num_iterations):
        level2_pred = network.level2_module.compute_prediction()
        n = config.NUM_NEURONS_L1
        for i, module in enumerate(network.level1_modules):
            module.r_td = level2_pred[i * n:(i + 1) * n]
            module.update_r(I=patches_contrast[i], r_td=module.r_td)

        level2_input = np.concatenate([m.r for m in network.level1_modules])
        network.level2_module.update_r(I=level2_input, r_td=None)

        mod = network.level1_modules[1]
        contrast_responses.append(np.sqrt(np.sum((mod.r - mod.r_td) ** 2)))

    return {
        'homogeneous': np.array(homo_responses),
        'orientation_contrast': np.array(contrast_responses),
        'num_iterations': num_iterations,
    }

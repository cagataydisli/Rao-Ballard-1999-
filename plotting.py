"""
Görselleştirme fonksiyonları.
Rao & Ballard (1999) Fig 2-6 reprodüksiyonu.
"""

import numpy as np
import matplotlib.pyplot as plt
import config


def plot_receptive_fields(U, title="Receptive Fields", num_to_show=None,
                          patch_size=None, save_path=None):
    """Baz vektörlerini (receptive field'ları) görselleştir (Fig 2b,c).

    Args:
        U: (input_dim, num_neurons) baz vektör matrisi
        title: Grafik başlığı
        num_to_show: Gösterilecek RF sayısı (None = hepsi)
        patch_size: Patch boyutu (kare)
    """
    if patch_size is None:
        patch_size = config.PATCH_SIZE

    num_neurons = U.shape[1]
    if num_to_show is None:
        num_to_show = min(num_neurons, 32)

    ncols = 8
    nrows = int(np.ceil(num_to_show / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.5, nrows * 1.5))
    if nrows == 1:
        axes = axes.reshape(1, -1)

    for i in range(nrows * ncols):
        ax = axes[i // ncols, i % ncols]
        if i < num_to_show:
            rf = U[:, i].reshape(patch_size, patch_size)
            vmax = np.max(np.abs(rf))
            ax.imshow(rf, cmap='gray', vmin=-vmax, vmax=vmax,
                     interpolation='nearest')
        ax.axis('off')

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_level2_receptive_fields(network, num_to_show=None, save_path=None):
    """Level 2 RF'lerini Level 1 üzerinden görüntü uzayına yansıt.
    L2'nin j-inci nöronu için: RF_j = concat([U1_i @ U2[i*32:(i+1)*32, j]]) sonra
    3 örtüşen patch olarak 16×26 alan üzerinde birleştir.
    """
    import config
    U2 = network.level2_module.U  # (96, 128)
    num_l2 = U2.shape[1]
    if num_to_show is None:
        num_to_show = min(num_l2, 32)

    patch_size = config.PATCH_SIZE  # 16
    offset = config.PATCH_OFFSET    # 5
    total_w = patch_size + 2 * offset  # 26
    n = config.NUM_NEURONS_L1  # 32

    # Her L2 nöronu icin projeksiyon
    l2_rfs = []
    for j in range(num_to_show):
        combined = np.zeros((patch_size, total_w))
        weight_sum = np.zeros((patch_size, total_w))
        for i in range(3):
            U1_i = network.level1_modules[i].U  # (256, 32)
            l2_weights_i = U2[i*n:(i+1)*n, j]  # (32,)
            projected = (U1_i @ l2_weights_i).reshape(patch_size, patch_size)
            combined[:, i*offset:i*offset + patch_size] += projected
            weight_sum[:, i*offset:i*offset + patch_size] += 1
        combined /= np.maximum(weight_sum, 1)
        l2_rfs.append(combined)

    ncols = 8
    nrows = int(np.ceil(num_to_show / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2, nrows * 1.3))
    if nrows == 1:
        axes = axes.reshape(1, -1)
    for i in range(nrows * ncols):
        ax = axes[i // ncols, i % ncols]
        if i < num_to_show:
            rf = l2_rfs[i]
            vmax = np.max(np.abs(rf))
            ax.imshow(rf, cmap='gray', vmin=-vmax, vmax=vmax, interpolation='nearest')
        ax.axis('off')
    plt.suptitle('Level 2 Receptive Fields (projected to image space, cf. Fig 2c)',
                fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_loss_curve(loss_history, save_path=None):
    """Eğitim kayıp eğrisi."""
    plt.figure(figsize=(8, 4))
    plt.plot(loss_history, 'b-', linewidth=1)
    plt.xlabel('Epoch')
    plt.ylabel('Ortalama Reconstruction Error')
    plt.title('Eğitim Kayıp Eğrisi')
    plt.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_endstopping(results, save_path=None):
    """Endstopping length-tuning eğrileri (Fig 3c).

    Makale: 'Length-tuning curves for two error-detecting model neurons'
    """
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    lengths = results['lengths']
    ax.plot(lengths, results['error_responses'], 'k-o', markersize=4,
            label='Error response (r - r$^{td}$)', linewidth=2)
    ax.plot(lengths, results['r_responses'], 'b--', markersize=3,
            label='Level 1 response (r)', linewidth=1.5)
    ax.plot(lengths, results['r_td_responses'], 'r:', markersize=3,
            label='Predictive feedback (r$^{td}$)', linewidth=1.5)

    ax.set_xlabel('Bar length (pixels)', fontsize=12)
    ax.set_ylabel('Response', fontsize=12)
    ax.set_title('Endstopping: Length Tuning Curve (cf. Fig 3c)', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_error_neurons(error_vec, r_vec, r_td_vec, patch_size=None, save_path=None):
    """Error-detecting nöron yanıtlarını bar chart olarak göster (Fig 3a,b)."""
    if patch_size is None:
        patch_size = config.PATCH_SIZE

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Error (r - r_td) nöron bazında: U^T @ error
    axes[0].bar(range(len(r_vec)), r_vec - r_td_vec, color='black', width=0.8)
    axes[0].set_title('Error (r - r$^{td}$)')
    axes[0].set_xlabel('Neuron number')
    axes[0].set_ylabel('Response')

    axes[1].bar(range(len(r_vec)), r_vec, color='blue', width=0.8)
    axes[1].set_title('Level 1 responses (r)')
    axes[1].set_xlabel('Neuron number')

    axes[2].bar(range(len(r_td_vec)), r_td_vec, color='red', width=0.8)
    axes[2].set_title('Predictive feedback (r$^{td}$)')
    axes[2].set_xlabel('Neuron number')

    plt.suptitle('Error-detecting neuron responses (cf. Fig 3a)', fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_feedback_comparison(results, save_path=None):
    """Feedback açık/kapalı karşılaştırma (Fig 5a)."""
    fig, ax = plt.subplots(figsize=(7, 5))

    lengths = results['lengths']
    ax.plot(lengths, results['with_feedback'], 'k-o', markersize=4,
            label='With feedback', linewidth=2)
    ax.plot(lengths, results['without_feedback'], 'k--s', markersize=4,
            label='Without feedback', linewidth=2)

    ax.set_xlabel('Bar length (pixels)', fontsize=12)
    ax.set_ylabel('% maximum response', fontsize=12)
    ax.set_title('Effect of Feedback on Endstopping (cf. Fig 5a)', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_endstopping_distribution(degrees_fb, degrees_no_fb, save_path=None):
    """Endstopping derecesi dağılımı histogramları (Fig 5b)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    bins = np.arange(0, 110, 10)

    axes[0].hist(degrees_fb, bins=bins, color='gray', edgecolor='black')
    axes[0].set_xlabel('Degree of endstopping (%)')
    axes[0].set_ylabel('Number of neurons')
    axes[0].set_title('Model with feedback')
    axes[0].set_xlim(0, 100)

    axes[1].hist(degrees_no_fb, bins=bins, color='gray', edgecolor='black')
    axes[1].set_xlabel('Degree of endstopping (%)')
    axes[1].set_ylabel('Number of neurons')
    axes[1].set_title('Model without feedback')
    axes[1].set_xlim(0, 100)

    plt.suptitle('Distribution of Endstopping (cf. Fig 5b)', fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

    # İstatistikler
    endstopped_fb = np.sum(degrees_fb > 50)
    endstopped_no_fb = np.sum(degrees_no_fb > 50)
    total = len(degrees_fb)
    print(f"Feedback ile endstopped nöronlar (>50%): {endstopped_fb}/{total} "
          f"({100*endstopped_fb/total:.1f}%)")
    print(f"Feedback olmadan endstopped nöronlar (>50%): {endstopped_no_fb}/{total} "
          f"({100*endstopped_no_fb/total:.1f}%)")


def plot_orientation_contrast(results, save_path=None):
    """Orientation contrast yanıtları (Fig 6a)."""
    orientations = [0, 45, 90, 135]

    center_only = [results.get(f'center_only_{o}', 0) for o in orientations]
    same_surround = [results.get(f'same_surround_{o}', 0) for o in orientations]
    cross_surround = [results.get(f'cross_surround_{o}', 0) for o in orientations]

    x = np.arange(len(orientations))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, center_only, width, label='Center only', color='gray')
    ax.bar(x, same_surround, width, label='Same surround (iso)', color='darkgray')
    ax.bar(x + width, cross_surround, width, label='Cross surround (ortho)', color='white',
           edgecolor='black')

    ax.set_xlabel('Orientation (degrees)')
    ax.set_ylabel('Response')
    ax.set_title('Orientation Contrast Effects (cf. Fig 6a)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{o}°' for o in orientations])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_texture_temporal(results, save_path=None):
    """Texture'a zamana bağlı yanıt (Fig 6c)."""
    fig, ax = plt.subplots(figsize=(7, 5))

    iters = range(results['num_iterations'])
    ax.plot(iters, results['homogeneous'], 'k--', label='Homogeneous', linewidth=1.5)
    ax.plot(iters, results['orientation_contrast'], 'k-',
            label='Orientation Contrast', linewidth=2)

    ax.set_xlabel('Time (number of iterations)', fontsize=12)
    ax.set_ylabel('Response', fontsize=12)
    ax.set_title('Contextual Modulation Over Time (cf. Fig 6c)', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

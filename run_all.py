"""
Rao & Ballard (1999) - Hierarchical Predictive Coding
Ana çalıştırma scripti.

Kullanım:
    python run_all.py              # Tüm pipeline (eğitim + deneyler)
    python run_all.py --train-only # Sadece eğitim
    python run_all.py --exp-only   # Sadece deneyler (önceden eğitilmiş ağ gerekli)
"""

import argparse
import os
import numpy as np

import config
from train import train, load_network
from experiments import (
    run_endstopping_experiment,
    run_feedback_comparison,
    run_endstopping_distribution,
    run_orientation_contrast_experiment,
    run_texture_experiment,
)
from plotting import (
    plot_receptive_fields,
    plot_loss_curve,
    plot_endstopping,
    plot_error_neurons,
    plot_feedback_comparison,
    plot_endstopping_distribution,
    plot_orientation_contrast,
    plot_texture_temporal,
)


def run_training(args):
    """Adım 1: Ağı doğal görüntüler üzerinde eğit."""
    print("=" * 60)
    print("ADIM 1: EĞİTİM")
    print("=" * 60)

    network, loss_history = train(
        image_dir=args.image_dir,
        num_epochs=args.epochs,
        patches_per_epoch=args.patches_per_epoch,
        activation=args.activation,
        prior=args.prior,
        use_gaussian_window=True,
    )

    # Eğitim eğrisi
    os.makedirs(args.output_dir, exist_ok=True)
    plot_loss_curve(loss_history,
                    save_path=os.path.join(args.output_dir, "training_loss.png"))

    return network


def run_experiments(network, args):
    """Adım 2: Makale deneylerini çalıştır."""
    os.makedirs(args.output_dir, exist_ok=True)

    # --- Deney 1: Öğrenilmiş Receptive Fields (Fig 2b,c) ---
    print("\n" + "=" * 60)
    print("DENEY 1: Öğrenilmiş Receptive Fields (Fig 2b,c)")
    print("=" * 60)

    # Level 1 RF'ler (merkez modül)
    U_l1 = network.get_level1_receptive_fields(module_idx=1)
    plot_receptive_fields(U_l1, title="Level 1 Receptive Fields (cf. Fig 2b)",
                          num_to_show=32,
                          save_path=os.path.join(args.output_dir, "fig2b_level1_rf.png"))

    # Level 2 RF'ler
    U_l2 = network.get_level2_receptive_fields()
    # Level 2 RF'leri Level-1 nöron uzayında — doğrudan görselleştirmek
    # için Level-1 baz vektörleriyle çarpıyoruz
    print(f"Level 2 U boyutu: {U_l2.shape}")
    # Level 2'nin ilk 12 nöronunun efektif RF'lerini hesapla
    n_l1 = config.NUM_NEURONS_L1
    num_show_l2 = min(12, config.NUM_NEURONS_L2)
    # Merkez modülün katkısı
    U_l1_center = network.level1_modules[1].U  # (256, 32)
    effective_rfs = U_l1_center @ U_l2[:n_l1, :num_show_l2]  # (256, 12)
    plot_receptive_fields(effective_rfs,
                          title="Level 2 Effective RFs (cf. Fig 2c)",
                          num_to_show=num_show_l2,
                          save_path=os.path.join(args.output_dir, "fig2c_level2_rf.png"))

    # --- Deney 2: Endstopping (Fig 3) ---
    print("\n" + "=" * 60)
    print("DENEY 2: Endstopping (Fig 3)")
    print("=" * 60)

    endstopping_results = run_endstopping_experiment(network)
    plot_endstopping(endstopping_results,
                     save_path=os.path.join(args.output_dir, "fig3c_endstopping.png"))

    # Error neuron bar chart (kısa çubuk, Fig 3a)
    from experiments import create_bar_stimulus
    short_bar = create_bar_stimulus(length=5)
    error_short, r_short, r_td_short = network.get_error_responses(
        short_bar, module_idx=1, use_feedback=True
    )
    plot_error_neurons(error_short,
                       network.level1_modules[1].r,
                       network.level1_modules[1].r_td,
                       save_path=os.path.join(args.output_dir, "fig3a_error_neurons.png"))

    # --- Deney 3: Feedback Etkisi (Fig 5) ---
    print("\n" + "=" * 60)
    print("DENEY 3: Feedback Etkisi (Fig 5)")
    print("=" * 60)

    fb_results = run_feedback_comparison(network)

    # Normalize et (% maximum response)
    max_resp = max(np.max(fb_results['with_feedback']),
                   np.max(fb_results['without_feedback']))
    if max_resp > 0:
        fb_results_norm = {
            'lengths': fb_results['lengths'],
            'with_feedback': fb_results['with_feedback'] / max_resp * 100,
            'without_feedback': fb_results['without_feedback'] / max_resp * 100,
        }
    else:
        fb_results_norm = fb_results

    plot_feedback_comparison(fb_results_norm,
                             save_path=os.path.join(args.output_dir, "fig5a_feedback.png"))

    # Endstopping derecesi dağılımı (Fig 5b)
    degrees_fb, degrees_no_fb = run_endstopping_distribution(network)
    plot_endstopping_distribution(degrees_fb, degrees_no_fb,
                                  save_path=os.path.join(args.output_dir, "fig5b_distribution.png"))

    # --- Deney 4: Orientation Contrast (Fig 6a) ---
    print("\n" + "=" * 60)
    print("DENEY 4: Orientation Contrast (Fig 6a)")
    print("=" * 60)

    ori_results = run_orientation_contrast_experiment(network)
    plot_orientation_contrast(ori_results,
                              save_path=os.path.join(args.output_dir, "fig6a_orientation.png"))

    # --- Deney 5: Texture Temporal Response (Fig 6c) ---
    print("\n" + "=" * 60)
    print("DENEY 5: Texture Temporal Response (Fig 6c)")
    print("=" * 60)

    texture_results = run_texture_experiment(network)
    plot_texture_temporal(texture_results,
                          save_path=os.path.join(args.output_dir, "fig6c_texture.png"))

    print("\n" + "=" * 60)
    print("TÜM DENEYLER TAMAMLANDI!")
    print(f"Sonuçlar: {args.output_dir}/")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Rao & Ballard (1999) Hierarchical Predictive Coding"
    )
    parser.add_argument("--image-dir", default="images",
                        help="Doğal görüntü klasörü")
    parser.add_argument("--output-dir", default="results",
                        help="Sonuç çıktı klasörü")
    parser.add_argument("--epochs", type=int, default=config.NUM_TRAINING_EPOCHS,
                        help="Eğitim epoch sayısı")
    parser.add_argument("--patches-per-epoch", type=int,
                        default=config.PATCHES_PER_EPOCH,
                        help="Epoch başına patch sayısı")
    parser.add_argument("--activation", default=config.ACTIVATION,
                        choices=["linear", "tanh"],
                        help="Aktivasyon fonksiyonu")
    parser.add_argument("--prior", default=config.PRIOR,
                        choices=["gaussian", "kurtotic"],
                        help="Prior dağılımı")
    parser.add_argument("--train-only", action="store_true",
                        help="Sadece eğitim yap")
    parser.add_argument("--exp-only", action="store_true",
                        help="Sadece deneyleri çalıştır")
    parser.add_argument("--checkpoint", default=None,
                        help="Yüklenecek checkpoint dosyası")

    args = parser.parse_args()

    if args.exp_only:
        # Önceden eğitilmiş ağı yükle
        if args.checkpoint is None:
            ckpt = f"checkpoints/network_{args.activation}_{args.prior}.pkl"
        else:
            ckpt = args.checkpoint
        print(f"Ağ yükleniyor: {ckpt}")
        network = load_network(ckpt)
        run_experiments(network, args)
    elif args.train_only:
        run_training(args)
    else:
        # Tam pipeline
        network = run_training(args)
        run_experiments(network, args)


if __name__ == "__main__":
    main()

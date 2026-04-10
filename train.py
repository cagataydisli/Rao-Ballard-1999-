"""
Eğitim döngüsü.
Rao & Ballard (1999), Methods - Simulations bölümü.

Makale: "Level-1 basis vectors were learned first, followed by
the level-2 basis vectors."

İki aşamalı eğitim:
  Faz 1: Level-1 U öğren (top-down feedback yok)
  Faz 2: Level-1 U dondur, Level-2 U öğren
"""

import numpy as np
import os
import pickle
from network import HierarchicalNetwork
from data import load_natural_images, preprocess_images, extract_training_patches
import config


def train(image_dir="images", num_epochs=None, patches_per_epoch=None,
          activation=None, prior=None, use_gaussian_window=True,
          save_dir="checkpoints", seed=42):
    """İki aşamalı eğitim fonksiyonu.

    Faz 1: Level-1 baz vektörlerini öğren (top-down yok)
    Faz 2: Level-2 baz vektörlerini öğren (Level-1 dondurulmuş)
    """
    if num_epochs is None:
        num_epochs = config.NUM_TRAINING_EPOCHS
    if patches_per_epoch is None:
        patches_per_epoch = config.PATCHES_PER_EPOCH
    if activation is None:
        activation = config.ACTIVATION
    if prior is None:
        prior = config.PRIOR

    network = HierarchicalNetwork(activation=activation, prior=prior, seed=seed)

    images = load_natural_images(image_dir)
    filtered_images = preprocess_images(images)
    rng = np.random.RandomState(seed)

    # Eğitimi 2 faza böl
    phase1_epochs = int(num_epochs * 0.6)  # %60 Level-1
    phase2_epochs = num_epochs - phase1_epochs  # %40 Level-2

    loss_history = []

    # ========================================
    # FAZ 1: Level-1 U öğren (feedback yok)
    # ========================================
    print("=" * 60)
    print(f"FAZ 1: Level-1 eğitimi ({phase1_epochs} epoch, feedback yok)")
    print(f"Aktivasyon: {activation}, Prior: {prior}")
    print("-" * 60)

    network.k2 = config.K2_INIT
    network.train_step_count = 0

    for epoch in range(phase1_epochs):
        training_samples = extract_training_patches(
            filtered_images, patches_per_epoch,
            use_gaussian_window=use_gaussian_window, rng=rng
        )

        epoch_loss = 0.0
        for sample in training_samples:
            input_patches = list(sample)
            network.train_step_l1(input_patches)

            total_error = 0.0
            for i, module in enumerate(network.level1_modules):
                error = module.compute_error(input_patches[i])
                total_error += np.sum(error ** 2)
            epoch_loss += total_error

        avg_loss = epoch_loss / len(training_samples)
        loss_history.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1:4d}/{phase1_epochs} | "
                  f"Kayıp: {avg_loss:.6f} | k2: {network.k2:.6f}")

    print(f"Faz 1 tamamlandı. Son kayıp: {loss_history[-1]:.6f}")

    # ========================================
    # FAZ 2: Level-2 U öğren (Level-1 dondurulmuş)
    # ========================================
    print("\n" + "=" * 60)
    print(f"FAZ 2: Level-2 eğitimi ({phase2_epochs} epoch, Level-1 dondurulmuş)")
    print("-" * 60)

    # k2'yi sıfırla (Faz 2 için yeni başlangıç)
    network.k2 = config.K2_INIT
    network.train_step_count = 0

    for epoch in range(phase2_epochs):
        training_samples = extract_training_patches(
            filtered_images, patches_per_epoch,
            use_gaussian_window=use_gaussian_window, rng=rng
        )

        epoch_loss = 0.0
        for sample in training_samples:
            input_patches = list(sample)
            network.train_step_l2(input_patches)

            total_error = 0.0
            for i, module in enumerate(network.level1_modules):
                error = module.compute_error(input_patches[i])
                total_error += np.sum(error ** 2)
            epoch_loss += total_error

        avg_loss = epoch_loss / len(training_samples)
        loss_history.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1:4d}/{phase2_epochs} | "
                  f"Kayıp: {avg_loss:.6f} | k2: {network.k2:.6f}")

    print(f"Faz 2 tamamlandı. Son kayıp: {loss_history[-1]:.6f}")
    print("-" * 60)
    print("Eğitim tamamlandı!")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"network_{activation}_{prior}.pkl")
        save_network(network, save_path)
        print(f"Ağ kaydedildi: {save_path}")

    return network, loss_history


def save_network(network, path):
    """Ağı dosyaya kaydet."""
    state = {
        'level1_U': [m.U.copy() for m in network.level1_modules],
        'level2_U': network.level2_module.U.copy(),
        'k2': network.k2,
        'train_step_count': network.train_step_count,
        'activation': network.activation,
        'prior': network.prior,
    }
    with open(path, 'wb') as f:
        pickle.dump(state, f)


def load_network(path):
    """Kaydedilmiş ağı yükle."""
    with open(path, 'rb') as f:
        state = pickle.load(f)

    network = HierarchicalNetwork(
        activation=state['activation'],
        prior=state['prior']
    )
    for i, U in enumerate(state['level1_U']):
        network.level1_modules[i].U = U
    network.level2_module.U = state['level2_U']
    network.k2 = state['k2']
    network.train_step_count = state['train_step_count']

    return network


if __name__ == "__main__":
    network, loss_history = train()

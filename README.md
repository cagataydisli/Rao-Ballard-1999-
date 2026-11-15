# Rao & Ballard (1999) — yeniden uygulama

*Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects*,
Nature Neuroscience 2(1):79–87. Bu depodaki kod, makaledeki iki ağı (Fig 2b/c, 3, 5'teki endstopping ağı ve Fig 2d / Fig 6
ağı) yalnızca makaleden yola çıkarak kurmayı amaçlıyor. Her parametre `rb99/config.py` ve `rb99/fig6_model.py` içinde
`[PAPER]` (makalede yazıyor) ya da `[INFERRED]` (makalede yok, akıl yürütmeyle seçildi) olarak etiketli.

Bu kısmi bir yeniden üretimdir. Neyin tuttuğu, neyin tutmadığı ve nedenleri `docs/FINDINGS.md` içinde ayrıntılı yazılı.

## Özet sonuçlar

| Ölçüt | Makale | Model |
|---|---|---|
| Endstopped nöron, geri bildirimle (10 seed ort.) | 28/32 | 26.4/32 |
| Endstopped nöron, geri bildirimsiz | 5/32 | 4.3/32 |
| Optimal bar uzunluğu | ~4.5 px | 5.5 px |
| Fig 6a aynı yönelimli çevre bastırması (6 seed) | %85.3 | %84.8 |
| Fig 6b pop-out / tek çubuk | +%18.3 | +%23.9 |
| Fig 6b homojen / tek çubuk | −%10.4 | −%38.9 |
| Fig 6a dik çevre artışı | +%19.1 | −%1.6 (tutmuyor) |
| Fig 6c yönelim kontrastı − homojen | +%93.5 | −%9.5 (tutmuyor) |
| Fig 6a / 6b yalnız-çevre yanıtı (merkeze oranla) | 0.25 / 0.01 | 1.2 / 1.6 (tutmuyor) |

Şekiller: `runs/default_s0/` (Fig 2b, 3c, 5) ve `runs/fig6_summary/` (Fig 2d, 6a–c).

## Kurulum / çalıştırma

Python 3.11 ile denendi.

```bash
pip install -r requirements.txt

# veri (bir kez); data/ klasörü depoda yok
mkdir data
python make_photos.py                                                              # data/photos.npz (endstopping ağı)
curl -o data/IMAGES.mat     https://www.rctn.org/bruno/sparsenet/IMAGES.mat        # Fig 6 ağı (beyazlatılmış)
curl -o data/IMAGES_RAW.mat https://www.rctn.org/bruno/sparsenet/IMAGES_RAW.mat    # Fig 6 uyaran kalibrasyonu

python train.py --out runs/default_s0                      # eğit + Fig 5 istatistikleri
python train.py --out runs/x --set input_std=0.4 tie_U=true  # herhangi bir parametreyi değiştir
python make_figures.py runs/default_s0                     # fig2_rfs / fig3c / fig5 png
python diag_seeds.py 5                                     # seed ortalamalı özet (fb, nofb, e/r kontrastı, L1 boyutu)
python agg.py sweeps/fine2.jsonl rect                      # tarama sonuçlarının seed ortalaması
python sweep.py sweeps/g3.json sweeps/g3.jsonl 11          # paralel ızgara taraması
python show.py sweeps/g3.jsonl 20 "response=='rect'"       # en iyi satırlar
python diag.py input_std=0.25 window_sigma=3.0             # mekanizma teşhisi (e/r oranı vs bar uzunluğu)
python rsearch.py search3 sweeps/rs3.jsonl 110             # seed ortalamalı rastgele arama
python rsearch.py validate sweeps/rs3.jsonl 8 sweeps/val3.jsonl seeds=10,11,12,13,14,15,16,17,18,19  # ayrı seed doğrulaması
```

## Dosyalar

| Dosya | İçerik |
|---|---|
| `rb99/config.py` | Tüm parametreler, kaynak etiketleriyle |
| `rb99/data.py` | Görüntü yükleme, DoG (retina/LGN), Gaussian pencere, 16×26 bölge → 3 modül girdisi |
| `rb99/model.py` | Hiyerarşik ağ: eş. 7'nin kesin sabit noktası (doğrusal sistem), kurtotik prior için IRLS, Euler dinamiği, eş. 9 öğrenme |
| `rb99/experiments.py` | Bar uyaranı, uzunluk ayarı, endstopping indeksi, Fig 5b histogramı |
| `train.py`, `make_figures.py`, `sweep.py`, `show.py`, `diag.py` | Komut satırı araçları |
| `docs/FINDINGS.md` | Ne denendi, ne bulundu, neden henüz 1:1 değil |

## Mevcut durum

Gaussian prior + doğrusal model (makalenin Fig 3/5 için belirttiği gibi), makaledeki tüm parametreler aynen.
Varsayılan yapılandırma, aramada kullanılmamış 10 seed ortalaması: geri bildirimle **26.4/32** endstopped (makale 28/32),
geri bildirimsiz **4.3/32** (makale 5/32), optimal bar uzunluğu **5.5 px** (makale ~4.5). Tek çalıştırmalar (seed 0/1/2):
32/26/29 ve 5/4/7. Sonuç seed'e duyarlı (21–32); karşılaştırmayı seed ortalamasıyla yapın.
Makalede olmayan seçimler (dengesiz DoG, bar konumu, görüntüler vb.) ve gerekçeleri: `docs/FINDINGS.md` bölüm 2 ve 7.

Veri: `data/photos.npz` scikit-image örnek fotoğraflarından `make_photos.py` ile üretilir (FINDINGS bölüm 6);
`data/IMAGES_RAW.mat` alternatif.

## Fig 6 ağı (tanh + sparse prior)

`python train_fig6.py --seeds 0 1 2 3 4 5 --prefix runs/fig6v` → `python make_fig6.py runs/fig6v_s* --out runs/fig6_summary`.
Durum (temiz geometri, 6 seed; aşağıdaki "uyaran geometrisi" başlığına bakın): Fig 6a aynı yönelimli çevre bastırması ve
Fig 6b pop-out artışı 6/6 seed'de üretiliyor. Fig 6a dik çevre artışı, Fig 6c ve yalnız-çevre yanıtları üretilemiyor.
Ayrıntı: `docs/FINDINGS.md` bölüm 9–12 (bölüm 9–11 önceki turların kaydıdır; güncel sayılar bölüm 12'de).
Tanı araçları: `fig6_sweep.py`, `fig6_show.py`, `fig6_decompose.py`, `fig6_eval2.py`, `fig6_fbcheck.py`, `fig6_p55.py`.

### Fig 2d (lokalize RF'ler)
`python fig6_l1fast.py ad alpha=0.35 var_goal=0.3 floor=1 seed=0` ve `python fig6_l1show.py cikti.png ad` makaledeki Fig 2d'ye
benzeyen lokalize tabanı üretir (`runs/fig6_summary/fig2d_lokalize.png`). Bu taban Fig 6 etkilerini vermez; Fig 6 şekilleri
hâlâ varsayılan ağdan (`runs/fig6v_s*`) gelir. Ayrıntı: `docs/FINDINGS.md` bölüm 11.

### Fig 6 uyaran geometrisi (güncel varsayılan)
Fig 6 ölçümleri artık "temiz" geometriyle yapılır: merkez karesi merkez modülün 8×8 yamasıdır ve merkez/çevre beyazlatmadan sonra
birleştirilir, böylece ölçülen her etki yalnızca level-2 geri bildiriminden gelir (`fig6_fbcheck.py` ile doğrulanır).
Sonuçlar ve gerekçe: `docs/FINDINGS.md` bölüm 12. Bölüm 10'daki eski sayılar sızıntılı geometriyle alınmıştır.

## Açık kalanlar

- Lokalize RF tabanı (Fig 2d rejimi) tam Fig 6 ağında temiz geometriyle henüz ölçülmedi.
- Fig 6a dik çevre artışı, Fig 6c ve yalnız-çevre "hayalet" tahmini (FINDINGS 12.5).

## Notlar

- Makalenin PDF'i telif nedeniyle depoda yok.
- Bu deponun önceki, farklı bir uygulaması git geçmişinde duruyor (Nisan 2026 commit'leri).

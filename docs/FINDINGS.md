# Bulgular ve varsayımlar

## 1. Makaleden birebir alınanlar
- Mimari: 3 level-1 modülü (16×16, 5 px yatay kaydırma → 16×26 level-2 RF), modül başına 32 birim, level-2'de 128 birim (U_h 96×128).
- Denklemler: eş. 1–5, 7, 9; doğrusal f(x)=x; Gaussian prior'lar g(r)=αΣr², h(U)=λΣU².
- Parametreler: k1=0.5, σ²=1, σ_td²=10, α=1 (L1) / 0.05 (L2), λ=0.02, k2=1, her 40 girdide /1.015.
- Endstopping indeksi: (peak − plateau)/peak·100, plateau = L > 18 px ortalaması; >%50 = endstopped.
- Fig 5b kategorileri: makalede 0,10,…,100 etiketli 11 sütun var → en yakın %10'a yuvarlama.

## 2. Makalede olmayan, seçilenler (config'te `[INFERRED]`)
| Konu | Seçim | Gerekçe |
|---|---|---|
| Görüntüler | scikit-image nesne fotoğrafları (kameraman, astronot, kahve, kedi, roket) | Orijinal 5 görüntü bulunamadı (internette de arandı). Uzun kenarlı nesne görüntüleri orman dokularından daha iyi sonuç veriyor; `IMAGES_RAW.mat` alternatif |
| DoG | σc=1, σs=4, çevre ağırlığı 0.5 (dengesiz) | Bölüm 7 |
| Girdi ölçeği | DoG piksel std = 0.14 | k2=1 çevrimiçi öğrenme yalnızca küçük ölçekte kararlı; Fig 3c'deki r mertebesiyle uyumlu |
| Pencere | σ=3.44 px, tepe 1 | Arama + ayrı seed doğrulaması |
| Bar | 3 px kalın, yatayda 1 px kaydırılmış, koyu | Bölüm 7 |
| Çıkarım | eş. 7'nin kesin sabit noktası | "network converges…, then responses are used to adapt"; Euler de mevcut |
| Level-2 varyansı | `sigma2_l2=1` (modüler PE) | Tek-enerji okuması (=10) girdi ölçeği ×~10 ile eşdeğer çıktı |
| Okuma | işareti r'nin tepe değerine göre hizalanmış, doğrultulmuş hata | Fig 3a pozitif/negatif ayrı nöron olabilir diyor |
| Geri bildirimsiz | top-down terim tamamen çıkarılır | `zero_td` alternatifi pratikte aynı sonucu veriyor |

## 3. Temel bulgu: endstopping neyle sınırlanıyor
1. **Gaussian prior r ve U'nun ikisine birden** konunca MAP çözümü nükleer-norm düzenlemesine eşdeğer: level-1 yanıt
   varyansı var(r_k) = sqrt(v_k·λ) − λ, yani girdi varyansı **karekökle sıkışıyor**.
2. Level-2'nin dengede bıraktığı hata oranı her r-yönünde ≈ sqrt(α2·λ / v_rk); yani hata nöronları r uzayında
   ~C_r^(-1/2) whitening yapıyor. İki karekök arka arkaya → kısa/uzun bar arasında makaledeki ~10× e/r farkı için girdi
   varyansında ~10⁴ kat fark gerekir.
3. DoG whitening uzun-çizgi ve kısa-bar desenlerinin varyanslarını eşitliyor → ölçülen e/r: L=4'te ~0.1–0.25, L=25'te
   ~0.06–0.2 (makale: 0.15–0.65 → 0.015). Grafikte rtd her uzunlukta r'nin sabit bir oranı.
4. Denenip yetmeyenler: ölçek (0.03–64), DoG (1.6–60), pencere (2–6), tied/untied U, eğitim uzunluğu (2k–12k),
   başlangıç ölçeği, sonlu Euler iterasyonu (10–80), iki level-2 okuması, kurtotik prior (L1/L2).
5. **Seed duyarlılığı çok yüksek**: Gaussian prior dönmeye karşı dejenere olduğu için aynı yapılandırma seed'e göre
   4–22/32 veriyor. Izgara taramasındaki "en iyi" satırlar büyük ölçüde şanstı; karşılaştırmalar ≥5 seed ortalamasıyla yapılmalı.
6. Kaçış yolu (bölüm 4): DoG surround'u genişletip (σs=30) 5–26 px bandındaki doğal 1/f yapısını korumak ve küçük girdi
   ölçeği. Bu, kısa/uzun bar kontrastını ~1'den ~4'e çıkarıyor. Bedeli level-1'in düşük boyutlu kalması.
   Denenip yetmeyenler: dengesiz (non-zero DC) DoG, görüntüyü 90° döndürmek, küçük U_h başlangıcı + önce L1 eğitimi
   (dengeden uzak level-2), tek-enerji okuması (σ_l2=10).

## 4. Güncel en iyi yapılandırma (varsayılan config), 5 seed
| Ölçüt | Model | Makale |
|---|---|---|
| Endstopped (>%50), geri bildirimle | ort. 24.4/32 (seed'e göre 17–30) | 28/32 |
| Endstopped, geri bildirimsiz | ~0/32 | 5/32 |
| Ortalama optimal bar uzunluğu | ~4.8–5.1 px | ~4.5 px |
| Fig 5b (FB) histogram modu | %60 | %70 |
| Fig 3c / 5a şekli | tepe 4–5 px, sonra düşüş; geri bildirimsiz eğri doyuyor | aynı |

**Bilinen ödünleşim:** bu rejimde level-1 etkin olarak 2–3 boyutta (blob + türevleri); 32 birim bunların karışımı.
Fig 2b'deki RF'ler de aynı zarf içinde kaymış bloblara benziyor, yani açık bir çelişki yok. Ancak yönelimli, bara hizasız
birimler olmadığı için geri bildirimsiz koşulda makaledeki 5 "artık endstopped" nöron çıkmıyor. Level-1 boyutu arttıkça
(ölçek ↑ ya da pencere ↑) bağlam etkisi kayboluyor (Pareto taraması: ≥10 boyutta FB ≲ 15/32).
Plato bölgesinde hafif bir geri yükselme de var (r_td aşıp geri çekiliyor) → indeks ~%60, makalede ~%70–80.

## 5. Kalan uyumsuzlukların kökü: tek DoG iki zıt yöne çekiyor (tur 4)
- **Geri bildirimsiz endstopping (makale 5/32, yayılmış histogram)** bar ölçeğinde surround inhibisyonu ister → küçük σs
  (≈8). σs=8, pencere 2.75, ölçek 0.34 ile geri bildirimsiz histogram [11.7, 7.6, 2.6, 1.5, 1.9, …, 3.2] — makaledeki
  [11, 5, 2, 3, 2, 4, 2, 0, 2, 0, 1] ile neredeyse aynı (6.3/32). Ama geri bildirimle yalnızca ~12/32.
- **Bağlam etkisi (makale 28/32)** 5–26 px bandının whiten edilmemesini ister → büyük σs (≈30). O zaman geri bildirimsiz ~0.
- L1 boyutu tek başına belirleyici değil: σs=8'de L1 4 boyutta bile bağlam kayboluyor.
- Teorik neden: modüler okumada level-2 eşiği α2·λ = 0.001; level-1'in aktiflik eşiği v > λ'ya karşılık gelen r-varyansı
  hemen hemen aynı yere düşüyor → level-1'e eklenen her mod level-2'de kendinden tahmin ediliyor.
- Tek-enerji okuması (σ_l2 = σ_td² = 10) eşikleri ayırıyor, ama iyi tahmin için çok büyük r-varyansı gerekiyor; büyük
  ölçekte k2=1 ile başlayan öğrenme dengeye gelemiyor (L1 boyutu ~16'da, e/r ~0.68'de takılıyor, ölçek 5–80 denendi).
  Yani makalenin k2 programı modüler okumayı destekliyor.
- Denenip etkisiz: bar genişliği 1–3, dikey bar kayması 0.5–1 px, görüntü alt kümeleri, DoG kenar boşluğu düzeltmesi
  (stimulus tuvali artık ≥4σs sıfır dolgulu; sonuç değişmedi).

## 6. Bekletilen seed doğrulaması (aşırı uydurma kontrolü)
120 yapılandırmalık rastgele arama 3 seed ile yapıldı; en iyi 8 aday + varsayılan, aramada kullanılmamış 10 seed'de
(10–19) aynı hedefle yeniden ölçüldü. Aramanın birincisi 20.9 → 30.5'e kötüleşti (şans). Varsayılan: FB 21.1/32 (11–30).
Sağlam en iyi: σs=30, pencere 3.4, ölçek 0.108, bar 1 px, 8000 girdi → FB 27.5/32 (21–32), noFB 0, opt 6.0 px.
Nesne fotoğraflarıyla (scikit-image: kameraman, astronot, kahve, kedi, roket; `data/photos.npz`) varsayılan
yapılandırma FB 27.6/32 (5 seed), kontrast 4.3 — Olshausen orman görüntülerinden belirgin daha iyi; noFB yine ~0.

## 7. Ödünleşimin kırılması (tur 5) — GÜNCEL VARSAYILAN
İki yeni serbest seçenek, ikisi de makalede belirtilmemiş:
1. **Dengesiz DoG** (G(σc=1) − 0.5·G(σs=4)): dar çevre bar ölçeğinde bastırma verir; sıfırlanmayan düşük frekans payı
   modüller arası korelasyonu (bağlam etkisini) korur. Tek dengeli DoG bu ikisini aynı anda yapamıyordu (bölüm 5).
2. **Bar yatayda 1 px kaydırılmış** (`bar_dx=1`): tam ortalanmış bar yalnızca çift-simetrik "blob" modunu uyarır, bu
   yüzden bütün birimler aynı eğriyi verir. Kaydırma tek-simetrik modları uyarır; onların yanıtı uzun barda kendiliğinden
   söner → geri bildirimsiz endstopping'in birimler arasında YAYILMASI. Makale dayanağı: Fig 3c nöron 2 tek-simetrik RF'li
   ve bara güçlü yanıt veriyor; tam ortalanmış barda bu imkânsız.
Ek: bar kalınlığı 3 px (Fig 3a'daki çizim), pencere σ=3.44, ölçek 0.14, nesne fotoğrafları (`data/photos.npz`).

Arama: 110 yapılandırma × 3 seed; en iyi 8 aday aramada kullanılmamış 10 seed'de (10–19) doğrulandı. Seçilen aday:

| Ölçüt | Model (10 ayrı seed ort.) | Makale |
|---|---|---|
| Endstopped, geri bildirimle | 26.4/32 (21–32) | 28/32 |
| Endstopped, geri bildirimsiz | 4.3/32 | 5/32 |
| Optimal bar uzunluğu | 5.5 px | ~4.5 px |
| FB histogramı (0..100%) | [1, .5, .4, 1.2, 1.7, 2.1, 3.5, 4.9, 5.3, 4, 7.4] | [0,0,0,1,1,2,6,11,6,4,1] |
| noFB histogramı | [18, 4.7, 2.8, .8, 1.3, .3, .4, .5, .6, .7, 1.9] | [11,5,2,3,2,4,2,0,2,0,1] |

Seed 0/1/2 tek çalıştırmaları: FB 32/26/29, noFB 5/4/7, azalma %84/%92/%76 (makale %82).
Kalan farklar: FB histogramı %100 kutusunda fazla birim (hata işaret değiştirince doğrultma sıfıra kırpıyor), noFB'de
%0 kutusu fazla dolu (18'e karşı 11), optimal uzunluk ~1 px uzun, seed duyarlılığı (21–32). Level-1 hâlâ 2–3 etkin modda.
Kurul notu: argon dengesiz DoG'un küçük ölçekte işe yaramayacağını öngörmüştü; ölçüm bunu doğrulamadı. astra'nın bar
konumu önerisi geri bildirimsiz yayılımı çözdü.

## 8. Açık adaylar (sonraki adımlar)
- Dönme simetrisini kıran, makaleyle çelişmeyen bir öğrenme düzeni (sıralı L1→L2 eğitimi, PCA-benzeri başlatma).
- Orijinal görüntülere yakın daha düşük-frekans ağırlıklı görüntüler (makaledeki görüntüler büyük nesneler/kenarlar içeriyor).
- Kurtotik prior Fig 3/5 için KULLANILMAYACAK: makale onu yalnızca Fig 2d/Fig 6 ağı için belirtiyor (kullanıcıyla netleştirildi).
- Fig 6 ağı (tanh, kurtotik prior, 3x3 modül 8x8, 64 level-2 birimi, prewhitened 10 görüntü) ayrı yapılandırma olarak kurulmadı.

## 9. Fig 2d / Fig 6 ağı (ikinci ağ) — ilk kurulum, SONUÇ: Fig 6 yeniden üretilemedi
Kod: `rb99/fig6_model.py` (`Fig6Config`, `Fig6Net`, `Fig6Images`), `rb99/fig6_stimuli.py`, `rb99/fig6_experiments.py`,
`train_fig6.py`, `make_fig6.py`. Çalıştırma: `python train_fig6.py --seeds 0 1 2 3 4 5` → `runs/fig6_s*`;
`python make_fig6.py` → `runs/fig6_summary/{fig2d_rfs,fig6a,fig6b,fig6c}.png`, `fig6_numbers.json`.
Endstopping ağına ve `rb99/config.py`'ye dokunulmadı.

### 9.1 Makaleden birebir
3 seviye; f=tanh (L1, L2); kurtotik prior g=αΣlog(1+r²); pencere yok; 9 modül (3×3), her biri 8×8, 32 birim,
14×14 bölge (→ 3 px kaydırma); L2 64 birim (288 → 64); 10 önceden beyazlatılmış görüntü (`data/IMAGES.mat`);
U'nun her baz vektörünün kazancı var(r_i) eşit kalacak şekilde uyarlanıyor (Olshausen & Field 1997); önce L1, sonra L2
öğreniliyor; eş. 7 dinamiği ve eş. 9 öğrenmesi; hata nöronu = r − r_td.
Diğer ağdan aynen alınanlar: k1=0.5, σ²=1, σ_td²=10, α2=0.05, λ=0.02, L1 için k2=1 ve /1.015 her 40 girdide.

### 9.2 Makalede olmayan / diğer ağdan SAPAN seçimler (config'te `[INFERRED]`)
| Konu | Seçim | Gerekçe |
|---|---|---|
| α1 | **0.044** (diğer ağda 1) | tanh girdiyi |I|<1'e bağlıyor; α1=1 ile var(r) hedefe ulaşamıyor, kazanç kuralı birimleri sıfıra çekiyor (ölçüldü). 0.044 = sparsenet ağırlığı (2·0.01·2.2), r = a/0.316 |
| var(r) hedefi | 1.0 | sparsenet VAR_GOAL=0.1, a = 0.316·r |
| Kazanç tabanı | g ≥ sqrt(α1σ²) | Bu değerin altında kazancı düşürmek var(r)'yi artık artırmıyor → kural birimi öldürüyor (ölçüldü) |
| Kazanç hızları | var_eta 0.01, üs 0.02 (girdi başına) | sparsenet değerleri |
| Ortak U | 9 modül tek U, eş. 9 modüller üzerinden TOPLAM | Fig 2d tek set gösteriyor; toplam = ortak enerjinin gradyanı |
| L1 eğitim uzunluğu | 24000 girdi (k2 → 1e-4) | 12000'de (k2≈0.01) RF'ler hâlâ gürültülü |
| L2 öğrenme hızı | k2_h başlangıç **0.01** (diğer ağda 1) | k2=1'de her güncelleme |U_h sütunu|'nun ~5 katı, sütunlar tek yöne çöküyor (λmax ~250) |
| L2 eğitimi | 8000 girdi, U sabit; U_h'ye kazanç uyarlaması YOK | "basis vectors in U" harfiyen; denenen U_h kazancı çöktü |
| σ_l2 | 1 (modüler PE) | bölüm 2 ile aynı |
| Euler adımı | k1·dt, her seviye için 1/L ile sınırlı | k1=0.5 L2'de ıraksıyor; eğitimde 200, değerlendirmede 800 iterasyon (L1 ~%1 içinde yakınsıyor) |
| Görüntü ölçeği | IMAGES.mat olduğu gibi (piksel std 0.28) | tanh aralığında |
| Uyaranlar | 14×14 alan, beyaz zemin 0, siyah −c; aynı beyazlatma filtresi (f·exp(−(f/0.4)⁴), IMAGES_RAW→IMAGES r=0.9995 doğrulandı) + aynı kazanç | eğitim girdisiyle aynı ön işleme |
| Geometri (ikonlardan) | merkez = ortadaki 10×10 kare, çevre = 2 px halka; ızgara periyodu 4 px kare dalga; doku barları 3×1 px, konumlar Fig 6b ikonundan; rastgele doku 1 px barlar, uzunluk 2–5, %40 siyah | makalede boyut yok |
| Kontrast | c = 0.25 ham-görüntü std | en iyi nöronun merkez ızgara yanıtı ~0.6 olsun diye (makale 0.76); 0.03–0.5 da denendi (9.4) |
| Nöron başına uyaran | yönelim (8) × faz (4) / bar düzeni yönü (2) × kayma (±1 px) / doku yönü (2) — merkez-yalnız yanıtı en büyük olan | fizyolojideki "optimal uyaran" |
| Ortogonal çevre fazı | 4 fazın ortalaması | makalede yok |
| Okuma | merkez-yalnız yanıtta hata işaretine hizalanmış, doğrultulmuş r − r_td | bölüm 2 "rect" ile aynı |
| Nöron seçimi | her panelde merkez modülün, panelin merkez-yalnız uyaranına en güçlü yanıt veren hata nöronu (tek kural); popülasyon = merkez yanıtı ≥ maks.'ın %50'si | panel başına ayar yok |
| Fig 6c tonik | iterasyon 40–70 ortalaması | makale eğrisi ~20'den sonra düz |

### 9.3 Sonuçlar (6 seed, 0–5; seçilen nöron ortalaması [aralık]; popülasyon medyanı)
| Ölçüt | Makale | Model, seçilen nöron | Popülasyon |
|---|---|---|---|
| 6a aynı-yönelim çevre bastırması | %85.3 | %2.3 [1.9, 3.0] | %2.2 (18 nöron) |
| 6a ortogonal çevre artışı | +%19.1 | −%8.5 [−10.4, −7.3] | −%6.1; artış 0/18 |
| 6a çevre-yalnız / merkez | 0.25 | 0.00–0.02 | 0.0 |
| 6a sıralama (iso<c<orth, sur<c) | — | 0/6 seed | 0/18 |
| 6b pop-out en büyük | evet (+%18.3 tek bara göre) | 0/6 seed; +%1.2 [−8.9, +15.1] | %11 (45 nöron) |
| 6b homojen vs tek bar | −%10.4 | +%44.8 [+18, +63] | +%11.9 |
| 6c tonik fark (OC − hom)/hom | +%93.5 | −%2.4 [−16.5, +10.4]; 3/6 seed OC>hom | +%4.5; %64 nöronda OC>hom |
| Ham yanıtlar 6a (c, iso, orth, sur) | .76 .11 .91 .19 | .56 .55 .51 .01 | |
| Ham yanıtlar 6b (tek, hom, pop, sur) | 1.15 1.03 1.36 .01 | .047 .068 .048 .021 | |
Geri bildirim kaldırılınca (hata = r) 6a bastırması %1.5 → modeldeki küçük bastırmanın neredeyse tamamı L1'in kendi
doğrusal-olmayanlığından, L2 tahmininden değil. Fig 6c'de makaledeki ilk sıçrama + düşüş yok; yanıt monoton yükseliyor.

**Fig 2d:** RF'ler yönelimli (spektral güç yoğunlaşması medyan 0.77, ±22.5° içinde) ama çoğu 8×8'i dolduran 2–4
devirli ızgaralar; yerelleşme zayıf (ağırlık katılım oranı medyan 20/64 piksel). Birkaç kenar/bar ve 1–2 DC benzeri
birim var. Makaledeki gibi açıkça yerel Gabor değil — kısmi uyum.

### 9.4 Duyarlılık (tarama, tek seed, ayrı L1 varyantları)
α1 ∈ {0.044, 0.1, 0.3, 1}, var hedefi ∈ {0.02, 0.1, 0.3, 1}, toplam/ortalama U güncellemesi, kontrast 0.03–0.5:
hiçbirinde 6a'da ortogonal artış veya 6b'de pop-out-en-büyük çıkmadı. Düşük kontrastta (≤0.06) iso bastırması
popülasyonda %20–38'e çıkıyor (makale %85), ortogonal hep −%6…−%14. 6c'de OC>hom tüm varyantlarda zayıf pozitif
(+%5…+%22, nöronların %60–90'ı) — ama 6 seed'lik ana çalıştırmada seçilen nöronda işaret bile tutarlı değil.

### 9.5 Neden tutmuyor (gözlem + olası sebepler, kanıtlanmadı)
- L2, doğal r'nin varyansının ~%88'ini açıklıyor; ızgarada da geri bildirim seçilen nöronun hatasını ~%75 azaltıyor
  (r ≈ 2.2 → r − r_td ≈ 0.56), ama bu azalma çevreden BAĞIMSIZ (merkez-yalnız, iso, ortogonal hepsinde aynı oran).
  Yani L2 merkez modülün r'sini büyük ölçüde merkez modülün kendisinden (288 girdinin içinde) tahmin ediyor; komşu
  modüllerin bağlamı tahmine anlamlı katkı yapmıyor. Makaledeki mekanizma (yönelim boyunca uzanan korelasyon) bu
  L1 tabanında (yerel olmayan, yüksek frekanslı ızgaralar) zayıf.
- tanh, r_td'yi |·|<1'e sınırlıyor; var(r)=1 ölçeğinde güçlü yanıtlar zaten tahmin edilemez.
- Makalenin bu ağ için sayısal parametreleri (α, σ, k2, kontrast, uyaran boyutları) yok; seçimlerimiz farklı bir rejime
  düşmüş olabilir. Özellikle L1 RF'lerinin yerel olmaması (9.3) muhtemelen ana eksik.
- Açık adaylar: O&F tarzı daha uzun/yavaş L1 eğitimi (yerel Gabor için), L2'ye de kazanç uyarlaması, σ_td² küçültme.


## 10. Fig 6 ağı — ikinci tur (taramalar, kurul turu 6, ayrıştırma)
Bölüm 9'daki ilk kurulum (hedef var(r)=1) hiçbir Fig 6 etkisini vermiyordu. ~45 yapılandırma tarandı
(`fig6_sweep.py`, `sweeps/f6a–f6d.jsonl`), ardından en iyi rejim 6 seed ile kaydedildi (`runs/fig6v_s0..5`).

**Belirleyici parametre: level-1 hedef varyansı.** `var_goal=0.1` (artık varsayılan), α1=0.044, α2=0.05.
6 seed, alt ajanın seçim kuralı ("merkez-yalnız hatası en büyük nöron"), doğrultulmuş okuma, 10×10 merkez, kontrast 0.25:

| Ölçüt | Makale | Model: ortalama [aralık] | Kaç seed'de doğru yön |
|---|---|---|---|
| 6b pop-out / tek bar | +%18.3 | +%34 [+11, +60] | 6/6 (pop-out en büyük) |
| 6b homojen / tek bar | −%10.4 | −%93 [−100, −68] | 6/6 (ama fazla güçlü) |
| 6c yönelim kontrastı − homojen | +%93.5 | +%58 [−4, +87] | 5/6 |
| 6a aynı yönelimli çevre bastırması | %85.3 | %51 [2, 100] | 6/6 (çok değişken) |
| 6a dik çevre artışı | +%19.1 | −%35 [−71, −6] | 0/6 |

Popülasyon medyanları (seçilen nöron değil, yanıt veren tüm nöronlar) çok daha zayıf: 6b pop-out −%19, 6c +%6.
Yani etkiler seçilen nörona özgü; makale de tek bir nöron gösteriyor, ama bu sağlamlık hakkında bir uyarıdır.

**İşe yaramayanlar:** level-2 sparsity α2 = 0.5–8 (etkileri siler), level-2 içinde 1/σ_td² (siler), güçlü level-1
sparsity α1 = 0.15–1 + girdi ölçeği 2–3 (kurulda argon'un önerisi; 11 yapılandırma, hiçbiri düzeltmedi),
level-2 kazanç uyarlaması, 8×8 ya da 6×6 merkez (6c işaret değiştiriyor), daha yüksek uyaran kontrastı (6a bastırması kayboluyor).

**Ayrıştırma (`fig6_decompose.py`, kurulda astra'nın önerisi):**
- Uyaranı bütün olarak beyazlatma filtresinden geçirmek, çevre eklendiğinde MERKEZ modülün kendi girdisini %27 değiştiriyor
  (filtre sızıntısı). Merkez girdisi sabitlenince iyi sürülen nöronlarda (seed 0, 2) makaleye benzer tablo: aynı yönelimli çevre
  %57–70 bastırma, dik çevre +%4…+%12. Diğer seed'lerde tutmuyor.
- "En büyük hata" kuralı 3/6 seed'de r≈0 olan (uyaranla sürülmeyen) nöronları seçiyor.
- Sürüşe göre seçim (`fig6_eval2.py`: merkez ızgaraya |r|'si en büyük nöron) + düşük kontrast: dik çevre artışı 4–5/6 seed'de
  pozitif (+%9…+%30), ama bu kez aynı yönelimli çevre hatayı azaltmak yerine artırıyor. En iyi sürülen nöronun merkez-yalnız
  hatası zaten çok küçük (level-2 yanıtın ~%97'sini tek başına merkezden tahmin ediyor).
- Uyaranları beyazlatmadan sunmak (ikonlardaki keskin siyah-beyaz) sorunu çözmüyor: yanıtlar tanh sınırını aşıyor.

**Sonuç:** 6b ve 6c niteliksel olarak üretiliyor; 6a'nın iki yarısı (bastırma + dik çevre artışı) aynı nöron seçimi ve aynı
kontrastta birlikte üretilemiyor. Etkiler düşük kontrasta ve seçim kuralına duyarlı. Fig 2d RF'leri yönelimli ama lokalize değil.
Açık soru: makaledeki okuma (yalnız-çevre çubuğu +0.19 → muhtemelen |hata|) ve Fig 6c'deki erken sıçrama (level-2'nin
level-1'den yavaş olması gerekir; bizim eğrimiz monoton).


## 11. Fig 6 ağı — üçüncü tur (RF lokalizasyonu ve okuma biçimi)

### 11.1 Fig 2d: lokalize RF'ler elde edildi
Araç: `fig6_l1fast.py` (level-1'i bağımsız 8×8 yamalarla, batch=100, 4000 batch eğitir; amaç fonksiyonu ve dinamik
`Fig6Net.learn_l1` ile aynı), `fig6_l1show.py`. Çıktılar `sweeps/l1/*.npz`, şekil `runs/fig6_summary/fig2d_lokalize.png`.

Ölçüt: RF ağırlık karesinin katılım oranı (PR; 1 = yamayı dolduruyor), PR<0.35 olan birim sayısı, medyan uzamsal frekans.

| Yapılandırma (ölçek 1, σ²=1) | PR medyan | lokalize (/32) | frekans (devir/px) | kurtosis |
|---|---|---|---|---|
| α1=0.044, var=1 (eski, sparsenet eşdeğeri) | 0.39 | 14 | 0.29 | 5 |
| α1=0.044, var=0.1 (Fig 6 varsayılanı) | 0.39 | 10 | 0.25 | 7 |
| α1=0.35, var=0.3, kazanç tabanı √α | 0.27 | 25 | 0.24 | 16 |
| α1=0.6, var=1, kazanç tabanı √α | 0.31 | 20 | 0.23 | 18 |
| α1=0.044, 64 birim (kontrol) | 0.29 | 52/64 | 0.34 | 5 |

- α1=0.35 rejimi 4 seed'de tekrarlandı (PR 0.26–0.27, 22–25 lokalize birim). RF'ler makaledeki Fig 2d gibi: lokalize yönelimli
  kenar/çubuklar, bir koyu DC birimi, birkaç zayıf-gürültülü birim.
- Çürütülen hipotezler: (a) k2=1 tek-örnek güncellemesinin kararsızlığı (kararlı batch eğitimi aynı ızgaraları veriyor),
  (b) çıkarımın yakınsamaması (600 iterasyon: değişmedi), (c) eğitim süresi (3 kat: değişmedi), (d) tanh (doğrusal: aynı).
- Asıl neden: 32 birim 64 piksel için sparsenet ağırlığı (α1=0.044) kodu seyrek yapmıyor (birimlerin ~%60'ı aktif). Daha güçlü
  önsel gerekiyor; ama kazanç uyarlaması tabansız olursa birimler ölüyor (kazanç → 0). Kazanç tabanı √(α1σ²) ile çalışıyor.
  Önceki turda "güçlü sparsity işe yaramadı" sonucu yanıltıcıydı: orada girdi ölçeği de büyütülmüştü ve etkin ağırlık α1/ölçek²
  değişmemişti.
- Not: bu rejimde kazançların hepsi tabanda duruyor (fiilen sabit normlu taban); "eşit varyans" uyarlaması etkin değil. [INFERRED]

### 11.2 Lokalize RF'ler Fig 6'yı düzeltmiyor
`fig6_l2sweep.py` lokalize tabanı tam ağa takıp level-2'yi eğitir (`sweeps/f6e–f6g.jsonl`, seed 0, 22 yapılandırma: 6 taban ×
α2 ∈ {0.05, α1, 1, 1.5, 3}, level-2 içinde σ²=1/10, level-2 kazanç uyarlaması; kontrast 0.25/0.5/1; rect/abs; iki seçim kuralı).
- 6a bastırması en fazla %50 (çoğunda %1–20), dik çevre artışı tek tük ve tutarsız; 6b pop-out ve 6c farkı çoğunda kayboluyor.
- Yani Fig 2d'yi veren rejim ile 6b/6c'yi veren rejim (bölüm 10, var=0.1, α1=0.044) farklı; ikisi birlikte elde edilemedi.
- Ortak gözlem: level-2, merkez modülün r'sini çevreden bağımsız olarak %80–90 oranında tahmin ediyor (oto-kodlama).
  log(1+r²) önseli sıfır civarında düzgün (eşik yok), bu yüzden level-2 kısmi örüntüye de orantılı yanıt veriyor.

### 11.3 Okuma biçimi
Makale sayıları: 6a yalnız-çevre 0.19 (merkezin %25'i), 6b yalnız-çevre 0.01, 6b homojen yalnızca −%10.
- Doğrultulmuş (rect) okuma: yalnız-çevrede e = r − r_td < 0 olduğundan 0 verir; 6a'daki 0.19 ancak merkez girdisine filtre
  sızıntısı varsa açıklanır.
- Mutlak değer (abs): 6a'daki 0.19'u doğal olarak verir (hayalet tahmin). 6b'deki 0.01 ile de tutarlı olabilir, ama ancak seyrek
  çubukların merkeze neredeyse hiç tahmin üretmemesi şartıyla (6b homojen bastırmanın yalnızca %10 olması bununla uyumlu).
- Bizim modelde (6 seed, bölüm 10 ağı): abs ile 6a yalnız-çevre/merkez = 0.05–2.2 (makale 0.25), ama 6b yalnız-çevre/tek çubuk
  = 0.7–1.5 (makale 0.01) ve 6c farkı +%1…+%22'ye düşüyor. rect ile 6b/6c tutuyor, 6a yalnız-çevre 0.
- Sonuç: makalenin sayıları tek başına okuma biçimini belirlemiyor; |hata| makaleyle çelişmeyen tek sızıntısız okuma, ama bizim
  level-2'miz çubuk dokusunda fazla "hayalet tahmin" ürettiği için abs altında 6b bozuluyor. Varsayılan rect kaldı.
  Makale sayıları, level-2'nin ızgara çevresinde güçlü (%85), seyrek çubuklarda zayıf (%10) tahmin yaptığını, yani eşikli/doğrusal
  olmayan davrandığını ima ediyor; bizim level-2'miz bunu yapmıyor. Asıl eksik bu.


## 12. Fig 6 ağı — dördüncü tur (kurul turu 8: level-2 ve uyaran geometrisi)

### 12.1 Tanı düzeltildi: level-2 merkezi kendi kendinden tahmin etmiyor
Bölüm 9–11'deki "level-2 merkez modülü oto-kodluyor" tanısı yanlıştı. `fig6_p55.py` (argon'un önerdiği ölçüm): doğrusallaştırılmış
level-2 tahmincisinde merkez→merkez bloğunun payı yalnızca 0.19 (tr P55/32), level-2 birimlerinin ağırlık enerjisi 9 modüle eşit
yayılmış (en güçlü modül payı 0.14 ≈ 1/9). Asıl neden uyaran geometrisi: 10×10 "yalnız merkez" ızgarası çevre modülleri de merkezin
%78'i kadar sürüyor (aynı yönelimli çevre eklenince %86). Level-2 için iki koşul neredeyse aynı.

### 12.2 Geri bildirim kontrolü: önceki "başarıların" bir kısmı geri bildirimden gelmiyordu
`fig6_fbcheck.py` her paneli geri bildirim açık/kapalı ölçer (6 seed). Merkez karesi merkez modülün yamasından küçükse (6×6, 4×4)
ya da uyaran bütün olarak beyazlatılıyorsa, çevre doğrudan merkez modülün girdisine giriyor ve etkiler geri bildirim KAPALIYKEN de
çıkıyor (ör. 4×4 merkezde aynı yönelimli çevre bastırması geri bildirimsiz %100; 6×6 ve kontrast 1.5'te dik çevre artışı
geri bildirimli +%15, geri bildirimsiz +%11). Bu ayarlarda görülen dik çevre artışı (+%13…+%20) ve 6c farkı bu yüzden makalenin
mekanizması (level-2 tahmini) sayılamaz. Bölüm 10'daki 6b/6c sayıları da bütün-uyaran beyazlatmasıyla (sızıntılı) ölçülmüştü;
aynı çekince onlar için de geçerli.

### 12.3 Yeni varsayılan: temiz geometri (yalnızca geri bildirim etkisi)
`rb99/fig6_stimuli.py: COMPOSE="post"` (merkez ve çevre alanları ayrı beyazlatılır, maske sonra uygulanır) ve merkez karesi =
merkez modülün 8×8 yaması (satır/sütun 3..10). Bu durumda merkez modülün girdisi tüm koşullarda aynıdır; geri bildirim kapalıyken
her etki tam 0'dır. `rb99/fig6_experiments.py: PANELS` (üç panel için merkez (3,11), kontrast 0.25), okuma `abs` (|r − r_td|). [INFERRED]

6 seed (`runs/fig6v_s0..5`, bölüm 10 ağı; seçilen nöron = merkez-yalnız hatası en büyük birim):

| Ölçüt | Makale | Model: ortalama [aralık] | Popülasyon medyanı |
|---|---|---|---|
| 6a aynı yönelimli çevre bastırması | %85.3 | %84.8 [78.7, 91.5] | %83.7 |
| 6a dik çevre artışı | +%19.1 | −%1.6 [−2.8, −0.3] | −%1.8 |
| 6a yalnız çevre / merkez | 0.25 | 1.2 [1.1, 1.2] | 1.2 |
| 6b pop-out / tek çubuk | +%18.3 | +%23.9 [17.0, 32.0] | +%17.0 |
| 6b homojen / tek çubuk | −%10.4 | −%38.9 [−84.3, −6.5] | −%26.5 |
| 6b yalnız çevre / tek çubuk | 0.01 | 1.6 [1.2, 1.9] | 1.2 |
| 6c yönelim kontrastı − homojen | +%93.5 | −%9.5 [−22.2, −1.0] | −%9.6 |

- Tutanlar: 6a bastırması (6/6 seed, popülasyonda da), 6b pop-out artışı (6/6) ve homojen bastırma yönü (6/6).
- Tutmayanlar: 6a dik çevre artışı (dik çevre merkez tahminini ne artırıyor ne azaltıyor: −%2), yalnız-çevre yanıtları (level-2
  çevreden merkeze tam boy "hayalet" tahmin üretiyor; makalede 0.25 ve 0.01), 6c.
- Kontrasta bağımlılık: 6a bastırması kontrast 0.25–0.5'te %80–90, 0.8 ve üstünde %10'un altına iniyor. Neden (kurulda iki üye de
  işaret etti): r_td = tanh(·) mutlak değerce 1'i geçemez; |r| > 1 olan yanıt tahmin edilemez. Makaledeki 0.76 da 1'in altında.
- rect okumada bastırma %100 görünür (tahmin yanıtı aşıp hatanın işaretini çeviriyor); abs bu taşmayı gösterir.

### 12.4 Kurul turu 8 değerlendirmesi
- astra: "%85 hata bastırması %85 tahmin demek değildir; eşik gerekmez; tanh sınırı ve geometri/sızıntıya bak" — doğrulandı.
- argon: P55 ölçümü ve "10×10 merkez tüm modülleri sürüyor" gözlemi — doğrulandı; "level-2 rankını λ ile düşür" önerisi gereksiz
  çıktı (P55 zaten 0.19). Küçük merkez (≤6×6) önerisi geri bildirim kontrolünden geçmedi (12.2).
- Başkanın önceki tanısı (oto-kodlama) çürüdü.

### 12.5 Açık kalanlar
1. Dik çevre artışı ve 6c: level-2'nin dik bağlamda merkez tahminini merkez-yalnızdakinin ALTINA çekmesi gerekir; bizim level-2'de
   dik çevre tahmine katkı yapmıyor. 2. Yalnız-çevre "hayalet" tahmini çok büyük. 3. Lokalize taban (bölüm 11) bu temiz geometride
   henüz ölçülmedi (kaydedilmiş ağ yok). 4. Fig 6c zaman eğrisinin biçimi.

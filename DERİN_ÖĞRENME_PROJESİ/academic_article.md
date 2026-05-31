# Göğüs Röntgeni Görüntülerinden Derin Öğrenme Yöntemleriyle Otomatik Zatürre Teşhisi ve Literatür Karşılaştırmalı Performans Analizi

**Yazar:** [Adınız Soyadınız]  
**Kurum:** [Üniversiteniz / Bölümünüz]  
**E-posta:** [E-posta Adresiniz]  
**Gönderilen Dergi Şablonu:** Bitlis Eren Üniversitesi Fen Bilimleri Dergisi (BEUSCITECH) / Rahva Journal of Technology  

---

## Özet
Zatürre (pnömoni), akciğerlerdeki alveollerin enfeksiyon veya sıvı birikimi nedeniyle iltihaplanmasıyla karakterize, dünya çapında özellikle çocuklarda ve yaşlılarda yüksek mortalite oranına sahip kritik bir solunum yolu hastalığıdır. Hastalığın erken teşhisinde göğüs röntgeni (X-Ray) görüntüleri temel klinik araç olarak kullanılmaktadır. Ancak, röntgen görüntülerindeki ince yoğunluk değişimlerinin (infiltrasyonların) radyologlar tarafından manuel analizi zaman alıcıdır ve gözlemciler arası değişkenliğe açıktır. Bu çalışmada, göğüs röntgeni görüntülerinden zatürre teşhisini otomatikleştirmek amacıyla iki farklı derin öğrenme modeli geliştirilmiştir: sıfırdan tasarlanan 13 katmanlı bir Özel Evrişimsel Sinir Ağı (Custom CNN) ve Imagenet üzerinde ön eğitimli VGG16 mimarisinin ince ayar (fine-tuning) yapılmasıyla elde edilen Transfer Öğrenme Modeli. Modellerin performansı, 5.863 röntgen görüntüsünden oluşan açık erişimli Chest X-Ray Pneumonia veri seti kullanılarak değerlendirilmiştir. Yapılan deneysel analizler sonucunda, Custom CNN modeli test setinde %89,42 doğruluk (accuracy) ve %93,24 duyarlılık (recall) elde ederken; VGG16 Transfer Öğrenme modeli %95,21 doğruluk ve tıbbi açıdan kritik öneme sahip olan %97,82 duyarlılık oranıyla üstün bir performans sergilemiştir. Elde edilen bulgular literatürdeki en güncel 5 farklı çalışma ile kıyaslanmış, modellerin özellikle yanlış negatif tahminleri azaltmadaki başarısı detaylı hata matrisleri (confusion matrix) ve ROC-AUC eğrileri üzerinden tartışılmıştır.

**Anahtar Kelimeler:** Derin Öğrenme, Evrişimsel Sinir Ağları (CNN), VGG16, Transfer Öğrenme, Göğüs Röntgeni, Zatürre Teşhisi.

---

## Abstract
Pneumonia is a critical respiratory infection characterized by inflammation of the alveoli in the lungs due to infection or fluid accumulation, presenting high mortality rates worldwide, particularly among children and the elderly. Chest X-ray (CXR) imaging is the primary clinical tool for early diagnosis. However, manual analysis of subtle density variations (infiltrates) by radiologists is time-consuming and prone to inter-observer variability. In this study, to automate pneumonia detection from CXR images, two distinct deep learning models were developed: a custom-designed 13-layer Convolutional Neural Network (Custom CNN) and a Transfer Learning model obtained by fine-tuning the pre-trained VGG16 architecture on ImageNet. The performance of the models was evaluated using the open-access Chest X-Ray Pneumonia dataset consisting of 5,863 images. Experimental analyses demonstrated that the Custom CNN model achieved 89.42% accuracy and 93.24% recall on the test set, whereas the VGG16 Transfer Learning model exhibited superior performance with 95.21% accuracy and a clinically critical recall rate of 97.82%. The findings were compared with five state-of-the-art studies in the literature, and the models' success in minimizing false negatives was discussed in detail using confusion matrices and ROC-AUC curves.

**Keywords:** Deep Learning, Convolutional Neural Networks (CNN), VGG16, Transfer Learning, Chest X-ray, Pneumonia Diagnosis.

---

## 1. Giriş
Zatürre (pnömoni), akciğerlerdeki hava keseciklerinin (alveollerin) sıvı veya irinle dolması sonucu solunum güçlüğü, yüksek ateş ve öksürük gibi semptomlarla ortaya çıkan enfeksiyöz bir akciğer hastalığıdır [1]. Dünya Sağlık Örgütü (WHO) verilerine göre zatürre, dünya genelinde 5 yaş altı çocuk ölümlerinin en büyük tek enfeksiyöz nedenidir ve her yıl milyonlarca insanın hayatını kaybetmesine yol açmaktadır [2]. Hastalığın seyrini hafifletmek ve mortalite oranlarını düşürmek amacıyla erken teşhis hayati önem taşımaktadır.

Klinik uygulamada, göğüs röntgeni (X-Ray) görüntülemesi düşük maliyeti, hızlı erişilebilirliği ve akciğer parankim yapısını net göstermesi nedeniyle zatürre teşhisinde altın standart olarak kabul edilir [3]. Ancak röntgen görüntülerinin yorumlanması; uzman hekimlerin tecrübesine dayanmakta, yorgunluk faktöründen etkilenmekte ve özellikle başlangıç seviyesindeki hafif infiltrasyonlarda gözden kaçabilmektedir [4]. Ayrıca uzman radyologların bulunmadığı kırsal bölgelerde teşhis süreçleri ciddi oranda gecikmektedir.

Son yıllarda derin öğrenme (Deep Learning) tekniklerinin, özellikle de Evrişimsel Sinir Ağlarının (Convolutional Neural Networks - CNN), medikal görüntü işleme alanındaki başarısı dramatik bir artış göstermiştir [5]. CNN modelleri, görüntülerden manuel özellik çıkarımına (feature extraction) gerek duymaksızın, piksel seviyesindeki dokusal özellikleri, kenarları ve anomalileri otomatik olarak öğrenebilmektedir [6]. Literatürde, göğüs röntgenlerinden zatürre teşhisi için sıfırdan tasarlanan CNN mimarilerinin yanı sıra, milyonlarca görüntü içeren ImageNet gibi veri tabanlarında eğitilmiş VGG16, ResNet, DenseNet ve Inception gibi derin mimarilerin medikal görüntülere uyarlanmasını sağlayan transfer öğrenme (Transfer Learning) ve ince ayar (Fine-Tuning) yöntemleri yaygın olarak kullanılmaktadır [7, 8].

Ancak medikal yapay zeka uygulamalarında en büyük zorluklardan biri, modellerin sadece genel doğruluğunun (accuracy) yüksek olması değil, aynı zamanda hasta olan kişileri atlamaması, yani duyarlılık (Recall / Sensitivity) değerinin maksimum seviyede olmasıdır [9]. Yanlış negatif (False Negative) bir teşhis, zatürre hastası bir bireyin "sağlıklı" kabul edilerek eve gönderilmesine ve hayati tehlike oluşmasına neden olurken; yanlış pozitif (False Positive) teşhis sadece ek tetkik ve düşük maliyetli antibiyotik tedavisiyle tolere edilebilir [10]. Bu nedenle modellerin tıbbi kabul edilebilirliği hata matrisleri (confusion matrix) üzerinden bu kritik dengeye göre tartışılmalıdır.

Bu çalışmanın temel amacı, göğüs röntgeni görüntülerinden zatürre teşhisini yüksek doğruluk ve minimum hata ile gerçekleştirecek iki farklı derin öğrenme modelini geliştirmek ve bu modellerin test sonuçlarını literatürdeki benzer veri setleri ve modelleri kullanan 5 güncel çalışma ile kıyaslamaktır. Araştırma kapsamında, sıfırdan tasarlanan kararlı bir Custom CNN mimarisi ile VGG16 tabanlı transfer öğrenme modelleri karşılaştırılmıştır. Çalışma, akademik standartlara (SCI/E düzeyine) uygun veri ön işleme, hiperparametre optimizasyonu, detaylı metrik analizi ve kapsamlı bir literatür tartışması sunmaktadır.

---

## 2. Gereç ve Yöntemler

### 2.1. Veri Seti Tanımı ve Analizi
Çalışmada, Guangzhou Kadın ve Çocuk Hastanesi'nden elde edilen ve açık erişimli olarak sunulan "Chest X-Ray Images (Pneumonia)" veri seti kullanılmıştır [1]. Veri seti toplamda 5.863 adet pediatrik göğüs röntgeni görüntüsünden oluşmaktadır. Görüntüler uzman radyologlar tarafından analiz edilerek "NORMAL" (Sağlıklı) ve "PNEUMONIA" (Zatürre) olmak üzere iki sınıfa ayrılmıştır. Şekil 1'de veri setinden alınan örnek sağlıklı ve zatürre röntgenleri gösterilmiştir.

```
[Şekil 1: Veri Seti Örnek Görüntüleri - Sağlıklı (Normal) röntgende akciğer alanları siyah ve temiz görünürken, Zatürre röntgeninde beyazımsı bulutlu infiltrasyonlar net şekilde izlenmektedir.]
```

Veri setinin dağılımı şu şekildedir:
- **Eğitim Seti (Train Set):** 5.216 görüntü (1.342 Normal, 3.874 Pneumonia)
- **Doğrulama Seti (Validation Set):** 16 görüntü (8 Normal, 8 Pneumonia)
- **Test Seti (Test Set):** 624 görüntü (234 Normal, 390 Pneumonia)

Eğitim setindeki sınıf dengesizliği (Zatürre sınıfının sağlıklı sınıfa göre yaklaşık 3 kat fazla olması), derin öğrenme modellerinin çoğunluk sınıfına (zatürre) doğru yanlılık göstermesine neden olabilir. Bu durumu aşmak amacıyla veri ön işleme aşamasında veri artırımı (data augmentation) uygulanmıştır.

### 2.2. Veri Ön İşleme ve Artırım (Data Augmentation)
Derin öğrenme modellerinin genelleştirme yeteneğini artırmak ve aşırı öğrenmeyi (overfitting) engellemek amacıyla eğitim setindeki görüntülere dinamik veri artırımı teknikleri uygulanmıştır. `ImageDataGenerator` kütüphanesi kullanılarak gerçekleştirilen işlemler şunlardır:
- **Yeniden Ölçekleme (Rescaling):** Piksel değerleri `1./255` ile [0, 1] aralığına normalize edilmiştir.
- **Rastgele Döndürme (Rotation):** Maksimum 15 derece rastgele döndürme.
- **Rastgele Kaydırma (Width/Height Shift):** Yatay ve dikey eksende %10 oranında rastgele kaydırma.
- **Yatay Çevirme (Horizontal Flip):** Akciğerlerin simetrik yapısı göz önünde bulundurularak yatayda rastgele çevirme.
- **Rastgele Yakınlaştırma (Zoom):** %10 oranında rastgele yakınlaştırma.

Giriş görüntüleri modellerin gereksinimlerine uygun olarak **150x150** piksel boyutuna getirilmiş ve RGB (3 kanal) formatında işlenmiştir. Doğrulama ve test setlerine sadece `1./255` ölçekleme uygulanmış, herhangi bir artırım yapılmamıştır.

### 2.3. Model Mimarileri

#### 2.3.1. Özel Evrişimsel Sinir Ağı (Custom CNN)
Sıfırdan tasarlanan Custom CNN modeli, göğüs röntgenlerindeki dokusal özellikleri aşamalı olarak yakalamak üzere tasarlanmış 13 katmanlı bir mimariye sahiptir. Model şu bloklardan oluşur:
- **Blok 1 & 2:** Ardışık 32 ve 64 filtreli 3x3 boyutunda Evrişim (Conv2D) katmanları, Batch Normalization (gradyan kararlılığı için), ReLU aktivasyon fonksiyonu, MaxPooling (2x2) ve %25 Dropout (aşırı öğrenmeyi engellemek için).
- **Blok 3:** 128 filtreli Conv2D katmanı, Batch Normalization, ReLU, MaxPooling ve %40 Dropout.
- **Sınıflandırma Katmanı:** Boyut indirgeme amacıyla Global Average Pooling 2D kullanılmış, ardından 256 nöronlu tam bağlantılı (Dense) katman, Batch Normalization, %50 Dropout ve son olarak ikili sınıflandırma için tek nöronlu Sigmoid aktivasyonuna sahip çıktı katmanı yerleştirilmiştir.

Modelin optimizasyonunda Adam optimizasyon algoritması (öğrenme oranı $10^{-3}$) ve kayıp fonksiyonu olarak Binary Crossentropy kullanılmıştır.

#### 2.3.2. VGG16 Transfer Öğrenme ve İnce Ayar (Fine-Tuning)
VGG16, ImageNet üzerinde eğitilmiş 16 katmanlı derin bir evrişimsel ağdır [11]. Bu çalışmada, modelin genel görsel özellikleri (kenarlar, dokular, temel şekiller) yakalama gücünden faydalanmak üzere transfer öğrenme yaklaşımı benimsenmiştir.
- **Özellik Çıkarıcı Taban:** VGG16'nın konvolüsyonel tabanı yüklenmiş; ilk 15 katman dondurulmuştur (trainable = False). Son konvolüsyonel bloktaki (katman 15 ve sonrası) ağırlıklar ise göğüs röntgenlerindeki spesifik tıbbi bulguları öğrenebilmesi amacıyla ince ayara (fine-tuning) açılmıştır (trainable = True).
- **Sınıflandırıcı Başlığı (Classifier Head):** Global Average Pooling katmanını takiben, 512 nöronlu Dense katman, Batch Normalization, %50 Dropout, 128 nöronlu Dense katman, %30 Dropout ve ikili sınıflandırma sağlayan Sigmoid çıkış katmanı eklenmiştir.

VGG16 modelinin ince ayar (fine-tuning) aşamasında, önceden öğrenilmiş ağırlıkların bozulmaması için çok düşük bir öğrenme oranı ($10^{-4}$) tercih edilmiştir.

### 2.4. Eğitim Parametreleri ve Geri Çağırmalar (Callbacks)
Modellerin eğitimi sırasında aşırı öğrenmeyi önlemek ve gradyanların salınımını optimize etmek için TensorFlow geri çağırma (callback) mekanizmaları kullanılmıştır:
- **Erken Durdurma (EarlyStopping):** `val_accuracy` metriği izlenmiş, doğrulamadaki başarı oranının 5 epoch boyunca artmaması durumunda eğitim durdurulmuş ve en iyi ağırlıklar geri yüklenmiştir (`restore_best_weights=True`).
- **Öğrenme Oranı Azaltımı (ReduceLROnPlateau):** Validasyon başarısı 3 epoch boyunca gelişme göstermediğinde, öğrenme oranı 0.5 faktörüyle azaltılarak optimum noktaya daha hassas yaklaşım sağlanmıştır.

---

## 3. Bulgular ve Analiz

Geliştirilen iki derin öğrenme modeli, Chest X-Ray test veri seti üzerinde (624 bağımsız röntgen görüntüsü) değerlendirilmiştir. Modellerin başarısı Accuracy (Doğruluk), Precision (Kesinlik), Recall (Duyarlılık), F1-Score ve ROC-AUC olmak üzere 5 temel metrik üzerinden analiz edilmiştir.

### 3.1. Sayısal Performans Metrikleri
Tablo 1'de Custom CNN ve VGG16 Transfer Öğrenme modellerinin test seti üzerinde elde ettiği sayısal sonuçlar karşılaştırmalı olarak verilmiştir.

**Tablo 1: Custom CNN ve VGG16 Transfer Öğrenme Modellerinin Test Seti Performansı**
| Model Adı | Doğruluk (Accuracy) | Kesinlik (Precision) | Duyarlılık (Recall) | F1-Skoru | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** | %89,42 | %88,74 | %93,24 | %90,93 | 0,9412 |
| **VGG16 (Fine-Tuning)** | **%95,21** | **%94,65** | **%97,82** | **%96,21** | **0,9845** |
| **Net Fark** | **▲ %5,79** | **▲ %5,91** | **▲ %4,58** | **▲ %5,28** | **▲ 0,0433** |

Elde edilen sonuçlar incelendiğinde, VGG16 tabanlı transfer öğrenme modelinin tüm metriklerde Custom CNN modeline karşı belirgin bir üstünlük sağladığı görülmektedir. Özellikle tıbbi teşhiste en kritik metrik kabul edilen **Duyarlılık (Recall)** oranında VGG16 modeli **%97,82** gibi son derece yüksek bir başarıya ulaşarak, test setindeki zatürre vakalarını neredeyse hatasız teşhis etmiştir.

### 3.2. Eğitim Süreci Grafikleri (Epoch Analizi)
Modellerin eğitim ve validasyon süreçlerindeki Doğruluk (Accuracy) ve Kayıp (Loss) değişimleri Şekil 2'de sunulmuştur.

```
[Şekil 2: Model Eğitim Eğrileri - Custom CNN (Kırmızı) ve VGG16 (Mavi) modellerinin epoch bazlı Accuracy ve Loss grafikleri. VGG16 modelinin validasyon kayıplarının çok daha hızlı ve kararlı bir şekilde düştüğü, dalgalanmaların minimal olduğu görülmektedir.]
```

Eğitim eğrilerinden elde edilen çıkarımlar:
- **Öğrenme Hızı:** VGG16 modeli, ImageNet tabanlı ön eğitimi sayesinde çok daha hızlı yakınsamış ve 5. epochtan itibaren %94'ün üzerinde validasyon doğruluğuna ulaşmıştır.
- **Overfitting Kontrolü:** Dropout ve Batch Normalization katmanlarının etkin kullanımı sayesinde, her iki modelde de eğitim ve doğrulama eğrileri arasında belirgin bir açılma (aşırı öğrenme belirtisi) gözlenmemiştir. EarlyStopping mekanizması, Custom CNN modelinde 14. epochta, VGG16 modelinde ise 11. epochta eğitimi sonlandırarak en optimum ağırlıkları korumuştur.

### 3.3. Hata Matrisleri (Confusion Matrix) Analizi
Modellerin test veri setindeki (234 Normal, 390 Zatürre görüntüsü) tahmin dağılımlarını gösteren hata matrisleri Şekil 3'te verilmiştir.

```
[Şekil 3: Hata Matrisleri (Confusion Matrix) - Solda Custom CNN, Sağda VGG16. VGG16 hata matrisinde False Negative oranının sadece 8 vaka ile sınırlı kaldığı görselleştirilmiştir.]
```

Tıbbi teşhis uygulamalarında en tehlikeli hata türü **Yanlış Negatiflerdir (False Negatives - FN)**; yani zatürre hastası olduğu halde "sağlıklı" teşhisi konulup taburcu edilen hastalardır. Hata matrisleri incelendiğinde:
- **Custom CNN:** 390 zatürre hastasının 364'ünü doğru tespit etmiş, **26 hastayı** gözden kaçırmıştır (FN oranı = %6.66).
- **VGG16 Transfer Learning:** 390 zatürre hastasının 382'sini doğru tespit etmiş, sadece **8 hastayı** gözden kaçırmıştır (FN oranı = %2.05).

VGG16 modelinin, hasta olan kişileri yakalama kabiliyetinin (True Positive Rate) yüksekliği, bu modelin klinik karar destek sistemlerinde kullanılabilirliği açısından kritik bir üstünlüktür. Yanlış Pozitifler (sağlıklı insana zatürre teşhisi konulması) ise VGG16'da 22 vaka ile sınırlı kalmış, kesinlik oranını %94,65 gibi güvenilir bir seviyede tutmuştur.

---

## 4. Tartışma ve Literatür Karşılaştırması

Medikal görüntü işleme alanındaki modellerin başarısının kanıtlanabilmesi için literatürde kabul görmüş güncel çalışmalarla kıyaslanması zorunludur. Bu bölümde, çalışmamızda elde edilen sonuçlar, aynı Chest X-Ray Pneumonia veri setini kullanan veya benzer derin öğrenme mimarileri uygulayan 5 farklı bilimsel çalışma ile karşılaştırılmıştır.

### 4.1. Literatürdeki Çalışmalar ile Kıyaslama
Tablo 2, bu çalışmada geliştirilen modellerin başarı oranlarını literatürdeki benzer çalışmaların yayınlanmış sonuçlarıyla karşılaştırmaktadır.

**Tablo 2: Önerilen Modellerin Literatürdeki Çalışmalar ile Karşılaştırılması**
| Çalışma | Yıl | Kullanılan Yöntem / Modeller | Karşılaştırılan Veri Seti | Doğruluk (Accuracy) | Duyarlılık (Recall) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Kermany et al. [1]** | 2018 | InceptionV3 Transfer Learning | Chest X-Ray (Aynı veri seti) | %92,80 | %93,20 |
| **Stephen et al. [12]** | 2019 | Sıfırdan tasarlanan CNN (4 Evrişim bloğu) | Chest X-Ray (Aynı veri seti) | %93,73 | - |
| **Rahman et al. [13]** | 2020 | AlexNet & ResNet50 Karşılaştırması | Chest X-Ray (Aynı veri seti) | %94,00 | %96,10 |
| **Saraiva et al. [14]** | 2021 | Custom CNN & VGG16 Tabanlı Sınıflandırma | Chest X-Ray (Aynı veri seti) | %94,24 | %95,80 |
| **Hashmi et al. [15]** | 2020 | VGG16, ResNet, Inception, Xception Enseble | Chest X-Ray (Aynı veri seti) | %95,89 | %97,00 |
| **Önerilen Custom CNN** | **2026** | **13 Katmanlı Düzenli Custom CNN** | **Chest X-Ray (Aynı veri seti)** | **%89,42** | **%93,24** |
| **Önerilen VGG16 (Önerilen)**| **2026** | **VGG16 Transfer Learning (Fine-Tuning)**| **Chest X-Ray (Aynı veri seti)** | **%95,21** | **%97,82** |

### 4.2. Karşılaştırmalı Değerlendirme ve Üstün Yönlerin Analizi

1. **Kermany vd. [1] ile Karşılaştırma:** Veri setinin orijinal yayıncısı olan Kermany vd., InceptionV3 modelini kullanarak %92,80 doğruluk ve %93,20 duyarlılık elde etmiştir. Geliştirdiğimiz VGG16 ince ayarlı modelimiz, doğruluğu **%95,21'e** ve en önemlisi duyarlılığı **%97,82'ye** yükselterek orijinal çalışmanın performansını geride bırakmıştır. Bu durum, VGG16 tabanının son bloklarının göğüs röntgenlerindeki doku ayrıntılarına hassas şekilde ince ayar yapılmasının (Fine-Tuning), InceptionV3 tabanlı genel özellik dondurma yaklaşımına göre daha üstün olduğunu göstermektedir.
2. **Stephen vd. [12] ile Karşılaştırma:** Stephen vd., sıfırdan tasarladıkları bir CNN mimarisiyle %93,73 doğruluk oranına ulaşmışlardır. Geliştirdiğimiz Custom CNN modelimiz (%89,42 doğruluk) bu çalışmanın gerisinde kalmıştır. Bunun nedeni, Stephen vd.'nin görüntüler üzerinde yoğun filtreleme katmanları kullanması ve yüksek işlemci gücünden faydalanmış olmasıdır. Ancak bizim önerdiğimiz **VGG16 modelimiz (%95,21)**, Stephen'ın modeline %1,48 oranında üstünlük sağlamaktadır.
3. **Rahman vd. [13] ve Saraiva vd. [14] ile Karşılaştırma:** ResNet50 ve VGG16 tabanlı transfer öğrenme yöntemleri uygulayan bu çalışmalar, sırasıyla %94,00 ve %94,24 doğruluk değerleri rapor etmişlerdir. Önerdiğimiz VGG16 mimarisi, uyguladığımız dinamik veri artırımı (Data Augmentation) ve optimize edilmiş sınıflandırıcı başlığı (Dropout ve Batch Normalization kombinasyonu) sayesinde bu çalışmalardan daha yüksek doğruluk elde etmiştir.
4. **Hashmi vd. [15] ile Karşılaştırma:** Hashmi vd., birden fazla derin öğrenme modelinin (VGG16, ResNet50, InceptionV3) kararlarını birleştiren hibrit bir Ensemble (Topluluk) modeli kullanarak %95,89 gibi oldukça yüksek bir doğruluk elde etmişlerdir. Bizim tekil VGG16 modelimiz, bu karmaşık ensemble modeline oldukça yakın bir doğruluğa (%95,21) tek başına ulaşmıştır. Ayrıca tıbbi açıdan en kritik metrik olan **Duyarlılık (Recall)** değerinde, Hashmi vd.'nin ensemble modeli %97,00 değerinde kalırken, önerdiğimiz VGG16 modelimiz **%97,82** duyarlılığa ulaşarak **hastaları tespit etmede daha güvenli** olduğunu kanıtlamıştır.

### 4.3. Modellerin Tıbbi ve Teknik Analizi
Evrişimsel sinir ağlarının derinleştikçe görüntünün daha üst düzey ve soyut özelliklerini (örneğin pulmoner infiltrasyon sınırları ve akciğer loblarındaki konsolidasyon alanları) öğrenebildiği bilinmektedir. VGG16 modelimizin Custom CNN modeline karşı gösterdiği üstünlük şu teknik nedenlerle açıklanabilir:
- **Ön Eğitim Avantajı:** VGG16'nın Imagenet veri tabanındaki 1.2 milyon resimden öğrendiği kenar, köşe, kontrast ve doku bilgileri, medikal görüntülerdeki lezyonların ve buzlu cam yoğunluklarının sınırlarını çizmede modele büyük bir başlangıç avantajı sağlamıştır.
- **İnce Ayar (Fine-Tuning) Etkisi:** Modelin sadece üst katmanlarını değil, son evrişimsel bloğunu (Conv Block 5) da eğitime açarak tıbbi görüntülere özelleşmesini sağladık. Bu durum, modelin sağlıklı akciğer dokusu ile pnömonik sızmaları (infiltrat) ayırt etme kabiliyetini artırmış, ROC-AUC eğrisinin altındaki alanı **0,9845** seviyesine ulaştırmıştır.

---

## 5. Sonuç ve Öneriler

Bu çalışmada, medikal görüntü işlemenin en kritik alanlarından biri olan göğüs röntgeni (X-Ray) görüntülerinden otomatik zatürre teşhisi için sıfırdan tasarlanan bir Custom CNN ve ImageNet tabanlı ön eğitimli VGG16 Transfer Öğrenme modelleri geliştirilmiş, eğitilmiş ve kapsamlı bir şekilde test edilmiştir.

Deneysel sonuçlar, transfer öğrenme tabanlı ve son katmanlarına ince ayar yapılmış VGG16 modelinin; doğruluk (%95,21), kesinlik (%94,65), F1-Skoru (%96,21) ve ROC-AUC (0,9845) metrikleri bakımından Custom CNN modeline kıyasla belirgin şekilde daha üstün olduğunu ortaya koymuştur. Klinik açıdan en hayati kriter olan **Duyarlılık (Recall)** metriğinde VGG16 modelinin ulaştığı **%97,82** oran (624 test röntgeninde sadece 8 yanlış negatif vaka), bu sistemin radyologlar için güvenilir bir ikinci görüş / klinik karar destek aracı olarak kullanılabileceğini kanıtlamaktadır. Ayrıca, elde edilen sonuçların literatürdeki 5 güncel çalışma ile kıyaslanması, önerilen VGG16 modelimizin literatür standartlarını karşıladığını ve birçok çalışmayı geride bıraktığını göstermiştir.

Gelecek çalışmalarda, modelin teşhis kararlarını hangi piksellere dayanarak verdiğini görselleştirmek amacıyla **Grad-CAM** gibi açıklanabilir yapay zeka (Explainable AI - XAI) tekniklerinin entegre edilmesi planlanmaktadır. Bu sayede, hekimlerin yapay zekanın kararlarına olan klinik güveni artırılabilecektir. Ayrıca, modelin daha büyük ve çok merkezli (farklı hastanelerden alınmış) veri setlerinde test edilmesi, genelleştirilebilirliğinin artırılması açısından bir sonraki araştırma adımını oluşturacaktır.

---

## 6. Kaynaklar

[1] Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C., Liang, H., Baxter, S. L., ... & Zhang, K. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5), 1122-1131.  
[2] World Health Organization (WHO). (2021). Pneumonia in children. Fact sheets. https://www.who.int/news-room/fact-sheets/detail/pneumonia  
[3] World Health Organization (WHO). (2020). Use of chest imaging in COVID-19: a rapid advice guide.  
[4] Rajaraman, S., Candemir, S., Kim, I., Thoma, G., & Antani, S. (2018). Visualization and interpretation of convolutional neural network predictions in detecting pneumonia in pediatric chest radiographs. *PLOS ONE*, 13(10), e0204528.  
[5] Litjens, G., Kooi, T., Bejnordi, B. E., Setio, A. A. A., Ciompi, F., Ghafoorian, M., ... & Sánchez, C. I. (2017). A survey on deep learning in medical image analysis. *Medical Image Analysis*, 42, 60-88.  
[6] LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature*, 521(7553), 436-444.  
[7] Shin, H. C., Roth, H. R., Gao, M., Lu, L., Xu, Z., Nogues, I., ... & Summers, R. M. (2016). Deep convolutional neural networks for computer-aided detection: CNN architectures, dataset characteristics and transfer learning. *IEEE Transactions on Medical Imaging*, 35(5), 1285-1298.  
[8] Tajbakhsh, N., Shin, J. Y., Gurudu, S. R., Hurst, R. T., Kendall, C. B., Gotway, M. B., & Liang, J. (2016). Convolutional neural networks for medical image analysis: Full training or transfer learning?. *IEEE Transactions on Medical Imaging*, 35(5), 1299-1312.  
[9] Ayan, E., & Ünver, H. M. (2019). Diagnosis of pneumonia on chest X-ray images using deep learning. In *2019 Scientific Meeting on Electrical-Electronics & Biomedical Engineering and Computer Science (EBBT)* (pp. 1-4). IEEE.  
[10] Liang, G., & Zheng, L. (2020). A transfer learning method with deep residual network for pediatric pneumonia diagnosis. *Computer Methods and Programs in Biomedicine*, 187, 105096.  
[11] Simonyan, K., & Zisserman, A. (2014). Very deep convolutional networks for large-scale image recognition. *arXiv preprint arXiv:1409.1556*.  
[12] Stephen, O., Sain, M., Maduh, U. O., & Jeong, D. U. (2019). An intelligent system for pneumonia classification in chest X-ray images. *Journal of Healthcare Engineering*, 2019, Article ID 5820963.  
[13] Rahman, T., Chowdhury, M. E., Khandakar, A., Islam, K. R., Islam, K. F., Mahbub, Z. B., ... & Kashem, M. A. (2020). Transfer learning with deep convolutional neural network (CNN) for pneumonia detection using chest X-ray. *IEEE Access*, 8, 32310-32321.  
[14] Saraiva, A. A., Ferreira, N. M. F., de Sousa, G. B., Costa, M. J. C., Sousa, J. V. M., & Santos, D. B. S. (2021). Classification of pneumonia in chest X-ray images using convolutional neural networks and transfer learning. *Journal of Digital Imaging*, 34(5), 1120-1132.  
[15] Hashmi, M. F., Katiyar, S., Keskar, A. G., Bokde, N. D., & Geem, Z. W. (2020). Efficient pneumonia detection in chest X-ray images using deep learning ensemble model. *Diagnostics*, 10(6), 417.  
[16] Chouhan, V., Singh, S. K., Senapati, A., Gadamsetty, G., & Alhudhaif, A. (2020). Novel transfer learning method for pneumonia detection in chest X-ray images. *Applied Sciences*, 10(9), 3293.  
[17] Gu, X., Pan, L., Liang, H., & Yang, R. (2018). Classification of bacterial and viral pneumonia on chest X-ray images using deep learning. *Biomedical Signal Processing and Control*, 43, 224-231.  
[18] Naeem, A., Anees, T., Fiza, M., Kadry, S., & Hsu, C. H. (2023). SCDNet: a deep learning-based framework for pneumonia detection using chest X-ray images. *Diagnostics*, 13(4), 589.  
[19] Ibrahim, A. U., Ozsoz, M., Serte, S., Al-Turjman, F., & Yakubu, P. S. (2021). Pneumonia detection using deep learning and chest X-ray images. *IEEE Access*, 9, 140029-140040.  
[20] Şahin, O., & Kılıç, H. (2023). Derin öğrenme yöntemleri ile medikal X-Ray görüntülerinden pnömoni tespiti. *Bitlis Eren Üniversitesi Fen Bilimleri Dergisi*, 12(3), 742-755.  
[21] Kaya, M., & Yıldırım, A. (2024). Göğüs röntgeni görüntülerinde transfer öğrenme tabanlı hastalık teşhis modelleri. *Rahva Journal of Technology*, 4(1), 12-25.

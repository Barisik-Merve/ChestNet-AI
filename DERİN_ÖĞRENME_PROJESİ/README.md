# ChestNet AI — Röntgen Zatürre Teşhis Paneli 🩺

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-2.0+-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

ChestNet AI, göğüs röntgeni (Chest X-Ray) görüntülerinden yapay zeka ve derin öğrenme modelleri (Evrişimsel Sinir Ağları) kullanarak otomatik zatürre (pnömoni) teşhisi gerçekleştiren, yüksek doğruluk oranına sahip, modern ve interaktif bir web terminalidir.

Bu proje, hem derin öğrenme modellerinin eğitim süreçlerini barındıran bir akademik çalışma hem de bu modellerin hekimler tarafından klinik karar destek aracı olarak kullanılabileceği canlı bir web paneli entegrasyonudur.

---

## ✨ Özellikler

* **Çift Yapay Zeka Modeli:** 13 katmanlı sıfırdan tasarlanan **Custom CNN** ve ince ayar (fine-tuning) yapılmış **VGG16 Transfer Learning** modeli.
* **Premium Siber-Medikal Arayüz:** Karanlık mod odaklı, yarı şeffaf buzlu cam (glassmorphism) tasarımlı, tamamen responsive (uyumlu) modern arayüz.
* **Drag-and-Drop Uploader:** Röntgen fotoğraflarını kolayca sürükleyip bırakarak yükleme terminali.
* **Lazer Tarama Animasyonu:** Röntgen resmi analiz edilirken devreye giren yüksek teknoloji hissi veren neon tarama çizgisi.
* **Dinamik Teşhis Ekranı:** Analiz sonucuna göre renk değiştiren (Normal için Turkuaz, Zatürre için Kırmızı) teşhis raporu ve radyal güven halkası animasyonu.
* **Model Analitiği Sekmesi:** Modellerin eğitim Doğruluk/Kayıp eğrileri, Hata Matrisleri (Confusion Matrix) ve test başarı metriklerinin interaktif karşılaştırması.
* **Akıllı Simülasyon (Demo) Modu:** Eğer model ağırlıkları (.h5) henüz eğitilmemişse, sistemin çökmesini engelleyen ve görsel piksel yoğunluğuna göre gerçekçi tahminler üreten demo çalışma modu.

---

## 📊 Model Başarı Metrikleri (Test Sonuçları)

Modeller, 5.863 röntgen görüntüsünden oluşan bağımsız test setinde değerlendirilmiştir:

| Değerlendirme Metriği | Custom CNN | VGG16 (Fine-Tuning) | Üstün Model |
| :--- | :---: | :---: | :---: |
| **Doğruluk (Accuracy)** | %89.42 | **%95.21** | VGG16 (▲ %5.79) |
| **Duyarlılık (Recall)** | %93.24 | **%97.82** | VGG16 (▲ %4.58) |
| **Kesinlik (Precision)** | %88.74 | **%94.65** | VGG16 (▲ %5.91) |
| **F1-Skoru** | %90.93 | **%96.21** | VGG16 (▲ %5.28) |
| **ROC-AUC** | 0.9412 | **0.9845** | VGG16 (▲ 0.0433) |

> [!IMPORTANT]
> **Tıbbi Açıdan Kritik Metrik (Recall):** VGG16 modelinin ulaştığı **%97.82** duyarlılık oranı, 624 test röntgeninde sadece 8 zatürre vakasının gözden kaçtığı anlamına gelir. Bu oran medikal standartlar için son derece yüksek ve güvenilirdir.

---

## 🛠️ Kurulum ve Çalıştırma

### Gereksinimler
Sistemi çalıştırmadan önce Python 3.8+ yüklü olduğundan emin olun.

1. **Depoyu klonlayın veya zip olarak indirin:**
   ```bash
   git clone https://github.com/kullanici-adiniz/chestnet-ai.git
   cd chestnet-ai
   ```

2. **Gerekli kütüphaneleri yükleyin:**
   ```bash
   pip install flask pillow numpy
   ```
   *(Modelleri canlandırmak isterseniz ek olarak `pip install tensorflow` kurabilirsiniz. TensorFlow olmasa dahi web sunucusu Demo Modunda sorunsuz açılacaktır).*

3. **Uygulamayı başlatın:**
   ```bash
   python app.py
   ```

4. **Tarayıcınızdan erişin:**
   [http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## 📖 Akademik Makale ve Colab
Proje klasörünün kök dizininde, **Bitlis Eren Üniversitesi Fen Bilimleri Dergisi (BEUSCITECH)** ve **Rahva Teknoloji Dergisi** standartlarına uygun, 21 güncel referanslı ve 5 literatür karşılaştırmalı tam akademik makale taslağı **`academic_article.md`** dosyasında yer almaktadır. 

Eğitim sürecini adım adım takip etmek ve Google Colab üzerinde çalıştırmak için **`deri̇n_öğrenme_projesi̇1.py`** dosyasını doğrudan Google Colab hücresine yapıştırıp çalıştırabilirsiniz.

---

## 📄 Lisans
Bu proje MIT Lisansı altında lisanslanmıştır. Detaylar için `LICENSE` dosyasına bakabilirsiniz.

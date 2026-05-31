/* ==========================================================================
   ChestNet AI — JavaScript Dinamik Arayüz Kontrolörü (Vanilla JS)
   ========================================================================== */

document.addEventListener('DOMContentLoaded', () => {
    // ----------------------------------------------------------------------
    // Global Değişkenler
    // ----------------------------------------------------------------------
    let selectedModel = 'vgg16';
    let uploadedFile = null;

    // Element Seçiciler
    const modelBtns = document.querySelectorAll('.btn-toggle');
    const uploadZone = document.getElementById('upload-zone');
    const fileInput = document.getElementById('file-input');
    const uploadPrompt = document.getElementById('upload-prompt');
    const uploadPreview = document.getElementById('upload-preview');
    const previewImage = document.getElementById('preview-image');
    const fileName = document.getElementById('file-name');
    const btnRemove = document.getElementById('btn-remove');
    const btnAnalyze = document.getElementById('btn-analyze');
    
    // Rapor Seçiciler
    const reportCard = document.getElementById('report-card');
    const stateEmpty = document.getElementById('state-empty');
    const stateLoading = document.getElementById('state-loading');
    const stateResult = document.getElementById('state-result');
    const scanCountdown = document.getElementById('scan-countdown');
    const laserScanner = document.getElementById('laser-scanner');
    
    // Sonuç Detay Seçiciler
    const resultTitle = document.getElementById('result-title');
    const scoreRing = document.getElementById('score-ring');
    const scoreNumber = document.getElementById('score-number');
    const diagnosisExplanation = document.getElementById('diagnosis-explanation');
    const alertCard = document.getElementById('detail-alert-card');
    const alertTitle = document.getElementById('alert-title');
    const alertDesc = document.getElementById('alert-desc');

    // ----------------------------------------------------------------------
    // 1. Model Seçim Mantığı
    // ----------------------------------------------------------------------
    modelBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            // Aktif buton sınıflarını temizle
            modelBtns.forEach(b => b.classList.remove('active'));
            
            // Tıklananı aktif et
            btn.classList.add('active');
            selectedModel = btn.dataset.model;
            
            // Eğer resim yüklüyse ve analiz yapılmışsa, model değiştiğinde
            // kullanıcıyı tekrar analiz yapmaya teşvik etmek için butonu parlat
            if (uploadedFile) {
                btnAnalyze.style.animation = 'pulse-glow 1.5s infinite';
            }
        });
    });

    // Pulse animasyonu tetikleyici CSS ekleme
    const style = document.createElement('style');
    style.innerHTML = `
        @keyframes pulse-glow {
            0% { box-shadow: 0 0 0 0 rgba(6, 182, 212, 0.4); }
            70% { box-shadow: 0 0 0 10px rgba(6, 182, 212, 0); }
            100% { box-shadow: 0 0 0 0 rgba(6, 182, 212, 0); }
        }
    `;
    document.head.appendChild(style);

    // ----------------------------------------------------------------------
    // 2. Drag & Drop ve Dosya Yükleme Alanı
    // ----------------------------------------------------------------------
    
    // Tıklama ile dosya seçme
    uploadZone.addEventListener('click', (e) => {
        // Eğer kaldırma butonuna basılmadıysa dosya seçiciyi aç
        if (e.target.closest('#btn-remove')) return;
        fileInput.click();
    });

    // Drag-over olayları
    ['dragenter', 'dragover'].forEach(eventName => {
        uploadZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        uploadZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadZone.classList.remove('dragover');
        }, false);
    });

    // Bırakılan dosyayı yakala
    uploadZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFileSelection(files[0]);
        }
    });

    // Dosya seçiciden gelen dosya
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelection(e.target.files[0]);
        }
    });

    // Dosyayı işleme ve önizleme
    function handleFileSelection(file) {
        // Dosya tipi kontrolü (sadece resim)
        if (!file.type.match('image.*')) {
            alert('Lütfen geçerli bir röntgen resmi yükleyin (.png, .jpg, .jpeg)');
            return;
        }

        uploadedFile = file;
        fileName.textContent = file.name;

        // Görsel önizlemesini yükle
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            uploadPrompt.classList.add('hidden');
            uploadPreview.classList.remove('hidden');
            btnAnalyze.removeAttribute('disabled');
            btnAnalyze.style.animation = 'none'; // Animasyonu sıfırla
        };
        reader.readAsDataURL(file);

        // Rapor kısmını sıfırla
        resetReportCard();
    }

    // Resmi Kaldırma Butonu
    btnRemove.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.value = '';
        uploadedFile = null;
        
        // Arayüzü ilk haline getir
        uploadPreview.classList.add('hidden');
        uploadPrompt.classList.remove('hidden');
        previewImage.src = '';
        btnAnalyze.setAttribute('disabled', 'true');
        btnAnalyze.style.animation = 'none';

        resetReportCard();
    });

    function resetReportCard() {
        reportCard.className = 'card diagnosis-report';
        stateEmpty.classList.remove('hidden');
        stateLoading.classList.add('hidden');
        stateResult.classList.add('hidden');
        uploadZone.classList.remove('scanning');
    }

    // ----------------------------------------------------------------------
    // 3. Yapay Zeka Analizi ve API İstekleri
    // ----------------------------------------------------------------------
    btnAnalyze.addEventListener('click', () => {
        if (!uploadedFile) return;

        // 1. Arayüzü kilitle ve yükleniyor durumuna geç
        disableControls();
        uploadZone.classList.add('scanning');
        stateEmpty.classList.add('hidden');
        stateResult.classList.add('hidden');
        stateLoading.classList.remove('hidden');

        // Yüklenme yüzdesi simülasyonu
        let percent = 0;
        scanCountdown.textContent = '0%';
        const intervalTime = 1200 / 100; // 1.2 saniyede 100%
        
        const scanTimer = setInterval(() => {
            percent++;
            scanCountdown.textContent = `${percent}%`;
            if (percent >= 100) {
                clearInterval(scanTimer);
            }
        }, intervalTime);

        // 2. Sunucuya AJAX isteği at
        const formData = new FormData();
        formData.append('file', uploadedFile);
        formData.append('model', selectedModel);

        fetch('/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                throw new Error('Analiz sırasında bir sunucu hatası oluştu.');
            }
            return response.json();
        })
        .then(data => {
            // Simülasyon yüzdesini anında 100 yapıp geçişi sağla
            clearInterval(scanTimer);
            scanCountdown.textContent = '100%';

            setTimeout(() => {
                showResult(data);
            }, 300);
        })
        .catch(err => {
            clearInterval(scanTimer);
            alert(`Hata: ${err.message}`);
            enableControls();
            resetReportCard();
        });
    });

    // Kontrolleri Devre Dışı Bırak
    function disableControls() {
        btnAnalyze.setAttribute('disabled', 'true');
        btnRemove.setAttribute('disabled', 'true');
        modelBtns.forEach(btn => btn.setAttribute('disabled', 'true'));
        btnAnalyze.querySelector('.btn-text').classList.add('hidden');
        btnAnalyze.querySelector('.btn-loader').classList.remove('hidden');
    }

    // Kontrolleri Aktif Et
    function enableControls() {
        btnAnalyze.removeAttribute('disabled');
        btnRemove.removeAttribute('disabled');
        modelBtns.forEach(btn => btn.removeAttribute('disabled'));
        btnAnalyze.querySelector('.btn-text').classList.remove('hidden');
        btnAnalyze.querySelector('.btn-loader').classList.add('hidden');
        uploadZone.classList.remove('scanning');
    }

    // Sonucu Ekrana Yazdır ve Temalandır
    function showResult(data) {
        enableControls();
        stateLoading.classList.add('hidden');
        stateResult.classList.remove('hidden');

        const isPneumonia = data.prediction === 'PNEUMONIA';
        const confidenceVal = data.confidence;
        const confidencePct = Math.round(confidenceVal * 1000) / 10;

        // 1. Rapor Kartını Teşhise Göre Temalandır
        if (isPneumonia) {
            reportCard.className = 'card diagnosis-report report-card-pneumonia';
            resultTitle.textContent = 'ZATÜRRE (PNEUMONIA)';
            
            diagnosisExplanation.innerHTML = `
                Yapılan derin öğrenme analizine göre akciğer dokularınızda bilateral / lobar 
                <strong>konsolidasyon ve buzlu cam yoğunlukları (infiltrasyon)</strong> gözlemlenmiştir. 
                Bu bulgular zatürre (pnömoni) klinik tablosu ile yüksek oranda örtüşmektedir.
            `;
            
            alertTitle.textContent = 'ACİL KLİNİK UYARI';
            alertDesc.textContent = `
                Zatürre tedavisi erken teşhis ile son derece başarılı sonuçlar vermektedir. 
                Vakit kaybetmeden en yakın sağlık kuruluşuna ve bir göğüs hastalıkları hekimine başvurarak 
                akciğer tomografisi ve kan tahlillerinizi yaptırmanız hayati önem taşımaktadır.
            `;
        } else {
            reportCard.className = 'card diagnosis-report report-card-normal';
            resultTitle.textContent = 'NORMAL (SAĞLIKLI)';
            
            diagnosisExplanation.innerHTML = `
                Yapılan derin öğrenme analizine göre akciğer dokularınızda anormal infiltrasyon 
                veya zatürre belirtisine rastlanmamıştır. Akciğer havalanması normal sınırlardadır, 
                bronşiyal ve vasküler gölgelenmeler doğaldır.
            `;
            
            alertTitle.textContent = 'KLİNİK BİLGİLENDİRME';
            alertDesc.textContent = `
                Bu sonuç sadece yapay zeka analizine dayanmaktadır. Eğer öksürük, ateş, nefes darlığı 
                veya göğüs ağrısı gibi klinik semptomlarınız varsa lütfen uzman bir göğüs hastalıkları 
                hekimine danışarak kontrollerinizi tamamlayın.
            `;
        }

        // 2. Güven Çemberini Animate Et
        scoreNumber.textContent = `${confidencePct}%`;
        
        // SVG Daire Çevresi: 2 * PI * R = 2 * 3.1415 * 50 = 314.15
        const circumference = 314.15;
        const strokeDashoffset = circumference - (confidenceVal * circumference);
        
        // Kısa bir delay ile CSS geçişini tetikle
        setTimeout(() => {
            scoreRing.style.strokeDashoffset = strokeDashoffset;
        }, 50);
    }

    // ----------------------------------------------------------------------
    // 4. Tab Sekme Geçişleri
    // ----------------------------------------------------------------------
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetTab = btn.dataset.tab;

            // Butonları inaktif et
            tabBtns.forEach(b => b.classList.remove('active'));
            // Tıklananı aktif et
            btn.classList.add('active');

            // İçerikleri gizle
            tabContents.forEach(content => content.classList.remove('active'));
            // Hedef içeriği göster
            document.getElementById(`tab-${targetTab}`).classList.add('active');
        });
    });
});

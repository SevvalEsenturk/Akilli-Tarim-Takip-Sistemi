# ARTAR - Akıllı Tarım Otomasyon Sistemi

**Yapay Zeka Destekli Bitki Önerisi Platformu**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![Accuracy](https://img.shields.io/badge/Accuracy-99.55%25-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-Academic-yellow.svg)]()

---

## Proje Hakkında

ARTAR (Akıllı Tarım), toprak ve iklim verilerine göre %99.55 doğrulukla bitki önerisi yapan yapay zeka destekli bir tarım otomasyon sistemidir. Ankara Üniversitesi Bilgisayar Mühendisliği Bitirme Projesi olarak geliştirilmiştir.

### Öne Çıkan Özellikler

- **%99.55 Doğruluk:** Random Forest algoritması ile son derece yüksek tahmin başarısı
- **22 Bitki Türü:** Pirinç, buğday, pamuk, muz, üzüm ve daha fazlası
- **Hızlı Tahmin:** 0.26 saniyede sonuç
- **REST API:** 6 endpoint ile kolay entegrasyon
- **Modern Web Arayüzü:** Responsive ve kullanıcı dostu tasarım
- **Toplu Tahmin:** Tek seferde 100 veri noktasına kadar

---

## Hızlı Başlangıç

### Gereksinimler
- Python 3.8+
- pip (Python package manager)

### Kurulum (3 Adım)

```bash
# 1. Kütüphaneleri yükleyin
pip install -r requirements.txt

# 2. API'yi başlatın (Terminal 1)
cd src/api
python main.py

# 3. Web arayüzünü açın (Terminal 2)
cd src/web_interface
python -m http.server 8080
```

### Tarayıcıda Açın
```
http://localhost:8080
```

**Detaylı kurulum:** [KURULUM_VE_KULLANIM.md](KURULUM_VE_KULLANIM.md)

**Hızlı başlangıç:** [HIZLI_BASLANGIC.md](HIZLI_BASLANGIC.md)

---

## Kullanım

### Web Arayüzü

1. http://localhost:8080 adresini açın
2. Toprak ve iklim verilerinizi girin:
   - Azot (N), Fosfor (P), Potasyum (K)
   - Sıcaklık, Nem, pH, Yağış
3. "Bitki Önerisi Al" butonuna tıklayın
4. Önerilen bitki ve alternatiflerini görün

### API Kullanımı

```python
import requests

response = requests.post('http://localhost:8000/predict', json={
    "N": 80,
    "P": 50,
    "K": 40,
    "temperature": 24.5,
    "humidity": 82.0,
    "ph": 6.5,
    "rainfall": 240.0
})

result = response.json()
print(f"Önerilen Bitki: {result['predicted_crop']}")
print(f"Güven Skoru: {result['confidence']:.2f}%")
```

**API Dokümantasyonu:** http://localhost:8000/docs

---

## Proje Yapısı

```
bitirm-projesi/
├── data/                    # Veri setleri
│   └── raw/
│       └── Crop_recommendation.csv
├── models/                  # Eğitilmiş modeller
│   ├── saved_models/
│   │   └── best_model.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
├── src/                     # Kaynak kodlar
│   ├── api/                 # FastAPI uygulaması
│   ├── web_interface/       # Web arayüzü
│   ├── data_processing/     # Veri işleme
│   └── ml_models/           # ML modelleri
├── docs/                    # Dokümantasyon
├── predict_crop.py          # Tahmin scripti
├── simple_train.py          # Model eğitimi
├── test_api.py              # API testleri
└── requirements.txt         # Python bağımlılıkları
```

---

## Teknik Detaylar

### Makine Öğrenmesi Modelleri

| Model | Doğruluk | Eğitim Süresi |
|-------|----------|---------------|
| **Random Forest** | **99.55%** | 0.26s |
| XGBoost | 99.09% | 0.31s |
| LightGBM | 98.86% | 0.19s |
| Gradient Boosting | 98.86% | 1.42s |

### Veri Seti

- **Boyut:** 2,200 örnek
- **Özellikler:** 7 (N, P, K, sıcaklık, nem, pH, yağış)
- **Sınıflar:** 22 bitki türü
- **Kalite:** Eksik veri yok, dengeli dağılım

### Teknoloji Stack

**Backend:**
- Python 3.13
- scikit-learn (ML)
- FastAPI (Web API)
- XGBoost, LightGBM (Boosting)

**Frontend:**
- HTML5, CSS3, JavaScript
- Responsive Design
- Fetch API

**Veri İşleme:**
- pandas, numpy
- StandardScaler
- LabelEncoder

---

## API Endpoints

| Endpoint | Method | Açıklama |
|----------|--------|----------|
| `/` | GET | Ana sayfa |
| `/health` | GET | Sağlık kontrolü |
| `/model-info` | GET | Model bilgileri |
| `/crops` | GET | Desteklenen bitkiler |
| `/predict` | POST | Tek tahmin |
| `/batch-predict` | POST | Toplu tahmin (max 100) |

---

## Desteklenen Bitkiler

- Apple (Elma)
- Banana (Muz)
- Blackgram (Maş Fasulyesi)
- Chickpea (Nohut)
- Coconut (Hindistan Cevizi)
- Coffee (Kahve)
- Cotton (Pamuk)
- Grapes (Üzüm)
- Jute (Jüt)
- Kidneybeans (Fasulye)
- Lentil (Mercimek)
- Maize (Mısır)
- Mango (Mango)
- Mothbeans (Güve Fasulyesi)
- Mungbean (Maş)
- Muskmelon (Kavun)
- Orange (Portakal)
- Papaya (Papaya)
- Pigeonpeas (Börülce)
- Pomegranate (Nar)
- Rice (Pirinç)
- Watermelon (Karpuz)

---

## Test Sonuçları

### Senaryo 1: Pirinç Koşulları
```
Girdi: N=80, P=50, K=40, T=24°C, Nem=82%
Tahmin: RICE
Güven: 96.25%
```

### Senaryo 2: Nohut Koşulları
```
Girdi: N=40, P=60, K=80, T=20°C, Nem=17%
Tahmin: CHICKPEA
Güven: 99.33%
```

### Senaryo 3: Tropik (Muz)
```
Girdi: N=100, P=75, K=50, T=27°C, Nem=80%
Tahmin: BANANA
Güven: 100.00%
```

---

## Dokümantasyon

- **[KURULUM_VE_KULLANIM.md](KURULUM_VE_KULLANIM.md)** - Detaylı kurulum kılavuzu
- **[HIZLI_BASLANGIC.md](HIZLI_BASLANGIC.md)** - 5 dakikada başlangıç
- **[FINAL_OZET.md](FINAL_OZET.md)** - Proje özeti ve sonuçlar
- **[docs/ML_MODEL_EGITIM_RAPORU.md](docs/ML_MODEL_EGITIM_RAPORU.md)** - Model eğitim raporu
- **[docs/PROJE_ASAMALARI_RAPORU.md](docs/PROJE_ASAMALARI_RAPORU.md)** - Aşama aşama rapor

---

## Testler

### API Testleri
```bash
python test_api.py
```

### Model Testi
```bash
python predict_crop.py
```
Seçenek 2: Demo (5 senaryo)

---

## Katkıda Bulunanlar

**Öğrenciler:**
- **Şevval Esentürk** - Veri Analizi, YZ Modeli, Arayüz
- **Vasim Durmuş** - Veri İşleme, Model Eğitimi, API
- **Elif Merve Yılmaz** - Dokümantasyon, Analiz, Test

**Danışman:**
- **Yılmaz Ar** - Proje Danışmanı, Ankara Üniversitesi

---

## Proje Durumu

- ✅ Veri Analizi
- ✅ Veri Ön İşleme
- ✅ Model Eğitimi (%99.55 doğruluk)
- ✅ REST API
- ✅ Web Arayüzü
- ⏳ Mobil Uygulama (Planlandı)
- ⏳ IoT Entegrasyonu (Planlandı)

## Lisans

Bu proje Ankara Üniversitesi Bitirme Projesi kapsamında geliştirilmiştir.

## İletişim

Sorularınız için proje ekibi ile iletişime geçebilirsiniz.

# 🎬 Video Upscaler

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Real-ESRGAN](https://img.shields.io/badge/AI-Real--ESRGAN-orange.svg)](https://github.com/xinntao/Real-ESRGAN)
[![GFPGAN](https://img.shields.io/badge/AI-GFPGAN-purple.svg)](https://github.com/TencentARC/GFPGAN)

**Düşük çözünürlüklü eski videoları HD kalitesine yükselten Windows GUI uygulaması.**

240p/360p videoları 720p veya 1080p'ye çıkarır. Yüz tespiti yaparak yüzleri özel olarak iyileştirir.

![Video Upscaler Screenshot](docs/screenshot.png)

---

## ✨ Özellikler

| Özellik | Açıklama |
|---------|----------|
| 🎯 **Akıllı Upscale** | Real-ESRGAN x4plus modeli ile 4x büyütme |
| 👤 **Yüz İyileştirme** | GFPGAN ile otomatik yüz tespiti ve restorasyon |
| 🎚️ **Çözünürlük Seçimi** | 480p, 720p (önerilen), 1080p hedef seçenekleri |
| ⚙️ **Otomatik Ayarlar** | Video kalitesine göre denoise ve tile otomatik ayarlanır |
| 📊 **İlerleme Göstergesi** | Gerçek zamanlı progress bar |
| 🔊 **Ses Koruma** | Orijinal ses korunarak yeni videoya aktarılır |
| 🖥️ **Modern GUI** | Koyu tema, kullanıcı dostu arayüz |

---

## 🚀 Kurulum

### Gereksinimler

- **Python 3.10+**
- **Windows 10/11**
- **6-8 GB VRAM** (GPU kullanımı için)

### Adım 1: Depoyu Klonla

```bash
git clone https://github.com/kullanici/video-upscaler.git
cd video-upscaler
```

### Adım 2: Bağımlılıkları Kur

```bash
pip install -r requirements.txt
```

veya manuel kurulum:

```bash
pip install opencv-python torch==2.1.2 torchvision==0.16.2 gfpgan realesrgan tqdm numpy==1.26.4 basicsr facexlib imageio-ffmpeg
```

### Adım 3: Çalıştır

```bash
python upscale_video.py
```

> **Not:** İlk çalıştırmada AI modelleri (~400MB) otomatik indirilir. Bu tek seferlik bir işlemdir.

---

## 📖 Kullanım

1. **Uygulamayı başlat:** `python upscale_video.py`
2. **Video seç:** "Gözat" butonuyla video dosyasını seç
3. **Çözünürlük seç:** Dropdown'dan hedef çözünürlüğü belirle
4. **Başlat:** İşlem otomatik başlar ve ilerleme gösterilir
5. **Sonuç:** Aynı klasöre `_720p.mp4` veya `_1080p.mp4` olarak kaydedilir

### Önerilen Çözünürlükler

| Kaynak | Hedef | Sonuç |
|--------|-------|-------|
| 240p | 720p ⭐ | En iyi kalite/hız dengesi |
| 360p | 720p ⭐ | Çok temiz sonuç |
| 480p | 1080p | İyi sonuç |
| 240p | 1080p | Kabul edilebilir (artefakt riski) |

> **💡 İpucu:** Düşük çözünürlüklü videolar için 720p hedefi daha doğal sonuç verir.

---

## ⚙️ Yapılandırma

Script otomatik olarak video kalitesine göre ayarları optimize eder:

### Otomatik Tile Ayarı (VRAM Yönetimi)

| Kaynak Çözünürlük | Tile Size | Açıklama |
|-------------------|-----------|----------|
| 240p-360p | Kapalı | Tiling gereksiz |
| 480p | 512px | Orta VRAM kullanımı |
| 720p+ | 256px | Düşük VRAM kullanımı |

### Otomatik Denoise Ayarı

| Kaynak | Denoise | Açıklama |
|--------|---------|----------|
| 240p | %70 | Yüksek gürültü temizleme |
| 360p | %50 | Orta seviye |
| 480p | %30 | Hafif temizleme |
| 720p+ | %20 | Minimal |

---

## 🔧 Sorun Giderme

### FFmpeg Bulunamadı

FFmpeg otomatik olarak `imageio-ffmpeg` paketinden yüklenir. Sorun yaşarsanız:

```bash
pip install imageio-ffmpeg --upgrade
```

### VRAM Yetersiz (Out of Memory)

Kodu açıp `TILE_SIZE` değerini azaltın:

```python
# upscale_video.py içinde
TILE_SIZE = 256  # veya 128
```

### CPU Çok Yavaş

GPU kullanımı için:
- **NVIDIA:** CUDA destekli PyTorch kurulu olmalı
- **AMD:** ROCm (Linux) veya DirectML (Windows, sınırlı destek)

```bash
# NVIDIA için
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Model İndirme Hatası

Modeller manuel indirilip şu klasöre konabilir:
```
C:\Users\KULLANICI\.cache\upscale_models\
```

- [RealESRGAN_x4plus.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth)
- [GFPGANv1.4.pth](https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth)

---

## 📁 Proje Yapısı

```
video-upscaler/
├── upscale_video.py    # Ana uygulama
├── requirements.txt    # Python bağımlılıkları
├── README.md          # Bu dosya
├── LICENSE            # MIT Lisansı
└── docs/
    └── screenshot.png # Uygulama ekran görüntüsü
```

---

## 🤖 Kullanılan Teknolojiler

- **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** - Görüntü süper çözünürlük
- **[GFPGAN](https://github.com/TencentARC/GFPGAN)** - Yüz restorasyon
- **[OpenCV](https://opencv.org/)** - Video işleme
- **[FFmpeg](https://ffmpeg.org/)** - Video birleştirme
- **[PyTorch](https://pytorch.org/)** - Derin öğrenme

---

## 📋 Gereksinimler (requirements.txt)

```
opencv-python>=4.8.0
torch==2.1.2
torchvision==0.16.2
gfpgan>=1.3.8
realesrgan>=0.3.0
tqdm>=4.65.0
numpy==1.26.4
basicsr>=1.4.2
facexlib>=0.3.0
imageio-ffmpeg>=0.4.9
```

---

## 📄 Lisans

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.

---

## 🙏 Teşekkürler

- [Xintao Wang](https://github.com/xinntao) - Real-ESRGAN ve GFPGAN projeleri için
- [TencentARC](https://github.com/TencentARC) - GFPGAN geliştirmesi için

---

<p align="center">
  <b>⭐ Bu projeyi beğendiyseniz yıldız vermeyi unutmayın!</b>
</p>

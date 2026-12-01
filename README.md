# 🎬 CINEFLIX – Film Öneri Sistemi

## Proje Hakkında

CINEFLIX, Yapay Zekâ Uygulamaları dersi kapsamında Python ile geliştirilmiş bir film öneri sistemidir. Kullanıcının seçtiği filme göre benzer filmler önererek film keşfetme sürecini kolaylaştırmayı amaçlamaktadır.

Projede iki farklı öneri yaklaşımı uygulanmış ve deneysel olarak karşılaştırılmıştır.

## Kullanılan Algoritmalar

### 1. İçerik Tabanlı Filtreleme

- TF-IDF (Term Frequency – Inverse Document Frequency)
- Cosine Similarity (Kosinüs Benzerliği)
- Film türlerine dayalı benzerlik analizi

### 2. İş Birlikçi Filtreleme

- K-Nearest Neighbors (KNN)
- Kosinüs uzaklığı
- Kullanıcıların geçmiş film puanlamalarına dayalı öneriler

## Kullanılan Teknolojiler

- Python 3.12.10
- Visual Studio Code
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Streamlit
- Requests
- Python-dotenv
- TMDB API
- HTML ve CSS

## Veri Seti

Projede GroupLens tarafından yayımlanan MovieLens Latest Small veri seti kullanılmıştır.

| Özellik | Değer |
|---|---:|
| Film sayısı | 9.742 |
| Kullanıcı sayısı | 610 |
| Toplam puanlama | 100.836 |
| Film türü sayısı | 19 |
| Minimum puan | 0,5 |
| Maksimum puan | 5,0 |
| Ortalama puan | 3,50 |

Veri seti kaynağı:

https://grouplens.org/datasets/movielens/

Veri setinin kullanımı GroupLens tarafından belirtilen lisans ve kullanım koşullarına tabidir.

## Deney Tasarımı

Veri seti kullanıcı bazında yaklaşık %80 eğitim ve %20 test olacak şekilde ayrılmıştır.

- Eğitim verisi: 80.419 (%79,75)
- Test verisi: 20.417 (%20,25)
- Random state: 42
- Beğeni eşiği: 4,0
- Öneri sayısı (K): 5
- Değerlendirilen kullanıcı sayısı: 600
- Değerlendirme dışı kullanıcı sayısı: 10
- Ortak eğitim/test kaydı: 0

Her iki model aynı aday film kümesi ve uygun kullanıcılar üzerinde değerlendirilmiştir.

## Deneysel Başarım Sonuçları

| Metrik | İçerik Tabanlı | İş Birlikçi (KNN) |
|---|---:|---:|
| Precision@5 | %0,93 | %21,00 |
| Recall@5 | %0,41 | %10,34 |
| F1@5 | %0,51 | %11,26 |
| Hit Rate@5 | %4,67 | %58,17 |

Gerçekleştirilen deneyde iş birlikçi filtreleme modeli dört değerlendirme metriğinde de daha başarılı olmuştur.

## Uygulama Özellikleri

- Film arama ve seçme
- Öneri algoritması seçme
- Öneri sayısını belirleme
- Film afişlerini görüntüleme
- Türkçe film açıklamaları
- Film benzerlik puanları
- TMDB ve MovieLens puanları
- İki modelin karşılaştırılması
- Akademik başarım grafikleri
- Veri analizi grafikleri
- Netflix tarzı kullanıcı arayüzü

## Kurulum

Bilgisayarınızda Python 3.12 kurulu olmalıdır.

Proje klasöründe terminal açarak aşağıdaki komutları çalıştırınız.

### 1. Sanal ortam oluşturma

    py -3.12 -m venv .venv

### 2. Sanal ortamı etkinleştirme (Windows PowerShell)

    .\.venv\Scripts\Activate.ps1

### 3. Gerekli kütüphaneleri yükleme

    python -m pip install -r requirements.txt

### 4. TMDB API ayarları

.env.example dosyasını .env adıyla kopyalayınız.

TMDB üzerinden alınan kişisel API anahtarını aşağıdaki biçimde ekleyiniz.

    TMDB_API_KEY=kendi_api_anahtariniz

API anahtarı olmadan öneri algoritmaları çalışabilir ancak film afişleri ve ek film bilgileri görüntülenemez.

### 5. Uygulamayı çalıştırma

    python -m streamlit run app.py

Tarayıcı üzerinden aşağıdaki adrese erişiniz:

http://localhost:8501

## Proje Dosyaları

| Dosya | Açıklama |
|---|---|
| app.py | Streamlit kullanıcı arayüzü |
| veriAnalizi.py | Veri analizi ve görselleştirme |
| icerikTabanli.py | İçerik tabanlı öneri modeli |
| isBirlikci.py | KNN öneri modeli |
| degerlendirme.py | Akademik başarım değerlendirmesi |
| tmdbServis.py | TMDB API bağlantısı |
| tmdbTest.py | API bağlantı testi |
| filmTurleri.py | Film türlerinin Türkçeleştirilmesi |
| modelSonuclari.csv | Deneysel başarım sonuçları |
| requirements.txt | Python bağımlılıkları |
| .env.example | Örnek API yapılandırması |
| data/ | MovieLens veri seti |
| grafikler/ | Veri ve başarım grafikleri |
| assets/ | Görsel kaynaklar |
| .streamlit/ | Arayüz tema ayarları |

## Etik ve Sınırlılıklar

- Uygulama kullanıcıların kişisel bilgilerini talep etmez.
- Popüler filmlerin daha sık önerilmesi mümkündür.
- Yeni ve az puanlanmış filmlerde öneri kalitesi düşebilir.
- İçerik tabanlı model yalnızca film türlerinden yararlanmaktadır.
- Benzerlik puanı, kullanıcının filmi beğenme olasılığı değildir.
- Deney sonuçları kullanılan veri seti ve deney koşullarıyla sınırlıdır.
- Puanlanmamış filmlerin kullanıcı tarafından beğenilip beğenilmediği bilinmemektedir.
- Film afişleri ve ek film bilgileri internet bağlantısı gerektirir.
- Görsel uygulamada tüm mevcut puanlamalar kullanılırken akademik değerlendirmede eğitim ve test ayrımı korunmaktadır.

## Kaynaklar

- MovieLens: https://grouplens.org/
- Scikit-learn: https://scikit-learn.org/
- Streamlit: https://streamlit.io/
- TMDB: https://www.themoviedb.org/
- Pandas: https://pandas.pydata.org/

This product uses the TMDB API but is not endorsed or certified by TMDB.

## Proje Bilgileri

- Ders: Yapay Zekâ Uygulamaları
- Öğretim Elemanı: Öğr. Gör. Sena Nur Benli
- Proje Konusu: Film Öneri Sistemi
- Proje Adı: CINEFLIX
- Geliştirici: [Koray BAYRAK]
- Yıl: 2026
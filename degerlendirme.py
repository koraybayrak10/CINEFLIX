
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Veri setlerini oku
movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

# Egitim ve test listeleri
egitimListesi = []
testListesi = []

# Her kullanicinin puanlamalarini ayir
for userID, grup in ratings.groupby("userId"):

    egitim, test = train_test_split(
        grup,
        test_size=0.20,
        random_state=42
    )

    egitimListesi.append(egitim)
    testListesi.append(test)

# Parcalari birlestir
egitimVerisi = pd.concat(
    egitimListesi,
    ignore_index=True
)

testVerisi = pd.concat(
    testListesi,
    ignore_index=True
)

# Sonuclari goster
print("--- VERI AYIRMA SONUCLARI ---")

print("Toplam puanlama:", len(ratings))
print("Egitim verisi:", len(egitimVerisi))
print("Test verisi:", len(testVerisi))

print("\nEgitim yuzdesi:",
      round(len(egitimVerisi) / len(ratings) * 100, 2))

print("Test yuzdesi:",
      round(len(testVerisi) / len(ratings) * 100, 2))

print("\nEgitimdeki kullanici sayisi:",
      egitimVerisi["userId"].nunique())

print("Testteki kullanici sayisi:",
      testVerisi["userId"].nunique())

# Veri sizintisi kontrolu
ortakKayitlar = egitimVerisi.merge(
    testVerisi,
    on=["userId", "movieId"]
)

print("\nOrtak kayit sayisi:", len(ortakKayitlar))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

# --- ORTAK FILM KUMESI ---

ortakFilmler = movies[
    (movies["genres"] != "(no genres listed)") &
    (movies["movieId"].isin(egitimVerisi["movieId"]))
].copy()

ortakFilmler = ortakFilmler.sort_values(
    "movieId"
).reset_index(drop=True)

filmIDleri = ortakFilmler["movieId"].tolist()

filmIndeksleri = {
    filmID: i
    for i, filmID in enumerate(filmIDleri)
}

print("\nOrtak film sayisi:", len(ortakFilmler))


# --- MODEL 1: ICERIK TABANLI ---

tfidf = TfidfVectorizer(
    tokenizer=lambda text: text.split("|"),
    token_pattern=None
)

tfidfMatrix = tfidf.fit_transform(
    ortakFilmler["genres"]
)

print("\nIcerik tabanli model hazir!")
print("TF-IDF matris boyutu:", tfidfMatrix.shape)


# --- MODEL 2: IS BIRLIKCI ---

filmMatrisi = egitimVerisi.pivot_table(
    index="movieId",
    columns="userId",
    values="rating"
).fillna(0)

# Iki modelde film siralamasini esitle
filmMatrisi = filmMatrisi.reindex(
    index=filmIDleri,
    fill_value=0
)

seyrekMatris = csr_matrix(filmMatrisi.values)

knnModel = NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)

knnModel.fit(seyrekMatris)

print("\nIs birlikci model hazir!")
print("KNN matris boyutu:", seyrekMatris.shape)

print("\nIki model de degerlendirmeye hazir!")

# --- ONERI FONKSIYONLARI ---

# Icerik tabanli oneri
def icerikOner(begenilenFilmler, izlenenFilmler, k=5):

    indeksler = [
        filmIndeksleri[f]
        for f in begenilenFilmler
        if f in filmIndeksleri
    ]

    if not indeksler:
        return []

    # Begenilen filmlerin ortalama benzerligi
    puanlar = cosine_similarity(
        tfidfMatrix[indeksler],
        tfidfMatrix
    ).mean(axis=0)

    siralama = np.argsort(-puanlar, kind="stable")

    oneriler = [
        filmIDleri[i]
        for i in siralama
        if filmIDleri[i] not in izlenenFilmler
        and puanlar[i] > 0
    ]

    return oneriler[:k]


# Is birlikci oneri
def isBirlikciOner(begenilenFilmler, izlenenFilmler, k=5):

    indeksler = [
        filmIndeksleri[f]
        for f in begenilenFilmler
        if f in filmIndeksleri
    ]

    if not indeksler:
        return []

    puanlar = np.zeros(len(filmIDleri))

    # Begenilen filmlerin komsularini bul
    mesafeler, komsular = knnModel.kneighbors(
        seyrekMatris[indeksler],
        n_neighbors=min(50, len(filmIDleri))
    )

    for mesafeListesi, komsuListesi in zip(
        mesafeler, komsular
    ):
        for mesafe, indeks in zip(
            mesafeListesi, komsuListesi
        ):
            puanlar[indeks] += max(0, 1 - mesafe)

    puanlar = puanlar / len(indeksler)

    siralama = np.argsort(-puanlar, kind="stable")

    oneriler = [
        filmIDleri[i]
        for i in siralama
        if filmIDleri[i] not in izlenenFilmler
        and puanlar[i] > 0
    ]

    return oneriler[:k]

# --- BASARIM METRIKLERI ---

def metrikHesapla(oneriler, gercekFilmler, k=5):

    dogruOneriler = len(
        set(oneriler) & set(gercekFilmler)
    )

    precision = dogruOneriler / k

    recall = (
        dogruOneriler / len(gercekFilmler)
        if gercekFilmler else 0
    )

    if precision + recall > 0:
        f1 = (
            2 * precision * recall /
            (precision + recall)
        )
    else:
        f1 = 0

    hitRate = 1 if dogruOneriler > 0 else 0

    return precision, recall, f1, hitRate

# --- MODELLERI TEST ET ---

icerikSonuclari = []
isBirlikciSonuclari = []

ortakFilmSeti = set(filmIDleri)

print("\nModel testleri basliyor...")

for userID, grup in egitimVerisi.groupby("userId"):

    # Kullanicinin daha once puanladigi filmler
    izlenenFilmler = set(grup["movieId"])

    # Egitim verisinde begenilen filmler
    begenilenFilmler = set(
        grup[grup["rating"] >= 4]["movieId"]
    ) & ortakFilmSeti

    # Test verisindeki gercek tercihler
    kullaniciTest = testVerisi[
        testVerisi["userId"] == userID
    ]

    gercekFilmler = set(
        kullaniciTest[
            kullaniciTest["rating"] >= 4
        ]["movieId"]
    ) & ortakFilmSeti

    # Degerlendirmeye uygun olmayan kullanicilar
    if not begenilenFilmler or not gercekFilmler:
        continue

    # Birinci modelin onerileri
    icerikOnerileri = icerikOner(
        begenilenFilmler,
        izlenenFilmler
    )

    # Ikinci modelin onerileri
    isBirlikciOnerileri = isBirlikciOner(
        begenilenFilmler,
        izlenenFilmler
    )

    # Basarim sonuclarini kaydet
    icerikSonuclari.append(
        metrikHesapla(
            icerikOnerileri,
            gercekFilmler
        )
    )

    isBirlikciSonuclari.append(
        metrikHesapla(
            isBirlikciOnerileri,
            gercekFilmler
        )
    )

    if len(icerikSonuclari) % 50 == 0:
        print(
            len(icerikSonuclari),
            "kullanici test edildi."
        )

# Ortalama basarim degerleri
if not icerikSonuclari:
    raise ValueError("Uygun test kullanicisi bulunamadi.")

icerikOrtalama = np.mean(
    icerikSonuclari, axis=0
)

isBirlikciOrtalama = np.mean(
    isBirlikciSonuclari, axis=0
)

# Sonuc tablosu
sonuclar = pd.DataFrame(
    [icerikOrtalama, isBirlikciOrtalama],
    index=["Icerik Tabanli", "Is Birlikci"],
    columns=[
        "Precision@5",
        "Recall@5",
        "F1@5",
        "Hit Rate@5"
    ]
)

print("\n--- MODEL BASARIM SONUCLARI ---")

print("Test edilen kullanici sayisi:",
      len(icerikSonuclari))

print("Degerlendirme disi kullanici:",
      610 - len(icerikSonuclari))

print("\n", sonuclar.round(4))

# Sonuclari CSV dosyasina kaydet
sonuclar.to_csv("modelSonuclari.csv")

import matplotlib.pyplot as plt
import os

os.makedirs("grafikler", exist_ok=True)

# Model karsilastirma grafigi
ax = (sonuclar.T * 100).plot(
    kind="bar",
    figsize=(12, 6),
    color=["steelblue", "seagreen"]
)

plt.title("Film Oneri Modellerinin Basarim Karsilastirmasi")
plt.xlabel("Basarim Metrikleri")
plt.ylabel("Basarim Orani (%)")
plt.xticks(rotation=0)
plt.legend(title="Modeller")
plt.grid(axis="y", alpha=0.3)

# Sutunlarin uzerine degerleri yaz
for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f",
        padding=3
    )

plt.tight_layout()

plt.savefig(
    "grafikler/modelKarsilastirma.png",
    dpi=300
)

plt.show()

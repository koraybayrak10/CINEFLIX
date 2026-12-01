
import pandas as pd

# Veri setlerini oku
movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

# İlk 5 filmi göster
print("İlk 5 film:")
print(movies.head())

# Veri seti bilgilerini göster
print("\nFilm sayısı:", len(movies))
print("Puanlama sayısı:", len(ratings))
print("Kullanıcı sayısı:", ratings["userId"].nunique())

# Eksik veri kontrolü
print("\nFilmlerdeki eksik veriler:")
print(movies.isnull().sum())

print("\nPuanlamalardaki eksik veriler:")
print(ratings.isnull().sum())

# Tekrar eden kayıtların kontrolü
print("\nTekrar eden film kayıtları:")
print(movies.duplicated().sum())

print("\nTekrar eden puanlama kayıtları:")
print(ratings.duplicated().sum())

# Puanlama istatistikleri
print("\nPuanlama istatistikleri:")
print(ratings["rating"].describe())

import matplotlib.pyplot as plt
import os

# Grafiklerin kaydedileceği klasör
os.makedirs("grafikler", exist_ok=True)

# Puanların dağılımını hesapla
puanDagilimi = ratings["rating"].value_counts().sort_index()

# Grafik oluştur
plt.figure(figsize=(10, 6))

puanDagilimi.plot(kind="bar", color="steelblue")

plt.title("Film Puanlarının Dağılımı")
plt.xlabel("Film Puanı")
plt.ylabel("Puanlama Sayısı")
plt.xticks(rotation=0)
plt.tight_layout()

# Grafiği kaydet
plt.savefig("grafikler/puanDagilimi.png", dpi=300)

# Grafiği ekranda göster
plt.show()

# Film türlerini birbirinden ayır
filmTurleri = movies["genres"].str.split("|").explode()

# Türü belirtilmemiş filmleri grafiğe dahil etme
filmTurleri = filmTurleri[
    filmTurleri != "(no genres listed)"
]

# Her film türünün sayısını hesapla
turDagilimi = filmTurleri.value_counts()

print("\nFilm türlerinin dağılımı:")
print(turDagilimi)

# Film türleri grafiğini oluştur
plt.figure(figsize=(12, 7))

turDagilimi.sort_values().plot(
    kind="barh",
    color="seagreen"
)

plt.title("Film Türlerinin Dağılımı")
plt.xlabel("Film Sayısı")
plt.ylabel("Film Türü")
plt.tight_layout()

# Grafiği kaydet
plt.savefig("grafikler/turDagilimi.png", dpi=300)

plt.show()

# Veri kalitesi kontrolleri
print("\n--- VERI KALITESI ---")

print("Filmlerde eksik veri:",
      movies.isnull().sum().sum())

print("Puanlamalarda eksik veri:",
      ratings.isnull().sum().sum())

print("Tekrar eden film kaydi:",
      movies.duplicated().sum())

print("Tekrar eden puanlama:",
      ratings.duplicated().sum())

print("Tekrar eden film ID:",
      movies["movieId"].duplicated().sum())

print("Tekrar eden kullanici-film cifti:",
      ratings.duplicated(
          subset=["userId", "movieId"]
      ).sum())

print("Turu belirtilmemis film:",
      (movies["genres"] == "(no genres listed)").sum())

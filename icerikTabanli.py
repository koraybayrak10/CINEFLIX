
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Veri setini oku
movies = pd.read_csv("data/movies.csv")

# Turu belirtilmemis filmleri cikar
movies = movies[
    movies["genres"] != "(no genres listed)"
].copy()

# Satir indekslerini yeniden duzenle
movies = movies.reset_index(drop=True)

# TF-IDF modelini olustur
tfidf = TfidfVectorizer(
    tokenizer=lambda text: text.split("|"),
    token_pattern=None
)

# Film turlerini sayisal verilere donustur
tfidfMatrix = tfidf.fit_transform(movies["genres"])

# Sonuclari goster
print("Islenen film sayisi:", len(movies))

print("\nFilm turleri:")
print(tfidf.get_feature_names_out())

print("\nTF-IDF matris boyutu:")
print(tfidfMatrix.shape)


# Film onerme fonksiyonu
def filmOner(filmAdi, oneriSayisi=5):

    # Girilen filmi veri setinde ara
    bulunanFilmler = movies[
        movies["title"].str.contains(
            filmAdi,
            case=False,
            regex=False,
            na=False
        )
    ]

    # Film bulunamadiysa
    if bulunanFilmler.empty:
        print("Film bulunamadi!")
        return

    # Bulunan ilk filmin indeksini al
    filmIndex = bulunanFilmler.index[0]

    print("\nSecilen film:")
    print(movies.loc[filmIndex, "title"])

    # Diger filmlerle benzerligini hesapla
    benzerlik = cosine_similarity(
        tfidfMatrix[filmIndex],
        tfidfMatrix
    ).flatten()

    # Benzerlik puanlarini sirala
    siraliIndexler = benzerlik.argsort()[::-1]

    # Secilen filmi ve benzer olmayan filmleri cikar
    siraliIndexler = [
        i for i in siraliIndexler
        if i != filmIndex and benzerlik[i] > 0
    ]

    # En benzer filmleri sec
    oneriIndexleri = siraliIndexler[:oneriSayisi]
    print("Istenen oneri sayisi:", oneriSayisi)
    print("Bulunan benzer film sayisi:", len(siraliIndexler))
    print("Onerilen film sayisi:", len(oneriIndexleri))
    # Onerilen filmleri al
    oneriler = movies.iloc[oneriIndexleri][
        ["title", "genres"]
    ].copy()

    # Benzerlik puanlarini ekle
    oneriler["benzerlik"] = benzerlik[oneriIndexleri]

    # Onerileri ekrana yazdir
    print("\nOnerilen filmler:")
    print(oneriler.to_string(index=False))


# Kullanicidan film adi al
filmAdi = input("\nSevdiginiz bir film adi giriniz: ")

# Film onerme fonksiyonunu calistir
filmOner(filmAdi, 5)

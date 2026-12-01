
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

# Veri setlerini oku
movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

# Film-kullanici puanlama matrisi olustur
filmMatrisi = ratings.pivot_table(
    index="movieId",
    columns="userId",
    values="rating"
).fillna(0)

# Matrisi seyrek matris formatina donustur
seyrekMatris = csr_matrix(filmMatrisi.values)

# KNN modelini olustur
knnModel = NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)

# Modeli hazirla
knnModel.fit(seyrekMatris)

print("KNN modeli hazir!")
print("Matris boyutu:", filmMatrisi.shape)


# Film onerme fonksiyonu
def filmOner(filmAdi, oneriSayisi=5):

    # Film adini ara
    bulunanFilmler = movies[
        movies["title"].str.contains(
            filmAdi,
            case=False,
            regex=False,
            na=False
        )
    ]

    if bulunanFilmler.empty:
        print("Film bulunamadi!")
        return

    # Filmin ID bilgisini al
    filmID = bulunanFilmler.iloc[0]["movieId"]

    if filmID not in filmMatrisi.index:
        print("Bu filme ait puanlama bulunamadi!")
        return

    # Filmin matris icindeki konumunu bul
    filmIndex = filmMatrisi.index.get_loc(filmID)

    print("\nSecilen film:")
    print(bulunanFilmler.iloc[0]["title"])

    # En yakin komsulari bul
    mesafeler, indeksler = knnModel.kneighbors(
        seyrekMatris[filmIndex],
        n_neighbors=min(
            oneriSayisi + 1,
            len(filmMatrisi)
        )
    )

    print("\nOnerilen filmler:")

    sira = 1

    for mesafe, indeks in zip(
        mesafeler[0], indeksler[0]
    ):

        # Secilen filmi tekrar onerme
        if indeks == filmIndex:
            continue

        # Benzerlik puanini hesapla
        benzerlik = 1 - mesafe

        if benzerlik <= 0:
            continue

        # Onerilen filmin bilgilerini al
        oneriID = filmMatrisi.index[indeks]

        oneriFilm = movies[
            movies["movieId"] == oneriID
        ].iloc[0]

        print(
            f"{sira}. {oneriFilm['title']} "
            f"| Benzerlik: {benzerlik:.4f}"
        )

        sira += 1

        if sira > oneriSayisi:
            break


# Kullanicidan film adi al
filmAdi = input("\nSevdiginiz bir film adi giriniz: ")

# Film onerme fonksiyonunu calistir
filmOner(filmAdi)

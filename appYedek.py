
import streamlit as st
import pandas as pd
import numpy as np
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix


# --- SAYFA AYARLARI ---

st.set_page_config(
    page_title="Film Öneri Sistemi",
    page_icon="🎬",
    layout="wide"
)


# --- VERI VE MODELLERI HAZIRLA ---

@st.cache_resource
def modelleriHazirla():

    movies = pd.read_csv("data/movies.csv")
    ratings = pd.read_csv("data/ratings.csv")

    # Icerik tabanli model
    icerikFilmleri = movies[
        movies["genres"] != "(no genres listed)"
    ].copy().reset_index(drop=True)

    tfidf = TfidfVectorizer(
        tokenizer=lambda text: text.split("|"),
        token_pattern=None
    )

    tfidfMatrix = tfidf.fit_transform(
        icerikFilmleri["genres"]
    )

    # Is birlikci model
    filmMatrisi = ratings.pivot_table(
        index="movieId",
        columns="userId",
        values="rating"
    ).fillna(0)

    seyrekMatris = csr_matrix(
        filmMatrisi.values
    )

    knnModel = NearestNeighbors(
        metric="cosine",
        algorithm="brute"
    )

    knnModel.fit(seyrekMatris)

    return (
        movies,
        ratings,
        icerikFilmleri,
        tfidfMatrix,
        filmMatrisi,
        seyrekMatris,
        knnModel
    )


(
    movies,
    ratings,
    icerikFilmleri,
    tfidfMatrix,
    filmMatrisi,
    seyrekMatris,
    knnModel
) = modelleriHazirla()


# --- ICERIK TABANLI ONERI ---

def icerikOner(filmID, oneriSayisi):

    bulunanFilm = icerikFilmleri[
        icerikFilmleri["movieId"] == filmID
    ]

    if bulunanFilm.empty:
        return pd.DataFrame()

    filmIndex = bulunanFilm.index[0]

    benzerlik = cosine_similarity(
        tfidfMatrix[filmIndex],
        tfidfMatrix
    ).flatten()

    siralama = benzerlik.argsort()[::-1]

    indeksler = [
        i for i in siralama
        if i != filmIndex and benzerlik[i] > 0
    ][:oneriSayisi]

    oneriler = icerikFilmleri.iloc[indeksler][
        ["title", "genres"]
    ].copy()

    oneriler["benzerlik"] = benzerlik[indeksler]

    return oneriler


# --- IS BIRLIKCI ONERI ---

def isBirlikciOner(filmID, oneriSayisi):

    if filmID not in filmMatrisi.index:
        return pd.DataFrame()

    filmIndex = filmMatrisi.index.get_loc(filmID)

    mesafeler, indeksler = knnModel.kneighbors(
        seyrekMatris[filmIndex],
        n_neighbors=min(
            oneriSayisi + 1,
            len(filmMatrisi)
        )
    )

    oneriler = []

    for mesafe, indeks in zip(
        mesafeler[0], indeksler[0]
    ):

        if indeks == filmIndex:
            continue

        benzerlik = 1 - mesafe

        if benzerlik <= 0:
            continue

        oneriID = filmMatrisi.index[indeks]

        film = movies[
            movies["movieId"] == oneriID
        ].iloc[0]

        oneriler.append({
            "title": film["title"],
            "genres": film["genres"],
            "benzerlik": benzerlik
        })

    return pd.DataFrame(oneriler[:oneriSayisi])


# --- ONERILERI GOSTER ---

def onerileriGoster(oneriler):

    if oneriler.empty:
        st.warning("Bu film için öneri bulunamadı.")
        return

    for sira, (_, film) in enumerate(
        oneriler.iterrows(), start=1
    ):

        with st.container(border=True):

            st.subheader(
                f"{sira}. {film['title']}"
            )

            st.caption(
                "Film türleri: " +
                film["genres"].replace("|", ", ")
            )

            puan = float(
                np.clip(film["benzerlik"], 0, 1)
            )

            st.progress(puan)

            st.write(
                f"Benzerlik puanı: %{puan * 100:.2f}"
            )


# --- KULLANICI ARAYUZU ---

st.title("🎬 Film Öneri Sistemi")

st.write(
    "Sevdiğiniz filmlere göre yeni filmler keşfedin."
)

sutun1, sutun2, sutun3 = st.columns(3)

sutun1.metric("Film Sayısı", len(movies))
sutun2.metric("Kullanıcı Sayısı",
              ratings["userId"].nunique())
sutun3.metric("Puanlama Sayısı", len(ratings))

st.divider()


# --- YAN MENU ---

st.sidebar.title("⚙️ Öneri Ayarları")

algoritma = st.sidebar.radio(
    "Öneri algoritması",
    [
        "İçerik Tabanlı (TF-IDF)",
        "İş Birlikçi (KNN)",
        "İki Modeli Karşılaştır"
    ]
)

oneriSayisi = st.sidebar.slider(
    "Öneri sayısı",
    min_value=1,
    max_value=10,
    value=5
)

st.sidebar.info(
    "MovieLens veri seti kullanılarak geliştirilmiştir."
)


# --- SEKMELER ---

sekme1, sekme2, sekme3 = st.tabs([
    "🎬 Film Önerileri",
    "📊 Model Başarımı",
    "📈 Veri Analizi"
])


# --- FILM ONERI SEKMESI ---

with sekme1:

    filmAdlari = movies.set_index("movieId")["title"]

    secilenFilmID = st.selectbox(
        "Sevdiğiniz bir filmi seçiniz:",
        options=filmAdlari.index.tolist(),
        format_func=lambda filmID: filmAdlari.loc[filmID],
        index=None,
        placeholder="Film adı yazınız..."
    )

    if st.button(
        "Film Öner",
        type="primary",
        use_container_width=True
    ):

        if secilenFilmID is None:

            st.warning("Lütfen bir film seçiniz.")

        else:

            st.success(
                f"Seçilen film: "
                f"{filmAdlari.loc[secilenFilmID]}"
            )

            if algoritma == "İçerik Tabanlı (TF-IDF)":

                st.header("İçerik Tabanlı Öneriler")

                onerileriGoster(
                    icerikOner(
                        secilenFilmID,
                        oneriSayisi
                    )
                )

            elif algoritma == "İş Birlikçi (KNN)":

                st.header("İş Birlikçi Öneriler")

                onerileriGoster(
                    isBirlikciOner(
                        secilenFilmID,
                        oneriSayisi
                    )
                )

            else:

                sol, sag = st.columns(2)

                with sol:

                    st.header("İçerik Tabanlı")

                    onerileriGoster(
                        icerikOner(
                            secilenFilmID,
                            oneriSayisi
                        )
                    )

                with sag:

                    st.header("İş Birlikçi")

                    onerileriGoster(
                        isBirlikciOner(
                            secilenFilmID,
                            oneriSayisi
                        )
                    )


# --- MODEL BASARIM SEKMESI ---

with sekme2:

    st.header("Model Başarım Karşılaştırması")

    st.write(
        "Modellerin bağımsız test verisi üzerindeki "
        "akademik değerlendirme sonuçları."
    )

    if os.path.exists("modelSonuclari.csv"):

        sonuclar = pd.read_csv(
            "modelSonuclari.csv",
            index_col=0
        )

        st.dataframe(
            (sonuclar * 100).round(2)
        )

    else:

        st.warning("Model sonuç dosyası bulunamadı.")

    grafikYolu = "grafikler/modelKarsilastirma.png"

    if os.path.exists(grafikYolu):

        st.image(grafikYolu)

    st.info(
        "Benzerlik puanları ile akademik başarım "
        "metrikleri farklı kavramlardır."
    )


# --- VERI ANALIZI SEKMESI ---

with sekme3:

    st.header("Veri Seti Analizi")

    st.write("Film puanlarının ve türlerinin dağılımı.")

    if os.path.exists("grafikler"):

        for dosya in sorted(os.listdir("grafikler")):

            if (
                dosya.endswith(".png")
                and dosya != "modelKarsilastirma.png"
            ):

                st.image(
                    os.path.join("grafikler", dosya)
                )


# --- ALT BILGI ---

st.divider()

st.caption(
    "Film Öneri Sistemi | MovieLens | "
    "Python & Streamlit"
)

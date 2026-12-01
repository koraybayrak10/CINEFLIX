
import streamlit as st
import pandas as pd
import numpy as np
import os
import html

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

from tmdbServis import filmBilgisiGetir
from filmTurleri import turleriCevir


# =====================================
# SAYFA AYARLARI
# =====================================

st.set_page_config(
    page_title="CINEFLIX | Film Öneri Sistemi",
    page_icon="🎬",
    layout="wide"
)


# =====================================
# CSS TASARIMI
# =====================================

st.markdown("""
<style>

.stApp {
    background-color: #141414;
    color: #ffffff;
}

.block-container {
    padding-top: 2rem;
    max-width: 1500px;
}

.logo {
    color: #E50914;
    font-size: 48px;
    font-weight: 900;
    letter-spacing: 4px;
    margin-bottom: 0px;
}

.slogan {
    color: #aaaaaa;
    font-size: 17px;
    margin-bottom: 25px;
}

.stButton > button {
    background-color: #E50914;
    color: white;
    border: none;
    border-radius: 6px;
    font-weight: bold;
    min-height: 45px;
}

.stButton > button:hover {
    background-color: #b20710;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #1b1b1b;
}

[data-testid="stMetric"] {
    background-color: #222222;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #333333;
}

[data-testid="stImage"] img {
    border-radius: 8px;
}

.film-baslik {
    font-size: 17px;
    font-weight: bold;
    color: white;
    margin-top: 8px;
}

.benzerlik {
    color: #46d369;
    font-size: 15px;
    font-weight: bold;
}

.film-tur {
    color: #aaaaaa;
    font-size: 13px;
}

.hero {
    background-size: cover;
    background-position: center;
    min-height: 350px;
    border-radius: 12px;
    padding: 35px;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    color: white;
}

.hero p {
    max-width: 750px;
    color: #eeeeee;
}

.afis-yok {
    aspect-ratio: 2 / 3;
    background-color: #222222;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 50px;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# VERI VE MODELLER
# =====================================

@st.cache_resource
def modelleriHazirla():

    movies = pd.read_csv("data/movies.csv")
    ratings = pd.read_csv("data/ratings.csv")
    links = pd.read_csv("data/links.csv")

    # TMDB ID bilgilerini filmlerle birlestir
    movies = movies.merge(
        links[["movieId", "tmdbId"]],
        on="movieId",
        how="left"
    )

    # Film puanlama istatistikleri
    istatistikler = ratings.groupby(
        "movieId"
    )["rating"].agg(["mean", "count"])

    istatistikler.columns = [
        "ortalamaPuan",
        "puanlamaSayisi"
    ]

    movies = movies.merge(
        istatistikler,
        on="movieId",
        how="left"
    )

    movies["puanlamaSayisi"] = (
        movies["puanlamaSayisi"]
        .fillna(0)
        .astype(int)
    )

    # ICERIK TABANLI MODEL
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

    # IS BIRLIKCI MODEL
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

filmSozlugu = movies.set_index("movieId")


# =====================================
# TMDB FILM BILGISI
# =====================================

def detayGetir(filmID):

    film = filmSozlugu.loc[filmID]

    tmdbID = film["tmdbId"]

    if pd.isna(tmdbID):
        return {}

    return filmBilgisiGetir(int(tmdbID))


# =====================================
# ICERIK TABANLI ONERI
# =====================================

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

    oneriler = icerikFilmleri.iloc[
        indeksler
    ].copy()

    oneriler["benzerlik"] = benzerlik[indeksler]

    return oneriler


# =====================================
# IS BIRLIKCI ONERI
# =====================================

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

        film = filmSozlugu.loc[
            oneriID
        ].to_dict()

        film["movieId"] = oneriID
        film["benzerlik"] = benzerlik

        oneriler.append(film)

    return pd.DataFrame(
        oneriler[:oneriSayisi]
    )


# =====================================
# SECILEN FILMIN BUYUK GORSELI
# =====================================

def heroGoster(filmID):

    film = filmSozlugu.loc[filmID]
    detay = detayGetir(filmID)

    baslik = html.escape(
        str(detay.get("baslik") or film["title"])
    )

    aciklama = html.escape(
        str(
            detay.get("aciklama")
            or "Bu film için açıklama bulunamadı."
        )
    )

    turler = html.escape(
        turleriCevir(film["genres"])
    )

    arkaPlan = detay.get("arkaPlan")

    tarih = detay.get("tarih") or ""
    yil = html.escape(tarih[:4])

    sure = detay.get("sure") or "-"
    puan = detay.get("puan") or 0

    arkaPlanCSS = "background-color: #222222;"

    if arkaPlan and arkaPlan.startswith(
        "https://image.tmdb.org/"
    ):
        arkaPlanCSS = (
            "background-image: "
            "linear-gradient("
            "to right, "
            "rgba(0,0,0,0.95), "
            "rgba(0,0,0,0.25)), "
            f"url('{html.escape(arkaPlan, quote=True)}');"
        )

    st.markdown(f"""
    <div class="hero" style="{arkaPlanCSS}">
        <h1>{baslik}</h1>
        <p>
            ⭐ {puan:.2f}/10 &nbsp; |
            &nbsp; {yil} &nbsp; |
            &nbsp; {sure} dk
        </p>
        <p>{turler}</p>
        <p>{aciklama}</p>
    </div>
    """, unsafe_allow_html=True)


# =====================================
# FILM KARTLARI
# =====================================

def filmKartlariGoster(oneriler):

    if oneriler.empty:
        st.warning(
            "Bu film için öneri bulunamadı."
        )
        return

    # Her satirda en fazla 5 film
    for baslangic in range(0, len(oneriler), 5):

        parca = oneriler.iloc[
            baslangic:baslangic + 5
        ]

        sutunlar = st.columns(5)

        for sutun, (_, film) in zip(
            sutunlar, parca.iterrows()
        ):

            with sutun:

                detay = detayGetir(
                    film["movieId"]
                )

                afis = detay.get("afis")

                baslik = (
                    detay.get("baslik")
                    or film["title"]
                )

                if afis:
                    st.image(
                        afis,
                        use_container_width=True
                    )
                else:
                    st.markdown(
                        '<div class="afis-yok">🎬</div>',
                        unsafe_allow_html=True
                    )

                st.markdown(
                    f'<div class="film-baslik">'
                    f'{html.escape(str(baslik))}'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.caption(film["title"])

                benzerlik = float(
                    np.clip(
                        film["benzerlik"], 0, 1
                    )
                )

                st.markdown(
                    f'<div class="benzerlik">'
                    f'%{benzerlik * 100:.2f} benzerlik'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.progress(benzerlik)

                st.caption(
                    turleriCevir(film["genres"])
                )

                if detay.get("puan"):
                    st.write(
                        f"⭐ TMDB: "
                        f"{detay['puan']:.1f}/10"
                    )

                if pd.notna(
                    film["ortalamaPuan"]
                ):
                    st.caption(
                        f"MovieLens: "
                        f"{film['ortalamaPuan']:.2f}/5"
                    )

                st.caption(
                    f"{film['puanlamaSayisi']} puanlama"
                )

                with st.expander("Film hakkında"):

                    st.write(
                        detay.get("aciklama")
                        or "Açıklama bulunamadı."
                    )

                    if detay.get("sure"):
                        st.write(
                            f"Süre: "
                            f"{detay['sure']} dakika"
                        )

                    if detay.get("tarih"):
                        st.write(
                            f"Vizyon: "
                            f"{detay['tarih']}"
                        )


# =====================================
# UST BASLIK
# =====================================

st.markdown(
    '<div class="logo">CINEFLIX</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="slogan">'
    'Sevdiğin filmlerden yeni dünyalara.'
    '</div>',
    unsafe_allow_html=True
)

s1, s2, s3 = st.columns(3)

s1.metric("🎬 Film Sayısı", len(movies))

s2.metric(
    "👥 Kullanıcı Sayısı",
    ratings["userId"].nunique()
)

s3.metric(
    "⭐ Puanlama Sayısı",
    len(ratings)
)

st.divider()


# =====================================
# YAN MENU
# =====================================

st.sidebar.markdown("# 🎬 CINEFLIX")

st.sidebar.header("Öneri Ayarları")

algoritma = st.sidebar.radio(
    "Algoritma seçiniz",
    [
        "İçerik Tabanlı (TF-IDF)",
        "İş Birlikçi (KNN)",
        "İki Modeli Karşılaştır"
    ],
    index=1
)

oneriSayisi = st.sidebar.slider(
    "Öneri sayısı",
    min_value=1,
    max_value=10,
    value=5
)

st.sidebar.divider()

st.sidebar.info(
    "Yapay zekâ destekli film öneri sistemi"
)

st.sidebar.caption(
    "Python • Streamlit • Scikit-learn"
)


# =====================================
# SEKMELER
# =====================================

sekme1, sekme2, sekme3, sekme4 = st.tabs([
    "🎬 Film Keşfet",
    "📊 Model Başarımı",
    "📈 Veri Analizi",
    "ℹ️ Proje Hakkında"
])


# =====================================
# FILM KESFET
# =====================================

with sekme1:

    filmAdlari = movies.set_index(
        "movieId"
    )["title"]

    secilenFilmID = st.selectbox(
        "Sevdiğin filmi ara",
        options=filmAdlari.index.tolist(),
        format_func=lambda f: filmAdlari.loc[f],
        index=None,
        placeholder="Örn: Interstellar, Inception..."
    )

    if st.button(
        "▶ Benzer Filmleri Keşfet",
        use_container_width=True
    ):

        if secilenFilmID is None:
            st.warning("Lütfen bir film seç.")
        else:
            st.session_state["seciliFilm"] = (
                secilenFilmID
            )

            st.session_state["algoritma"] = algoritma

            st.session_state["oneriSayisi"] = (
                oneriSayisi
            )

    if "seciliFilm" in st.session_state:

        aktifFilm = st.session_state["seciliFilm"]

        aktifAlgoritma = st.session_state["algoritma"]

        aktifSayi = st.session_state["oneriSayisi"]

        heroGoster(aktifFilm)

        if aktifAlgoritma in [
            "İçerik Tabanlı (TF-IDF)",
            "İki Modeli Karşılaştır"
        ]:

            st.header("🎬 İçerik Tabanlı Öneriler")

            st.caption(
                "Film türlerinin benzerliğine göre"
            )

            with st.spinner(
                "Filmler hazırlanıyor..."
            ):
                filmKartlariGoster(
                    icerikOner(
                        aktifFilm,
                        aktifSayi
                    )
                )

        if aktifAlgoritma in [
            "İş Birlikçi (KNN)",
            "İki Modeli Karşılaştır"
        ]:

            st.header("🔥 İş Birlikçi Öneriler")

            st.caption(
                "Kullanıcı puanlama davranışlarına göre"
            )

            with st.spinner(
                "Filmler hazırlanıyor..."
            ):
                filmKartlariGoster(
                    isBirlikciOner(
                        aktifFilm,
                        aktifSayi
                    )
                )

    else:

        st.info(
            "Film seçerek yeni filmler keşfetmeye başla."
        )


# =====================================
# MODEL BASARIMI
# =====================================

with sekme2:

    st.header("Model Başarım Karşılaştırması")

    st.caption(
        "Bağımsız eğitim ve test ayrımıyla "
        "elde edilen deney sonuçları."
    )

    if os.path.exists("modelSonuclari.csv"):

        sonuclar = pd.read_csv(
            "modelSonuclari.csv",
            index_col=0
        )

        st.dataframe(
            (sonuclar * 100).round(2),
            use_container_width=True
        )

    else:
        st.warning("Sonuç dosyası bulunamadı.")

    grafik = "grafikler/modelKarsilastirma.png"

    if os.path.exists(grafik):
        st.image(
            grafik,
            use_container_width=True
        )

    st.success(
        "Gerçekleştirilen deneyde KNN modeli "
        "dört metrikte de daha başarılı olmuştur."
    )

    st.info(
        "Film benzerliği, model başarım oranı "
        "ve kullanıcı puanı farklı kavramlardır."
    )


# =====================================
# VERI ANALIZI
# =====================================

with sekme3:

    st.header("MovieLens Veri Seti Analizi")

    if os.path.exists("grafikler"):

        for dosya in sorted(
            os.listdir("grafikler")
        ):

            if (
                dosya.endswith(".png")
                and dosya != "modelKarsilastirma.png"
            ):

                st.image(
                    os.path.join(
                        "grafikler", dosya
                    ),
                    use_container_width=True
                )


# =====================================
# PROJE HAKKINDA
# =====================================

with sekme4:

    st.header("CINEFLIX Hakkında")

    st.write("""
    CINEFLIX, makine öğrenmesi yöntemleriyle
    geliştirilmiş akademik bir film öneri
    sistemi projesidir.
    """)

    st.subheader("Kullanılan algoritmalar")

    st.markdown("""
    - İçerik tabanlı filtreleme
    - TF-IDF
    - Cosine Similarity
    - İş birlikçi filtreleme
    - K-Nearest Neighbors (KNN)
    """)

    st.subheader("Etik ve sınırlılıklar")

    st.markdown("""
    - Kullanıcıların kişisel bilgileri toplanmaz.
    - Öneriler geçmiş puanlama verilerine dayanır.
    - Popüler filmler daha fazla önerilebilir.
    - Yeni ve az puanlanmış filmlerde öneri
      kalitesi düşebilir.
    - İçerik tabanlı model yalnızca film
      türlerinden yararlanır.
    - Film afişleri ve açıklamaları için
      internet bağlantısı gereklidir.
    - Benzerlik puanı, filmi beğenme
      olasılığı değildir.
    """)

    st.subheader("Veri kaynakları")

    st.markdown("""
    - [MovieLens](https://grouplens.org/datasets/movielens/)
    - [The Movie Database](https://www.themoviedb.org/)
    """)

    st.caption(
        "This product uses the TMDB API but is "
        "not endorsed or certified by TMDB."
    )



# =====================================
# ALT BILGI
# =====================================

st.divider()

st.markdown(
    '<div style="text-align:center;color:#888888;">'
    'CINEFLIX © 2026 | Akademik Film Öneri Sistemi'
    '</div>',
    unsafe_allow_html=True
)

sol, orta, sag = st.columns([2, 1, 2])

with orta:

    if os.path.exists("assets/tmdb.png"):
        st.image("assets/tmdb.png", width=150)

    else:
        st.warning("TMDB logo dosyasi bulunamadi.")

st.markdown(
    """
    <p style="text-align:center;color:#888888;font-size:12px;">
    This product uses the TMDB API but is
    not endorsed or certified by TMDB.
    </p>
    """,
    unsafe_allow_html=True
)

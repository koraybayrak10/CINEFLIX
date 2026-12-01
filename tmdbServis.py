
import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("TMDB_API_KEY")

BASE_URL = "https://api.themoviedb.org/3"
IMAGE_URL = "https://image.tmdb.org/t/p/w500"
BACKDROP_URL = "https://image.tmdb.org/t/p/w1280"


@st.cache_data(ttl=3600, show_spinner=False)
def filmBilgisiGetir(tmdbID):

    if not API_KEY or tmdbID is None:
        return {}

    try:
        cevap = requests.get(
            f"{BASE_URL}/movie/{int(tmdbID)}",
            params={
                "api_key": API_KEY,
                "language": "tr-TR"
            },
            timeout=5
        )

        if cevap.status_code != 200:
            return {}

        film = cevap.json()

        return {
            "baslik": film.get("title"),
            "aciklama": film.get("overview"),
            "puan": film.get("vote_average", 0),
            "tarih": film.get("release_date"),
            "sure": film.get("runtime"),
            "afis": (
                IMAGE_URL + film["poster_path"]
                if film.get("poster_path")
                else None
            ),
            "arkaPlan": (
                BACKDROP_URL + film["backdrop_path"]
                if film.get("backdrop_path")
                else None
            )
        }

    except (requests.exceptions.RequestException,
            ValueError, TypeError):
        return {}

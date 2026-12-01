
import requests
import os
from dotenv import load_dotenv

# .env dosyasini oku
load_dotenv()

# API anahtarini al
apiKey = os.getenv("TMDB_API_KEY")

if not apiKey:
    print("API anahtari bulunamadi!")
    raise SystemExit

# Interstellar filminin TMDB ID numarasi
tmdbID = 157336

# API adresi
url = f"https://api.themoviedb.org/3/movie/{tmdbID}"

parametreler = {
    "api_key": apiKey,
    "language": "tr-TR"
}

try:
    cevap = requests.get(
        url,
        params=parametreler,
        timeout=10
    )

    if cevap.status_code == 200:

        film = cevap.json()

        print("API baglantisi basarili!")
        print("\nFilm adi:", film["title"])
        print("Orijinal adi:", film["original_title"])
        print("Vizyon tarihi:", film["release_date"])
        print("TMDB puani:", film["vote_average"])
        print("\nFilm aciklamasi:", film["overview"])

        afisYolu = film.get("poster_path")

        if afisYolu:
            afisURL = (
                "https://image.tmdb.org/t/p/w500"
                + afisYolu
            )

            print("\nFilm afisi:", afisURL)

    else:
        print("API baglanti hatasi!")
        print("Hata kodu:", cevap.status_code)

except requests.exceptions.RequestException:
    print("Internet veya API baglanti sorunu!")

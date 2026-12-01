
turSozlugu = {
    "Action": "Aksiyon",
    "Adventure": "Macera",
    "Animation": "Animasyon",
    "Children": "Çocuk",
    "Comedy": "Komedi",
    "Crime": "Suç",
    "Documentary": "Belgesel",
    "Drama": "Dram",
    "Fantasy": "Fantastik",
    "Film-Noir": "Kara Film",
    "Horror": "Korku",
    "IMAX": "IMAX",
    "Musical": "Müzikal",
    "Mystery": "Gizem",
    "Romance": "Romantik",
    "Sci-Fi": "Bilim Kurgu",
    "Thriller": "Gerilim",
    "War": "Savaş",
    "Western": "Vahşi Batı",
    "(no genres listed)": "Belirtilmemiş"
}


def turleriCevir(turler):

    return " · ".join(
        turSozlugu.get(tur, tur)
        for tur in turler.split("|")
    )

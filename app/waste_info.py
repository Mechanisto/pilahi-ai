from __future__ import annotations

WASTE_INFO: dict[str, dict] = {
    "Food Organics": {
        "label_id": "Sisa Makanan",
        "bin_category": "Organik",
        "bin_color": "Hijau",
        "bin_hex": "#16A34A",
        "bin_bg": "#DCFCE7",
        "disposal_tips": [
            "Pisahkan dari plastik, stirofoam, atau tusuk sate sebelum dibuang.",
            "Tiriskan sisa cairan agar tempat sampah tidak cepat berbau.",
            "Dapat diolah menjadi kompos, eco-enzyme, atau pakan maggot BSF.",
        ],
    },
    "Vegetation": {
        "label_id": "Daun & Tanaman",
        "bin_category": "Organik",
        "bin_color": "Hijau",
        "bin_hex": "#16A34A",
        "bin_bg": "#DCFCE7",
        "disposal_tips": [
            "Kumpulkan daun kering, ranting kecil, dan rumput di wadah organik.",
            "Cacah ranting besar agar lebih cepat terurai saat pengomposan.",
            "Campurkan dengan sisa makanan untuk menjaga rasio karbon-nitrogen kompos.",
        ],
    },
    "Cardboard": {
        "label_id": "Kardus",
        "bin_category": "Anorganik / Daur Ulang",
        "bin_color": "Biru / Kuning",
        "bin_hex": "#2563EB",
        "bin_bg": "#DBEAFE",
        "disposal_tips": [
            "Lepaskan lakban, selotip, dan stiker plastik sebelum didaur ulang.",
            "Lipat rata kardus agar hemat ruang penyimpanan dan pengangkutan.",
            "Pastikan kardus kering dan bebas minyak; jika berminyak, masukkan ke residu.",
        ],
    },
    "Paper": {
        "label_id": "Kertas",
        "bin_category": "Anorganik / Daur Ulang",
        "bin_color": "Biru / Kuning",
        "bin_hex": "#2563EB",
        "bin_bg": "#DBEAFE",
        "disposal_tips": [
            "Pisahkan dari klip logam, staples besar, dan laminasi plastik.",
            "Jaga tetap kering agar serat kertas masih layak didaur ulang.",
            "Kertas tisu bekas atau kertas berlapis minyak sebaiknya dibuang ke residu.",
        ],
    },
    "Plastic": {
        "label_id": "Plastik",
        "bin_category": "Anorganik / Daur Ulang",
        "bin_color": "Kuning",
        "bin_hex": "#CA8A04",
        "bin_bg": "#FEF9C3",
        "disposal_tips": [
            "Kosongkan, bilas singkat, dan keringkan botol atau wadah plastik.",
            "Remukkan botol plastik untuk menghemat ruang di tempat sampah daur ulang.",
            "Serahkan plastik bersih ke bank sampah atau fasilitas daur ulang terdekat.",
        ],
    },
    "Glass": {
        "label_id": "Kaca",
        "bin_category": "Anorganik / Daur Ulang",
        "bin_color": "Kuning / Biru",
        "bin_hex": "#0284C7",
        "bin_bg": "#E0F2FE",
        "disposal_tips": [
            "Bilas botol atau stoples kaca dari sisa makanan dan minuman.",
            "Jika pecah, bungkus rapat dengan kardus/koran tebal dan beri label bahaya.",
            "Pisahkan kaca dari keramik atau lampu bohlam karena titik leburnya berbeda.",
        ],
    },
    "Metal": {
        "label_id": "Logam",
        "bin_category": "Anorganik / Daur Ulang",
        "bin_color": "Kuning",
        "bin_hex": "#D97706",
        "bin_bg": "#FEF3C7",
        "disposal_tips": [
            "Bilas kaleng makanan/minuman dan pipihkan jika memungkinkan.",
            "Hati-hati dengan tepi kaleng tajam; tutup atau tekuk ke dalam bila aman.",
            "Kaleng aerosol bekas harus benar-benar kosong dan tidak boleh ditusuk.",
        ],
    },
    "Textile Trash": {
        "label_id": "Tekstil",
        "bin_category": "Residu / Khusus",
        "bin_color": "Abu-abu / Merah",
        "bin_hex": "#64748B",
        "bin_bg": "#F1F5F9",
        "disposal_tips": [
            "Jika masih layak pakai, prioritaskan untuk didonasikan atau dijual kembali.",
            "Kain rusak dapat dialihfungsikan menjadi lap rumah tangga atau isi bantal.",
            "Jika kotor/terkontaminasi, masukkan ke wadah sampah residu atau drop-box tekstil.",
        ],
    },
    "Miscellaneous Trash": {
        "label_id": "Sampah Campuran / Residu",
        "bin_category": "Residu / Khusus",
        "bin_color": "Abu-abu / Merah",
        "bin_hex": "#DC2626",
        "bin_bg": "#FEE2E2",
        "disposal_tips": [
            "Pastikan tidak ada material bernilai daur ulang (botol, kaleng, kardus bersih) yang tercampur.",
            "Periksa apakah terdapat baterai/elektronik/B3 yang memerlukan penanganan khusus.",
            "Tutup rapat kantong residu sebelum dibuang ke TPA agar tidak mencemari lingkungan.",
        ],
    },
}

DEFAULT_CLASSES = list(WASTE_INFO.keys())

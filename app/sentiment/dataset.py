"""Korpus latih sintetis (lintas-tenant F&B), pemuat data nyata, dan suite evaluasi."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np

# ---------- Bank frasa lintas-tenant F&B ----------
POS_PHRASES: list[str] = [
    '{i} enak banget',
    '{i} enak, bumbunya meresap',
    'rasa {i} mantap, pas di lidah',
    '{i} gurih dan nggak bikin eneg',
    '{i} juara sih',
    'suka banget sama {i}',
    'bumbu {i} pas, nggak kemanisan',
    '{i} nggak ngecewain',
    'rasanya otentik kayak masakan rumah',
    '{i} mantul',
    'pedasnya pas',
    '{i} segar dan wangi',
    '{i} lezat, bakal pesan lagi',
    '{i} bikin nambah terus',
    'rasa {i} konsisten enak',
    '{i} matang sempurna',
    '{i} dimasak dengan pas',
    '{i} lembut dan matang merata',
    '{i} lebih enak dari dugaan saya',
    'porsinya banyak dan kenyang banget',
    'porsinya pas buat kenyang',
    'porsinya royal untuk harga segitu',
    'pesanan datang cepat',
    'nggak pakai lama, langsung diantar',
    'disajikan cepat banget',
    'waktu tunggunya singkat',
    'nggak sampai {m} menit sudah datang',
    'datang masih panas dan hangat',
    'minumannya dingin dan seger',
    'pelayanannya ramah',
    'stafnya sigap dan sopan',
    'kasirnya ramah dan teliti',
    'pelayannya helpful dan cekatan',
    'harganya masuk akal dan terjangkau',
    'worth it untuk harga segini',
    'tempatnya bersih dan nyaman',
    'suasananya adem dan rapi',
    'pesan lewat QR di meja gampang banget',
    'bayar QRIS-nya lancar dan praktis',
    'mantap sekali rasanya',
    'saya sangat puas',
    'sangat recommended',
    'pasti datang lagi',
    # Variasi multi-tenant (coffee shop, bakery, ramen, dessert)
    'espressonya bold dan pahitnya pas banget',
    'kopi susunya creamy dan nggak terlalu manis',
    'latte art-nya rapi, rasa kopinya balance',
    'croissant-nya flaky dan wangi butter',
    'rotinya lembut banget, baru keluar oven',
    'kuah ramennya gurih dan kental, enak banget',
    'matcha-nya otentik, pahit manisnya pas',
    'dessert-nya segar, asam manisnya seimbang',
    'nggak mengecewakan sama sekali, malah enak banget',
    'tidak ada yang kurang, semuanya pas',
    'pelayanannya tidak lambat, malah cepat banget',
    'rasanya nggak hambar, bumbunya terasa',
    'tidak mahal untuk kualitas sebagus ini',
    'nggak nyesel datang ke sini',
    '10/10 bakal balik lagi 👍',
    '5/5 mantap banget 😍',
]

NEG_PHRASES: list[str] = [
    '{i} hambar',
    '{i} kurang bumbu, rasanya datar',
    '{i} keasinan',
    '{i} terlalu manis buat saya',
    'rasa {i} biasa aja, nggak sesuai ekspektasi',
    '{i} agak amis',
    '{i} kurang matang',
    '{i} agak gosong dan pahit',
    'bumbu {i} nggak meresap',
    '{i} berminyak banget',
    'rasa {i} aneh, nggak cocok di lidah',
    '{i} nggak enak sama sekali',
    '{i} rasanya jauh dari harapan',
    '{i} cuma enak di awal, habis itu eneg',
    '{i} agak alot dan keras',
    'porsinya kecil banget',
    'porsinya pelit, lauknya sedikit',
    'porsinya nggak sebanding sama harga',
    'nunggu {m} menit baru datang',
    'lama banget, sampai {m} menit',
    'pesanan datangnya lambat banget',
    'sudah nunggu hampir {m} menit belum juga keluar',
    'waktu tunggunya kelamaan, sekitar {m} menit',
    'makanannya sudah dingin pas datang',
    'kuahnya kurang panas dan dingin',
    'pelayanannya kurang ramah',
    'stafnya cuek dan judes',
    'pelayanan kurang sigap',
    'pas bertanya malah dicuekin',
    'pesanan sempat salah bawa',
    'harganya kemahalan dan overpriced',
    'nggak worth it sama harganya',
    'meja masih kotor waktu kami duduk',
    'tempatnya panas dan pengap',
    'peralatan makannya kurang bersih, jijik',
    'rasanya tidak enak',
    'pelayanan lambat dan tidak ramah',
    'saya sangat kecewa',
    'makanan dingin dan hambar',
    'tidak akan datang lagi, kapok',
    'sangat tidak recommended, zonk',
    # Variasi multi-tenant & negasi berjarak
    'kopinya encer banget, nggak ada rasa kopinya',
    'rotinya keras dan terasa sudah nggak segar',
    'kuah ramennya hambar dan dingin pas sampai',
    'matcha-nya bau apek dan kemanisan parah',
    'tidak terlalu enak menurut saya',
    'nggak begitu ramah pelayannya',
    'kurang begitu segar bahannya',
    'bukan makanan yang enak, jauh dari ekspektasi',
    'nggak ada yang istimewa, mengecewakan',
    'sudah bayar lewat QRIS tapi pesanan belum diproses',
    'scan QR error terus dan pesanan nggak masuk',
    'kemasannya asal-asalan, kuah tumpah saat dibungkus',
    'dipanggil berkali-kali pelayannya nggak ada yang datang',
    'minuman datang paling telat dan esnya sudah mencair',
    '1/5 kecewa berat 😡',
    '0/10 kapok nggak balik lagi 👎',
]

ITEMS: list[str] = [
    'makanannya',
    'nasi gorengnya',
    'ayamnya',
    'minumannya',
    'menunya',
    'sotonya',
    'ikannya',
    'kopinya',
    'ramennya',
    'rotinya',
    'es tehnya',
    'baksonya',
]

# ---------- 100 test set baseline (dari evaluasi_sentimen_banyu_bening_v2.ipynb) ----------
BASELINE_TEST_SET: list[tuple[str, int, str]] = [
    # 40 positif normal
    *[
        (t, 1, 'n')
        for t in [
            'Ayam bakarnya empuk banget, bumbunya sampai ke dalam. Puas deh',
            'Tempatnya adem, makanan datang cepat, kami sekeluarga senang',
            'Es jeruknya segar, nasi gorengnya wangi. Recommended buat makan siang',
            'Pelayan ramah banget, dikasih tambahan sambal tanpa diminta',
            'Harga segini dapat porsi sebanyak ini, murah menurut saya',
            'Gurame goreng crispy luar dalam, sambalnya juara',
            'Sumpah enak, bakal balik lagi minggu depan',
            'Makanan sampai masih panas dan rasanya konsisten enak',
            'Soto-nya gurih, kuahnya bening tapi kaya rasa. Mantap',
            'Dari awal datang disambut ramah, pesanan cepat selesai',
            'Pesan lewat barcode gampang, nggak perlu antre. Praktis banget',
            'Nila bakarnya matang merata dan wangi, nggak amis sama sekali',
            'Kenyang dan puas, suasananya nyaman buat ngobrol lama',
            'Mie gorengnya mantap, pedasnya pas, porsi lumayan besar',
            'Overall pengalaman makan di sini menyenangkan',
            'Jusnya seger, nggak terlalu manis. Cocok banget',
            'Kwetiaunya juara, sayurnya masih renyah',
            'Top lah pokoknya, nggak ada yang bikin kecewa',
            'Tempat bersih, toiletnya juga terawat. Nilai plus',
            'Sapo tahunya enak banget, hangat dan gurih',
            'Lele gorengnya kriuk, nggak bau tanah. Suka',
            'Paket keluarganya worth it, semua kenyang',
            'Staf cekatan, meja langsung dibersihkan setelah kami selesai',
            'Bumbu rawonnya pekat dan sedap, pasti pesan lagi',
            'Datang rame-rame, semua pesanan keluar barengan dan enak',
            'Es teh jumbonya mantul, pas buat siang panas',
            'Pas dibungkus, kemasannya rapi dan kuah nggak tumpah',
            'Murah meriah tapi rasanya nggak murahan',
            'Pesanan lengkap, rasanya oke, pelayanan memuaskan',
            'Salah satu tempat makan favorit saya di sini, konsisten tiap datang',
            'Saya suka sambal matahnya, pedas segar',
            'Makan malam yang menyenangkan, terima kasih ya',
            'Enak, enak, enak! Nambah nasi dua kali',
            'Cepat dan enak, nggak pakai nunggu lama',
            'Ikan bakar di sini the best, wangi arang',
            'Bagus banget pelayanannya, sopan dan sigap',
            'Nasi gorengnya medok, telurnya pas matang',
            'Menu banyak pilihan dan semuanya terjamin enak',
            'Rasanya otentik, mirip masakan ibu di rumah',
            'Pokoknya puas dari awal sampai bayar',
        ]
    ],
    # 40 negatif normal
    *[
        (t, 0, 'n')
        for t in [
            'Nunggu hampir satu jam, makanan baru keluar. Kecewa berat',
            'Nasinya dingin dan ayamnya alot, rasanya mengecewakan',
            'Pelayannya cuek, ditanya malah diam saja',
            'Porsi kecil banget buat harga segitu, nggak worth it',
            'Ikannya amis dan bumbunya hambar, nggak akan pesan lagi',
            'Pesanan saya salah dan nggak ada yang minta maaf',
            'Meja kotor, banyak lalat, bikin nggak selera makan',
            'Sudah bayar lewat QRIS tapi pesanan tak kunjung diproses',
            'Sup-nya keasinan parah, nggak bisa dimakan',
            'Lama banget, teman sampai selesai makan baru punyaku datang',
            'Mie gorengnya berminyak dan hambar, zonk',
            'Minuman datang paling akhir dan esnya sudah cair semua',
            'Harga mahal tapi rasa biasa saja, sayang uangnya',
            'Ayam goreng terlalu kering, rasanya aneh',
            'Kapok, nggak balik lagi',
            'Tempatnya pengap dan panas, makanan juga lama',
            'Kuah tumpah ke mana-mana pas dibungkus, kemasan asal-asalan',
            'Dipanggil berkali-kali nggak ada yang datang',
            'Rasanya jauh dari ekspektasi, sangat mengecewakan',
            'Nasi goreng gosong di bagian bawah, pahit',
            'Staf judes, bikin nggak nyaman',
            'Aplikasi pemesanan error terus, akhirnya harus ke kasir',
            'Pesan dari tadi belum juga datang, parah',
            'Lele gorengnya bau tanah, nyesel pesan',
            'Porsinya pelit, lauk cuma sepotong kecil',
            'Bumbu kurang, rasa datar banget',
            'Sudah antre lama, ternyata menu yang dipesan habis, nggak dikabari',
            'Makanan sampai udah dingin, nggak enak lagi',
            'Pengalaman terburuk, nggak recommended sama sekali',
            'Sambalnya pedas kebangetan sampai perut sakit',
            'Piring dan sendok masih kotor, jijik',
            'Overpriced, rasa nggak sebanding',
            'Nunggu 45 menit untuk sepiring nasi? nggak masuk akal',
            'Es tehnya cuma manis gula, nggak ada rasa tehnya',
            'Kecewa, ayamnya masih berdarah di tengah',
            'Kasirnya ketus dan salah hitung',
            'Salah banget pilih makan di sini',
            'Rasa tidak karuan, bikin eneg',
            'Sayurnya layu dan nggak segar',
            'Lambat banget, bikin kesel',
        ]
    ],
    # 10 positif sulit (negasi/kontras)
    *[
        (t, 1, 'h')
        for t in [
            'Nggak mengecewakan sama sekali, malah di luar dugaan enak',
            'Tidak ada yang kurang, semuanya pas',
            'Nggak nyesel datang ke sini',
            'Pelayanannya tidak lambat, malah cepat',
            'Rasanya nggak hambar, bumbunya terasa',
            'Tidak mahal untuk kualitas segini',
            'Dikira bakal lama, ternyata cepat banget',
            'Awalnya ragu, tapi ternyata enak banget',
            'Memang agak ramai, tapi tetap dilayani dengan baik dan makanannya enak',
            'Porsi nggak kecil, cukup bikin kenyang',
        ]
    ],
    # 10 negatif sulit (negasi/kontras)
    *[
        (t, 0, 'h')
        for t in [
            'Enak sih, tapi nunggunya lama banget sampai nggak sabar, nggak akan balik',
            'Tempatnya bagus, sayang makanannya hambar dan mahal',
            'Ayamnya enak tapi pelayanannya parah, males datang lagi',
            'Bukan makanan yang enak, jauh dari kata layak',
            'Nggak ada yang istimewa, rasanya mengecewakan',
            'Katanya recommended, ternyata biasa dan kemahalan',
            'Lumayan cepat, tapi rasanya nggak enak sama sekali',
            'Tidak puas, tidak akan kembali',
            'Suasana oke, tapi minumannya nggak segar dan nasinya dingin, kecewa',
            'Awalnya senang sama tempatnya, akhirnya kecewa sama rasanya',
        ]
    ],
]

# ---------- Adversarial & Multi-Tenant Test Suite ----------
ADVERSARIAL_TEST_SET: list[tuple[str, int, str]] = [
    # Typo, slang, tanpa spasi
    ('enaaaak bgtt sih ini, rekomen poll 👍', 1, 'typo_slang'),
    ('ramahbgt pelayannya, cepet lg keluarnya', 1, 'typo_slang'),
    ('makanannya gacor, worthit parah 10/10', 1, 'typo_slang'),
    ('galama nunggunya, rasa mantull', 1, 'typo_slang'),
    ('ganyesel kesini, tempatnya nyamannn', 1, 'typo_slang'),
    ('gaenak bgt, hambar dan dinginnn', 0, 'typo_slang'),
    ('lamabgt nunggunya, udah keburu laper 😡', 0, 'typo_slang'),
    ('gk ramah sm skali, kapok 1/5', 0, 'typo_slang'),
    ('gapuas, porsi dikit tp mahall bgt', 0, 'typo_slang'),
    ('zonk parahhh, skip deh jgn kesini 👎', 0, 'typo_slang'),
    # Negasi berjarak & batas klausa kontras
    ('nggak lama, tapi makanannya sudah dingin dan hambar', 0, 'neg_clause'),
    ('tidak mahal, tapi pelayannya judes dan lama banget', 0, 'neg_clause'),
    ('tidak terlalu enak menurut saya, kurang bumbu', 0, 'neg_clause'),
    ('nggak begitu ramah kasirnya, bikin nggak nyaman', 0, 'neg_clause'),
    ('bukan tidak cepat, cuma rasanya aneh dan berminyak', 0, 'neg_clause'),
    ('nggak mengecewakan sama sekali', 1, 'neg_clause'),
    ('tidak ada yang mengecewakan, semua cepat dan segar', 1, 'neg_clause'),
    ('nggak terlalu mahal, rasanya enak dan porsinya pas', 1, 'neg_clause'),
    ('tidak begitu ramai, pelayanan cepat dan nyaman', 1, 'neg_clause'),
    ('nggak pernah gagal, selalu konsisten enak', 1, 'neg_clause'),
    # Multi-tenant F&B (coffee shop, bakery, ramen, dessert)
    ('espressonya bold, pahitnya pas dan wangi banget', 1, 'multi_tenant'),
    ('croissant-nya flaky dan hangat, suka banget', 1, 'multi_tenant'),
    ('kopi susunya creamy, nggak kemanisan, top!', 1, 'multi_tenant'),
    ('ramen kuahnya gurih medok, dagingnya empuk', 1, 'multi_tenant'),
    ('lemon tea-nya asam manis segar, pas buat siang', 1, 'multi_tenant'),
    ('kopinya encer dan hambar, kemahalan untuk gelas segini', 0, 'multi_tenant'),
    ('rotinya keras banget kayak stok kemarin, kecewa', 0, 'multi_tenant'),
    ('ramen datang sudah dingin dan mienya lembek, parah', 0, 'multi_tenant'),
    ('matcha-nya terlalu manis kayak sirup, eneg', 0, 'multi_tenant'),
    ('es krimnya sudah cair pas diantar, pelayanannya lambat', 0, 'multi_tenant'),
]

AMBIGUOUS_NEUTRAL_SAMPLES: list[str] = [
    'standar aja',
    'biasa saja seperti warung pada umumnya',
    'pesan 2 menu lewat QR di meja 4',
    'makan siang bareng teman kantor',
    'lumayan lah buat ganjal perut',
    'nggak buruk, nggak spesial',
]

EXTREME_EDGE_INPUTS: list[str] = [
    'oke',
    'zonk',
    '.',
    '???',
    '12345',
    '👍',
    '😡',
    'enak ' * 350,
    'halo\n\t   dunia',
]


def _inject_noise(text: str, rng: random.Random) -> str:
    s = text
    replacements = [
        ('nggak ', 'gk '),
        ('tidak ', 'tdk '),
        ('banget', 'bgt'),
        ('tapi ', 'tp '),
        ('yang ', 'yg '),
        ('sudah ', 'udh '),
        ('nggak enak', 'gaenak'),
        ('lama banget', 'lamabgt'),
        ('enak banget', 'enakbgt'),
    ]
    if rng.random() < 0.35:
        old, new = rng.choice(replacements)
        s = s.replace(old, new)
    if rng.random() < 0.25:
        s = s.replace('enak', 'enaaak').replace('lama', 'lamaaa').replace('parah', 'parahhh')
    return s


def generate_synthetic_corpus(n: int = 5000, *, seed: int = 42) -> tuple[list[str], np.ndarray]:
    rng = random.Random(seed)
    texts: list[str] = []
    labels: list[int] = []

    def fill(template: str) -> str:
        return template.format(i=rng.choice(ITEMS), m=rng.choice([10, 15, 20, 30, 40, 45, 60]))

    for _ in range(n):
        is_pos = rng.random() < 0.5
        primary_bank = POS_PHRASES if is_pos else NEG_PHRASES
        opposite_bank = NEG_PHRASES if is_pos else POS_PHRASES
        main = fill(rng.choice(primary_bank))
        mode = rng.random()
        if mode < 0.50:
            text = main
        elif mode < 0.78:
            text = main + rng.choice([', ', ', dan ', '. ']) + fill(rng.choice(primary_bank))
        else:
            # Kontras: sentimen keseluruhan mengikuti klausa akhir.
            conn = rng.choice([', tapi ', '. Tapi ', ', cuma '])
            text = fill(rng.choice(opposite_bank)) + conn + main

        if rng.random() < 0.25:
            text = _inject_noise(text, rng)
        if rng.random() < 0.5:
            text = text.lower()
        texts.append(text)
        labels.append(1 if is_pos else 0)

    return texts, np.asarray(labels, dtype=int)


def load_real_dataset(path: Path) -> tuple[list[str], np.ndarray]:
    """Memuat ulasan nyata berlabel dari CSV atau JSONL.

    Mendukung kolom `sentiment`/`label` (`positive`/`negative`) atau `rating` (1-2=0, 4-5=1).
    """
    texts: list[str] = []
    labels: list[int] = []

    if path.suffix.lower() == '.jsonl':
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    else:
        with path.open('r', encoding='utf-8', newline='') as handle:
            rows = list(csv.DictReader(handle))

    for row in rows:
        text = str(row.get('comment') or row.get('text') or '').strip()
        if not text:
            continue
        raw_label = (
            str(row.get('manual_sentiment') or row.get('sentiment') or row.get('label') or '')
            .strip()
            .lower()
        )
        if raw_label in {'positive', 'positif', '1'}:
            texts.append(text)
            labels.append(1)
            continue
        if raw_label in {'negative', 'negatif', '0'}:
            texts.append(text)
            labels.append(0)
            continue
        raw_rating = row.get('rating')
        if raw_rating is not None and str(raw_rating).strip():
            rating = int(float(str(raw_rating).strip()))
            if rating >= 4:
                texts.append(text)
                labels.append(1)
            elif rating <= 2:
                texts.append(text)
                labels.append(0)

    return texts, np.asarray(labels, dtype=int)

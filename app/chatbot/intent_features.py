"""Fitur dan pipeline model intent.

Fungsi yang dirujuk `FunctionTransformer` harus tinggal di modul yang bisa diimpor ini
(bukan `__main__`) agar artefak joblib bisa dimuat layanan. Masukan model adalah daftar
pasangan (balasan asisten sebelumnya, pesan pelanggan) yang nama menunya sudah disamarkan
dengan `MenuMasker` dari katalog tenant, supaya model mempelajari pola kalimat dan bukan
nama menu satu restoran.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer

from app.chatbot.intent import MENU_DROP_WORDS

# Naikkan bila penyamaran atau fitur berubah: artefak lama ditolak saat dimuat.
FEATURE_SCHEMA_VERSION = '2'
MENU_TOKEN = 'menu_x'
Pair = tuple[str, str]

_REPEAT = re.compile(r'(.)\1{2,}')


def normalize(text: str) -> str:
    """Huruf kecil, huruf berulang dipangkas ("lamaaa" -> "lamaa"), spasi dirapikan."""
    return ' '.join(_REPEAT.sub(r'\1\1', (text or '').lower()).split())


def _name_variants(name: str) -> set[str]:
    full = normalize(name)
    short = ' '.join(word for word in full.split() if word not in MENU_DROP_WORDS)
    variants = {full, short} - {''}
    # Pelanggan sering memotong nama panjang ("soto ayam" untuk Soto Ayam Kampung).
    words = short.split()
    if len(words) >= 3:
        variants.add(' '.join(words[:2]))
    for variant in list(variants):
        variants.add(
            variant.replace('nasi goreng', 'nasgor')
            .replace('juice', 'jus')
            .replace('gado-gado', 'gado gado')
        )
    return variants


class MenuMasker:
    """Mengganti nama menu tenant di teks dengan `menu_x` (nama terpanjang dicocokkan dulu)."""

    def __init__(self, menu_names: Iterable[str]):
        variants = sorted({v for name in menu_names for v in _name_variants(name)}, key=len)
        alternatives = '|'.join(re.escape(v) for v in reversed(variants))
        self._pattern = (
            re.compile(rf'(?<![a-z0-9])({alternatives})(?![a-z0-9])') if variants else None
        )

    def __call__(self, text: str) -> str:
        text = normalize(text)
        return self._pattern.sub(MENU_TOKEN, text) if self._pattern else text

    def pairs(self, pairs: Sequence[Pair]) -> list[Pair]:
        return [(self(previous), self(message)) for previous, message in pairs]


def message_column(pairs: Sequence[Pair]) -> list[str]:
    return [normalize(message) for _, message in pairs]


def context_column(pairs: Sequence[Pair]) -> list[str]:
    # Kosong diberi token agar "pesan pertama" juga menjadi sinyal.
    return [normalize(previous) or 'konteks_kosong' for previous, _ in pairs]


def build_intent_pipeline(*, c: float = 10.0) -> Pipeline:
    """TF-IDF kata + karakter atas pesan, TF-IDF kata atas balasan sebelumnya, lalu LR.

    Tanpa kalibrasi tambahan: pada validasi per templat, ECE LR sudah sekitar 0,03,
    sedangkan kalibrasi sigmoid/isotonik tidak memperbaikinya (laporan Fase M).
    """
    features = make_union(
        make_pipeline(
            FunctionTransformer(message_column),
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        ),
        make_pipeline(
            FunctionTransformer(message_column),
            TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        ),
        make_pipeline(
            FunctionTransformer(context_column),
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=3000),
        ),
    )
    classifier = LogisticRegression(C=c, max_iter=3000, class_weight='balanced')
    return make_pipeline(features, classifier)

"""Ekstraksi fitur dan pipeline M6 Hardened untuk analisis sentimen ulasan F&B.

Penting: seluruh fungsi yang direferensikan oleh `FunctionTransformer` wajib hidup
di modul terimport ini (bukan di `__main__`) agar `joblib.load` deterministik.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer

FEATURE_SCHEMA_VERSION = '1'

# Kamus normalisasi singkatan & slang umum Indonesia (domain F&B).
SLANG_MAP: dict[str, str] = {
    'gk': 'nggak',
    'ga': 'nggak',
    'gak': 'nggak',
    'ngga': 'nggak',
    'enggak': 'nggak',
    'tdk': 'tidak',
    'tak': 'tidak',
    'bkn': 'bukan',
    'bgt': 'banget',
    'bgtt': 'banget',
    'tp': 'tapi',
    'tpi': 'tapi',
    'yg': 'yang',
    'udh': 'sudah',
    'sdh': 'sudah',
    'udah': 'sudah',
    'blm': 'belum',
    'blom': 'belum',
    'dr': 'dari',
    'sm': 'sama',
    'sma': 'sama',
    'dg': 'dengan',
    'dgn': 'dengan',
    'krn': 'karena',
    'karna': 'karena',
    'recs': 'recommended',
    'rekomen': 'recommended',
    'rekomended': 'recommended',
    'rekomend': 'recommended',
    'worthit': 'worth it',
    'gaenak': 'nggak enak',
    'gacocok': 'nggak cocok',
    'gapuas': 'nggak puas',
    'galama': 'nggak lama',
    'ganyesel': 'nggak nyesel',
    'gamahal': 'nggak mahal',
    'enakbgt': 'enak banget',
    'lamabgt': 'lama banget',
    'ramahbgt': 'ramah banget',
    'mantul': 'mantap',
    'gacor': 'mantap',
    'pol': 'banget',
    'poll': 'banget',
    'parahh': 'parah',
    'kecewaa': 'kecewa',
    'enaak': 'enak',
    'lamaa': 'lama',
    'mahall': 'mahal',
    'ramahh': 'ramah',
}

POS_EMOJIS = ('👍', '😍', '🥰', '❤️', '❤', '🔥', '😋', '👏', '👌', '😊', '😁', '⭐', '🌟', '💯')
NEG_EMOJIS = ('👎', '😡', '🤬', '🤮', '🤢', '😭', '😞', '😠', '💔', '😤', '😒')

# Leksikon sentimen universal F&B lintas-tenant.
# Kata rasa yang ambigu lintas kategori (mis. pahit, asam, pedas, manis) dan kata fungsi
# ambigu ("pas" = saat/ketika) sengaja dikeluarkan dari leksikon keras.
POSW: frozenset[str] = frozenset(
    (
        'enak mantap lezat gurih segar seger ramah puas bagus cepat cepet sigap '
        'nyaman bersih murah suka juara recommended worth terjangkau empuk wangi '
        'sedap top kenyang hangat anget renyah praktis memuaskan menyenangkan senang '
        'otentik konsisten nikmat cekatan sopan rapi helpful responsif favorit '
        'crispy kriuk flaky creamy medok mantul gacor tokposemoji'
    ).split()
)

NEGW: frozenset[str] = frozenset(
    (
        'hambar amis alot gosong keasinan kemanisan dingin lama lambat kotor mahal '
        'kecewa mengecewakan parah zonk kapok cuek judes ketus pelit berminyak '
        'eneg error salah jijik nyesel buruk terburuk kemahalan overpriced '
        'basi layu tumpah keras pengap kasar jelek ancur hancur payah '
        'skip apes berdarah mengecewain males kesel kelamaan kebangetan toknegemoji'
    ).split()
)

NEG_FLIP: frozenset[str] = frozenset({'nggak', 'tidak', 'bukan', 'kurang', 'belum', 'tanpa'})

# Kata penguat / peredam yang boleh berada di antara kata negasi dan kata sentimen
# (mis. "tidak terlalu enak", "nggak begitu ramah", "tidak sama sekali mengecewakan").
NEG_BRIDGES: frozenset[str] = frozenset(
    {'terlalu', 'begitu', 'seberapa', 'sama', 'sekali', 'ada', 'pernah', 'bisa', 'cukup'}
)

CONTRAST_BREAKS: frozenset[str] = frozenset(
    {'tapi', 'namun', 'cuma', 'tetapi', 'sayangnya', 'padahal', 'ternyata'}
)

_REPEAT_RE = re.compile(r'(.)\1{2,}')
_POS_SCORE_RE = re.compile(r'\b(?:10/10|9/10|8/10|5/5|4/5|bintang\s*5|5\s*bintang)\b')
_NEG_SCORE_RE = re.compile(r'\b(?:0/10|1/10|2/10|3/10|1/5|2/5|bintang\s*1|1\s*bintang)\b')
_TOKEN_WITH_PUNCT_RE = re.compile(r'[a-z]+|[.,!?;:\n]')


def normalize_text(text: str) -> str:
    """Normalisasi deterministik untuk teks ulasan Indonesia/campuran."""
    s = (text or '').lower().strip()
    if not s:
        return ''

    for emoji in POS_EMOJIS:
        if emoji in s:
            s = s.replace(emoji, ' tokposemoji ')
    for emoji in NEG_EMOJIS:
        if emoji in s:
            s = s.replace(emoji, ' toknegemoji ')

    s = _POS_SCORE_RE.sub(' tokposemoji ', s)
    s = _NEG_SCORE_RE.sub(' toknegemoji ', s)
    s = _REPEAT_RE.sub(r'\1\1', s)

    tokens = _TOKEN_WITH_PUNCT_RE.findall(s)
    out: list[str] = []
    for tok in tokens:
        if tok in {'.', ',', '!', '?', ';', ':', '\n'}:
            out.append(tok)
            continue
        mapped = SLANG_MAP.get(tok, tok)
        if ' ' in mapped:
            out.extend(mapped.split())
        else:
            out.append(mapped)
    return ' '.join(out)


def _split_clauses(normalized: str) -> list[tuple[list[str], bool]]:
    """Memecah teks menjadi klausa beserta penanda apakah klausa muncul setelah kontras."""
    clauses: list[tuple[list[str], bool]] = []
    current: list[str] = []
    after_contrast = False
    for tok in normalized.split():
        if tok in {'.', ',', '!', '?', ';', ':', '\n'}:
            if current:
                clauses.append((current, after_contrast))
                current = []
            continue
        if tok in CONTRAST_BREAKS:
            if current:
                clauses.append((current, after_contrast))
                current = []
            after_contrast = True
            continue
        current.append(tok)
    if current:
        clauses.append((current, after_contrast))
    return clauses


def lex(text: str, neg: bool = True) -> float:
    """Skor leksikon sadar batas klausa, lookback negasi 1-2 kata, dan bobot klausa kontras."""
    normalized = normalize_text(text)
    if not normalized:
        return 0.0

    score = 0.0
    for clause, after_contrast in _split_clauses(normalized):
        weight = 1.75 if after_contrast else 1.0
        for idx, word in enumerate(clause):
            polarity = 1.0 if word in POSW else -1.0 if word in NEGW else 0.0
            if polarity == 0.0:
                continue
            if neg:
                prev1 = clause[idx - 1] if idx >= 1 else ''
                prev2 = clause[idx - 2] if idx >= 2 else ''
                prev3 = clause[idx - 3] if idx >= 3 else ''
                if prev1 in NEG_FLIP:
                    polarity = -polarity
                elif prev2 in NEG_FLIP and prev1 in NEG_BRIDGES:
                    polarity = -polarity
                elif prev3 in NEG_FLIP and prev2 in NEG_BRIDGES and prev1 in NEG_BRIDGES:
                    polarity = -polarity
            score += polarity * weight
    return score


def negtag(text: str) -> str:
    """Menandai token ternegasi (`n_<kata>`) dan berhenti di batas tanda baca/kontras."""
    normalized = normalize_text(text)
    if not normalized:
        return ''

    out: list[str] = []
    flip = 0
    for tok in normalized.split():
        if tok in {'.', ',', '!', '?', ';', ':', '\n'}:
            flip = 0
            continue
        if tok in CONTRAST_BREAKS:
            flip = 0
            out.append(tok)
            continue
        if tok in NEG_FLIP:
            flip = 3
            out.append('NEG')
            continue
        out.append(f'n_{tok}' if flip > 0 else tok)
        if flip > 0:
            flip -= 1
    return ' '.join(out)


def negcol(texts: Sequence[str]) -> list[str]:
    return [negtag(t) for t in texts]


def normcol(texts: Sequence[str]) -> list[str]:
    return [normalize_text(t) for t in texts]


def lexfeat(texts: Sequence[str]) -> sp.csr_matrix:
    rows = [[lex(t, neg=True), lex(t, neg=False)] for t in texts]
    return sp.csr_matrix(np.asarray(rows, dtype=float) / 3.0)


def build_m6_pipeline(*, c: float = 2.0, calibrated: bool = False) -> Pipeline:
    """Membangun pipeline M6 Hardened: TF-IDF(negasi) + TF-IDF(char_wb) + leksikon."""
    features = make_union(
        make_pipeline(
            FunctionTransformer(negcol),
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        ),
        make_pipeline(
            FunctionTransformer(normcol),
            TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, sublinear_tf=True),
        ),
        FunctionTransformer(lexfeat),
    )
    base_clf = LogisticRegression(C=c, max_iter=2000, class_weight='balanced')
    clf = CalibratedClassifierCV(base_clf, cv=5, method='sigmoid') if calibrated else base_clf
    return make_pipeline(features, clf)

import io

import joblib

from app.chatbot.intent_features import MENU_TOKEN, MenuMasker, build_intent_pipeline, normalize


def test_normalize_trims_repeats_and_case():
    assert normalize('  Lamaaaa   BANGET ') == 'lamaa banget'


def test_masker_prefers_longest_name_and_short_variants():
    masker = MenuMasker(['Nasi Goreng Seafood', 'Nasi Goreng', 'Gurame Bakar Spesial BB'])
    assert masker('Nasi goreng seafood 2') == f'{MENU_TOKEN} 2'
    assert masker('nasgor 1 sama gurame bakar') == f'{MENU_TOKEN} 1 sama {MENU_TOKEN}'
    # Hanya kata utuh: "nasi gorengnya" tidak dipotong di tengah kata.
    assert masker('nasi gorengnya jadi 3') == 'nasi gorengnya jadi 3'


def test_masker_matches_first_two_words_of_long_names():
    masker = MenuMasker(['Soto Ayam Kampung', 'Es Teh'])
    assert masker('soto ayam 2') == f'{MENU_TOKEN} 2'
    assert masker('soto ayam kampung 1') == f'{MENU_TOKEN} 1'
    # Nama dua kata tidak dipotong menjadi satu kata.
    assert masker('es jeruk') == 'es jeruk'


def test_masker_without_menu_only_normalizes():
    assert MenuMasker([])('Halooo') == 'haloo'


def test_masker_pairs_mask_context_and_message():
    masker = MenuMasker(['Soto Ayam'])
    assert masker.pairs([('Soto Ayam mau berapa?', 'soto ayam 2')]) == [
        (f'{MENU_TOKEN} mau berapa?', f'{MENU_TOKEN} 2')
    ]


def test_pipeline_learns_context_and_survives_joblib_roundtrip():
    rows = [
        ('level pedasnya mau yang mana?', 'yang sedang', 'pemesanan'),
        ('level pedasnya mau yang mana?', 'sedang aja', 'pemesanan'),
        ('level pedasnya mau yang mana?', 'pedas ya', 'pemesanan'),
        ('', 'jam buka sampai kapan', 'info_resto'),
        ('', 'buka jam berapa', 'info_resto'),
        ('', 'tutup jam berapa', 'info_resto'),
        ('', 'pesanan saya lama banget', 'keluhan'),
        ('', 'kok lama banget sih', 'keluhan'),
        ('', 'lama banget belum datang', 'keluhan'),
    ]
    model = build_intent_pipeline(c=10.0)
    model.fit([(a, b) for a, b, _ in rows], [label for _, _, label in rows])
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)
    loaded = joblib.load(buffer)
    assert loaded.predict([('', 'buka sampai jam berapa')])[0] == 'info_resto'
    assert loaded.predict([('level pedasnya mau yang mana?', 'sedang')])[0] == 'pemesanan'

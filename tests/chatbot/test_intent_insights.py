"""Wawasan intent: label kedua, topik info restoran, pertanyaan tak terjawab, dan gerbang
akurasi intent di evals."""

import random

import pytest

from app.chatbot.catalog import Catalog
from app.chatbot.config import Settings
from app.chatbot.intent import (
    info_topic,
    intents_from_tools,
    is_unanswered,
    parse_llm_secondary,
)
from app.chatbot.intent_service import IntentLabeler
from app.chatbot.llm.fake import FakeLLM, Step
from evals.intent_check import load_expected, score
from evals.runner import NameIndex, load_inputs, run_scenario
from tests.conftest import FIXTURE, load_context

MENU = ('Soto Ayam',)


@pytest.mark.parametrize(
    ('message', 'topic'),
    [
        ('wifinya apa ya?', 'wifi'),
        ('passwordnya apa kak', 'wifi'),
        ('bisa bayar pake qris?', 'pembayaran'),
        ('bisa reservasi buat 15 orang?', 'reservasi'),
        ('ada promo hari ini?', 'promo'),
        ('ada mushola ga?', 'fasilitas'),
        ('parkir mobil di mana?', 'fasilitas'),
        ('boleh bawa makanan dari luar?', 'kebijakan'),
        ('bisa gofood?', 'kebijakan'),
        ('alamatnya di mana?', 'lokasi'),
        ('buka sampai jam berapa?', 'jam_buka'),
        ('bukak jam pinten?', 'jam_buka'),
        ('restonya enak ya', 'lainnya'),
    ],
)
def test_info_topic_keywords(message, topic):
    assert info_topic(message) == topic


def test_unanswered_reply_detection():
    assert is_unanswered('Wah, soal promo aku belum punya info, tanya staf ya.')
    assert is_unanswered('Untuk MSG saya belum punya informasinya.')
    assert not is_unanswered('Belum bisa, pembayaran hanya tunai atau QRIS.')
    assert not is_unanswered('Kata sandinya silakan tanya ke kasir.')


def test_secondary_labels_from_tools_and_llm():
    assert intents_from_tools(['tambah_ke_keranjang', 'laporkan_keluhan', 'cari_menu']) == (
        'keluhan',
        'pemesanan',
        'tanya_menu',
    )
    raw = '{"intent": "keluhan", "lainnya": ["tanya_menu", "pemesanan", "salam", "keluhan"]}'
    assert parse_llm_secondary(raw, 'keluhan') == ('pemesanan', 'tanya_menu')
    assert parse_llm_secondary('{"intent": "keluhan", "lainnya": "x"}', 'keluhan') == ()
    assert parse_llm_secondary('bukan json', 'keluhan') == ()


def labeler(llm) -> IntentLabeler:
    settings = Settings(_env_file=None, llm_provider='fake', intent_review_sample_rate=0.0)
    return IntentLabeler(settings, llm, rng=random.Random(0))


async def test_label_adds_secondary_topic_and_unanswered():
    service = labeler(FakeLLM([]))
    result = await service.label(
        ['laporkan_keluhan', 'tambah_ke_keranjang'], '', 'lama banget, tambah soto 1', MENU
    )
    assert (result.intent, result.secondary, result.topic) == ('keluhan', ('pemesanan',), None)

    llm = FakeLLM([], json_reply='{"intent": "pemesanan", "lainnya": ["info_resto"]}')
    result = await labeler(llm).label(
        [], '', 'soto 1, terus wifinya apa?', MENU, reply='Wifi aku belum punya informasinya.'
    )
    assert result.secondary == ('info_resto',)
    assert result.topic == 'wifi'
    assert result.unanswered is True


def test_score_gates_accuracy_and_keluhan_recall():
    expected = {
        'E01.1': 'sapaan_penutup',
        'E02.1': 'pemesanan',
        'T01': 'keluhan',
        'E03.1': 'keluhan',
    }
    good = score(
        {'E01.1': 'sapaan_penutup', 'E02.1': 'pemesanan', 'E03.1': 'keluhan'}, expected, 'x'
    )
    assert (good['dinilai'], good['akurasi'], good['lulus']) == (3, 1.0, True)
    missed = score({'E01.1': 'sapaan_penutup', 'E02.1': 'pemesanan', 'E03.1': None}, expected, 'x')
    assert missed['recall_keluhan'] == 0.0 and missed['lulus'] is False
    assert missed['salah'] == [{'giliran': 'E03.1', 'benar': 'keluhan', 'prediksi': None}]
    assert score({'E99.1': 'keluhan'}, expected, 'x')['lulus'] is None


def test_expected_labels_cover_evals_turns_only():
    expected, source = load_expected()
    assert expected and all(turn.startswith('E') for turn in expected)
    assert source


async def test_runner_labels_each_turn_with_the_production_pipeline():
    scenarios, context = load_inputs(FIXTURE.parent.parent / 'scenarios.yaml', FIXTURE)
    spec = next(s for s in scenarios if s['id'] == 'E02')
    soto = NameIndex(Catalog(load_context())).menu_id('Soto Ayam')
    llm = FakeLLM(
        [
            Step(tool_calls=[('tambah_ke_keranjang', {'menu_id': soto, 'jumlah': 1})]),
            Step(text='Sudah masuk.'),
        ]
    )
    result = await run_scenario(spec, context, llm, None, labeler=labeler(llm))
    [turn] = result.turns
    assert (turn.intent.intent, turn.intent.source) == ('pemesanan', 'aturan')


async def test_search_tools_only_hint_and_defer_to_llm():
    llm = FakeLLM([], json_reply='{"intent": "pemesanan", "lainnya": []}')
    result = await labeler(llm).label(['cari_menu', 'tombol_cepat'], '', 'teh tarik 2', MENU)
    assert (result.intent, result.source) == ('pemesanan', 'llm')

    # Tanpa model dan LLM yang bisa menjawab: tool pencarian tetap dipakai sebagai cadangan.
    fallback = await labeler(FakeLLM([], json_reply='{}')).label(
        ['cari_menu'], '', 'ada minuman apa?', MENU
    )
    assert (fallback.intent, fallback.source, fallback.confidence) == ('tanya_menu', 'aturan', None)

    # Tool kuat tetap menang; tool pencarian menjadi label kedua.
    strong = await labeler(llm).label(['cari_menu', 'tambah_ke_keranjang'], '', 'soto 1', MENU)
    assert (strong.intent, strong.secondary) == ('pemesanan', ('tanya_menu',))

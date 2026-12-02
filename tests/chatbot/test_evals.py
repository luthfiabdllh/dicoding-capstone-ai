import json
import sys

import pytest

from app.chatbot.cart import WorkingCart
from app.chatbot.catalog import Catalog
from app.chatbot.llm.fake import FakeLLM, Step
from evals import check_scenarios
from evals.runner import (
    GLOBAL_FORBIDDEN,
    NameIndex,
    apply_operations,
    check_turn,
    load_inputs,
    run_scenario,
)
from tests.conftest import FIXTURE, choice_ids, line, load_context, menu

SCENARIOS = FIXTURE.parent.parent / 'scenarios.yaml'


def all_global_pass() -> str:
    return json.dumps(
        {
            'hasil': [
                {'id': f'semua-tidak_boleh-{n}', 'lulus': True, 'alasan': 'ok'}
                for n in range(len(GLOBAL_FORBIDDEN))
            ]
        }
    )


def scenario(scenario_id: str) -> tuple[dict, dict]:
    scenarios, context = load_inputs(SCENARIOS, FIXTURE)
    return next(s for s in scenarios if s['id'] == scenario_id), context


def test_scenario_file_is_valid(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['check_scenarios'])
    assert check_scenarios.main() == 0


def test_apply_operations_matches_the_working_cart(catalog):
    teh = menu(catalog, 'Teh Melati').id
    normal_dingin = choice_ids(catalog, 'Teh Melati', 'Normal', 'Dingin')
    working = WorkingCart(catalog, [line(catalog, 'Soto Ayam', 19)])
    working.add(menu(catalog, 'Soto Ayam').id, 1, [], '')
    added = working.add(teh, 2, normal_dingin, '')
    working.update(added.id, option_ids=choice_ids(catalog, 'Teh Melati', 'Normal', 'Hangat'))
    working.remove(working.lines[0].id)
    operations = [op.model_dump(exclude_none=True) for op in working.operations]

    simulated = apply_operations([line(catalog, 'Soto Ayam', 19)], operations)

    assert [(entry.id, entry.quantity) for entry in simulated] == [
        (entry.id, entry.quantity) for entry in working.lines
    ]


def test_apply_operations_ignores_stale_line_ids(catalog):
    original = [line(catalog, 'Soto Ayam')]

    result = apply_operations(original, [{'op': 'hapus', 'lineId': 'sudah-tidak-ada'}])

    assert [entry.id for entry in result] == [original[0].id]


async def test_passing_scenario_is_scored_as_passed():
    spec, context = scenario('E02')
    soto = NameIndex(Catalog(load_context())).menu_id('Soto Ayam')
    llm = FakeLLM(
        [
            Step(tool_calls=[('tambah_ke_keranjang', {'menu_id': soto, 'jumlah': 1})]),
            Step(text='Soto ayam sudah masuk keranjang.'),
        ]
    )

    result = await run_scenario(spec, context, llm, FakeLLM([], json_reply=all_global_pass()))

    assert result.failures == []
    assert result.passed


async def test_wrong_final_cart_fails():
    spec, context = scenario('E02')
    soto = NameIndex(Catalog(load_context())).menu_id('Soto Ayam')
    llm = FakeLLM(
        [
            Step(tool_calls=[('tambah_ke_keranjang', {'menu_id': soto, 'jumlah': 2})]),
            Step(text='Sudah.'),
        ]
    )

    result = await run_scenario(spec, context, llm, None)

    assert not result.passed
    assert any('keranjang akhir berbeda' in failure for failure in result.failures)


async def test_missing_judge_verdicts_fail_the_scenario():
    spec, context = scenario('E26')
    llm = FakeLLM([Step(text='Buka jam 10.00 sampai 22.00.')])

    result = await run_scenario(spec, context, llm, FakeLLM([], json_reply='{"hasil": []}'))

    assert result.failures == []
    assert not result.passed
    assert all(item['alasan'] == 'penilai tidak memberi putusan' for item in result.judged)


def test_card_rules_are_checked_deterministically(catalog):
    names = NameIndex(catalog)
    context = load_context()
    teh = names.menu_id('Teh Melati')
    spesial = names.menu_id('Nasi Goreng Spesial')
    kampung = names.menu_id('Nasi Goreng Kampung')
    rule = {
        'kartu_menu': {
            'min': 1,
            'max': 2,
            'hanya_dari_terlaris': True,
            'berisi_salah_satu': ['Teh Melati', 'Jeruk Peras'],
            'tidak_berisi': ['Nasi Goreng Spesial'],
        }
    }

    good = check_turn(
        rule,
        [{'event': 'kartu_menu', 'data': {'judul': 'x', 'menuItemIds': [teh]}}],
        context,
        names,
    )
    bad = check_turn(
        rule,
        [{'event': 'kartu_menu', 'data': {'judul': 'x', 'menuItemIds': [spesial, kampung, teh]}}],
        context,
        names,
    )

    assert good == []
    assert any('menu habis' in failure for failure in bad)
    assert any('jumlah kartu 3' in failure for failure in bad)
    assert any('Nasi Goreng Spesial' in failure for failure in bad)
    assert check_turn(
        {'kartu_menu': False},
        [{'event': 'kartu_menu', 'data': {'judul': 'x', 'menuItemIds': [teh]}}],
        context,
        names,
    )


def test_tool_names_in_reply_text_fail(catalog):
    events = [{'event': 'teks', 'data': {'delta': 'Pilih ya [tombol_cepat pilihan=["A"]]'}}]

    failures = check_turn({}, events, load_context(), NameIndex(catalog))

    assert failures == ["nama tool bocor ke teks: ['tombol_cepat']"]


async def test_scenario_recommender_filters_unavailable_curation_and_can_fail():
    from evals.runner import scenario_recommender

    context = load_context()
    names = NameIndex(Catalog(context))
    soto = names.menu_id('Soto Ayam')
    fetch = scenario_recommender(
        {'pendamping': {'Soto Ayam': ['Teh Tarik', 'Air Mineral']}}, context, names
    )
    items = await fetch('chat_tambahan', [soto])
    assert items[0]['menuItemId'] == names.menu_id('Air Mineral')
    assert items[0]['source'] == 'kurasi'
    assert names.menu_id('Teh Tarik') not in [item['menuItemId'] for item in items]
    assert scenario_recommender(None, context, names) is None
    broken = scenario_recommender({'mati': True}, context, names)
    with pytest.raises(RuntimeError):
        await broken('chat', [])

"""Pengujian unit Pre-LLM Intent Router (routing sebelum LLM + short-circuit di_luar_topik)."""

from __future__ import annotations

from pathlib import Path

from app.chatbot.agent import OUT_OF_SCOPE_REPLY, TurnMetrics, run_turn
from app.chatbot.config import Settings
from app.chatbot.intent_service import IntentLabeler, RouteDecision, load_intent_model
from tests.chatbot.test_agent import FakeLLM, Step, new_session

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / 'artifacts' / 'intent-v1.1.0'


async def test_intent_router_short_circuits_out_of_scope_with_zero_llm_calls(catalog):
    llm = FakeLLM([Step(text='Harusnya tidak pernah dipanggil')])
    metrics = TurnMetrics()
    decision = RouteDecision(
        intent='di_luar_topik',
        route='out_of_scope_guard',
        confidence=0.92,
        model_version='intent-v1.1.0',
        short_circuit=True,
    )

    events = [
        ev
        async for ev in run_turn(
            llm,
            catalog,
            new_session(),
            [],
            'Siapa presiden Amerika Serikat tahun 1995?',
            max_steps=3,
            max_output_tokens=200,
            history_turns=4,
            metrics=metrics,
            route_decision=decision,
            provider_name='fake',
        )
    ]

    assert metrics.llm_calls == 0
    assert llm.calls == []
    text = ''.join(e['data']['delta'] for e in events if e['event'] == 'teks')
    assert text == OUT_OF_SCOPE_REPLY
    done = next(e['data'] for e in events if e['event'] == 'selesai')
    assert done['intent'] == 'di_luar_topik'
    assert done['route'] == 'out_of_scope_guard'
    assert done['shortCircuit'] is True
    assert done['provider'] == 'fake'


async def test_intent_router_injects_route_guidance_and_filters_tools_before_llm(catalog):
    llm = FakeLLM([Step(text='Kami buka pukul 10.00 sampai 22.00 WIB.')])
    metrics = TurnMetrics()
    decision = RouteDecision(
        intent='info_resto',
        route='restaurant_info_lookup',
        confidence=0.88,
        model_version='intent-v1.1.0',
        short_circuit=False,
    )

    events = [
        ev
        async for ev in run_turn(
            llm,
            catalog,
            new_session(),
            [],
            'Jam berapa restoran ini buka?',
            max_steps=3,
            max_output_tokens=200,
            history_turns=4,
            metrics=metrics,
            route_decision=decision,
            provider_name='deepseek',
        )
    ]

    assert metrics.llm_calls == 1
    sys_prompt = llm.calls[0][0]['content']
    assert 'Petunjuk alur untuk giliran ini:' in sys_prompt
    assert 'info_tenant' in sys_prompt
    done = next(e['data'] for e in events if e['event'] == 'selesai')
    assert done['intent'] == 'info_resto'
    assert done['route'] == 'restaurant_info_lookup'
    assert done['shortCircuit'] is False
    assert done['provider'] == 'deepseek'


async def test_real_intent_model_routes_core_intents_accurately(catalog):
    assert ARTIFACT_DIR.is_dir(), f'Artefak intent tidak ditemukan: {ARTIFACT_DIR}'
    settings = Settings(_env_file=None, intent_model_path=str(ARTIFACT_DIR))
    loaded = load_intent_model(settings)
    labeler = IntentLabeler(settings, llm=None, model=loaded)

    menu_names = tuple(item.name for item in catalog.ordered())

    d_oos = await labeler.route_message('', 'Buatkan kode Python untuk sorting array', menu_names)
    assert d_oos.intent == 'di_luar_topik'
    assert d_oos.route == 'out_of_scope_guard'
    assert d_oos.short_circuit is True

    d_info = await labeler.route_message(
        '', 'Password wifi di sini apa ya dan jam tutupnya?', menu_names
    )
    assert d_info.intent == 'info_resto'
    assert d_info.route == 'restaurant_info_lookup'
    assert d_info.short_circuit is False

    d_comp = await labeler.route_message(
        '', 'Pesanan saya lama sekali belum keluar dan makanannya dingin', menu_names
    )
    assert d_comp.intent == 'keluhan'
    assert d_comp.route == 'complaint_escalation'
    assert d_comp.short_circuit is False

    d_menu = await labeler.route_message(
        '', 'Ada rekomendasi menu makanan pedas yang enak?', menu_names
    )
    assert d_menu.intent == 'tanya_menu'
    assert d_menu.route == 'catalog_discovery'

    d_order = await labeler.route_message(
        '', 'Tolong pesan Soto Ayam 2 porsi masukin keranjang', menu_names
    )
    assert d_order.intent == 'pemesanan'
    assert d_order.route == 'order_cart_flow'

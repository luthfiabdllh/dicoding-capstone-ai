from app.chatbot.agent import FALLBACK_TEXT, TurnMetrics, run_turn
from app.chatbot.llm.base import LLMError
from app.chatbot.llm.fake import FakeLLM, Step
from app.chatbot.store import SessionState
from tests.conftest import choice_ids, line, menu


async def collect(llm, catalog, session, cart, message, max_steps=6):
    metrics = TurnMetrics()
    events = [
        item
        async for item in run_turn(
            llm,
            catalog,
            session,
            cart,
            message,
            max_steps=max_steps,
            max_output_tokens=600,
            history_turns=10,
            metrics=metrics,
        )
    ]
    return events, metrics


def names(events):
    return [item['event'] for item in events]


def new_session():
    return SessionState('s', 't', 'tbl')


async def test_adds_to_cart_and_emits_operations_once_at_the_end(catalog):
    spesial = menu(catalog, 'Nasi Goreng Spesial').id
    pedas = choice_ids(catalog, 'Nasi Goreng Spesial', 'Pedas')
    llm = FakeLLM(
        [
            Step(
                tool_calls=[
                    (
                        'tambah_ke_keranjang',
                        {'menu_id': spesial, 'jumlah': 1, 'opsi_ids': pedas},
                    ),
                    ('tombol_cepat', {'pilihan': ['Tambah minum', 'Sudah']}),
                ]
            ),
            Step(text='Sudah masuk keranjang.'),
        ]
    )
    session = new_session()

    events, metrics = await collect(llm, catalog, session, [], 'nasgor spesial pedas 1')

    assert names(events)[-3:] == ['keranjang_berubah', 'tombol_cepat', 'selesai']
    assert names(events).count('keranjang_berubah') == 1
    operation = events[-3]['data']['operasi'][0]
    assert operation == {
        'op': 'tambah',
        'menuItemId': spesial,
        'optionChoiceIds': pedas,
        'note': '',
        'quantity': 1,
    }
    assert ''.join(e['data']['delta'] for e in events if e['event'] == 'teks').strip() == (
        'Sudah masuk keranjang.'
    )
    assert metrics.tools == ['tambah_ke_keranjang', 'tombol_cepat']
    assert session.history[-1]['content'] == 'Sudah masuk keranjang.'


async def test_rejected_tool_calls_do_not_touch_the_cart(catalog):
    penyet = menu(catalog, 'Ayam Penyet').id
    llm = FakeLLM(
        [
            Step(tool_calls=[('tambah_ke_keranjang', {'menu_id': penyet, 'jumlah': 1})]),
            Step(text='Mau paha atau dada, dan level sambalnya?'),
        ]
    )

    events, _ = await collect(llm, catalog, new_session(), [], 'ayam penyet')

    assert 'keranjang_berubah' not in names(events)
    tool_message = llm.calls[1][-1]
    assert tool_message['role'] == 'tool' and 'Level Sambal' in tool_message['content']


async def test_the_model_sees_the_latest_cart_snapshot(catalog):
    llm = FakeLLM([Step(text='Isinya soto ayam.')])

    await collect(llm, catalog, new_session(), [line(catalog, 'Soto Ayam')], 'isi keranjang?')

    user_message = llm.calls[0][-1]['content']
    assert 'KERANJANG SAAT INI' in user_message and 'Soto Ayam' in user_message
    assert 'PESAN PELANGGAN:\nisi keranjang?' in user_message


async def test_cards_are_streamed_and_kept_in_history(catalog):
    spesial = menu(catalog, 'Nasi Goreng Spesial').id
    llm = FakeLLM(
        [
            Step(
                tool_calls=[('tampilkan_kartu_menu', {'judul': 'Favorit', 'menu_ids': [spesial]})]
            ),
            Step(text='Ini favorit kami.'),
        ]
    )
    session = new_session()

    events, _ = await collect(llm, catalog, session, [], 'rekomendasi?')

    assert {'event': 'kartu_menu', 'data': {'judul': 'Favorit', 'menuItemIds': [spesial]}} in events
    assert session.history[-1]['cards'] == [{'judul': 'Favorit', 'menuItemIds': [spesial]}]
    assert spesial in session.llm_history(10)[-1]['content']


async def test_step_limit_forces_a_final_answer_without_tools(catalog):
    endless = [Step(tool_calls=[('lihat_keranjang', {})]) for _ in range(2)]
    llm = FakeLLM([*endless, Step(text='Ada yang bisa dibantu?')])

    events, metrics = await collect(llm, catalog, new_session(), [], 'halo', max_steps=2)

    assert metrics.llm_calls == 3
    assert names(events)[-1] == 'selesai'
    assert 'Ada yang bisa dibantu?' in ''.join(
        e['data']['delta'] for e in events if e['event'] == 'teks'
    )


async def test_llm_failure_discards_cart_changes(catalog):
    soto = menu(catalog, 'Soto Ayam').id

    class FailingLLM(FakeLLM):
        async def stream(self, messages, tools, max_tokens):
            if self.calls:
                raise LLMError('gemini: APITimeoutError')
            async for item in super().stream(messages, tools, max_tokens):
                yield item

    llm = FailingLLM([Step(tool_calls=[('tambah_ke_keranjang', {'menu_id': soto, 'jumlah': 1})])])
    session = new_session()

    events, metrics = await collect(llm, catalog, session, [], 'soto ayam')

    # Status tool boleh sudah terkirim; perubahan keranjang tidak.
    assert names(events) == ['status', 'galat']
    assert events[-1]['data']['kode'] == 'UPSTREAM_UNAVAILABLE'
    assert metrics.error and session.history == []


async def test_tool_calls_written_as_text_never_reach_the_customer(catalog):
    leaked = 'Mau yang mana? <tombol_cepat pilihan=["Spesial","Seafood"]>'
    llm = FakeLLM([Step(text=leaked)])
    session = new_session()

    events, metrics = await collect(llm, catalog, session, [], 'nasi goreng 1')

    sent = ''.join(e['data']['delta'] for e in events if e['event'] == 'teks')
    assert 'tombol_cepat' not in sent and sent.strip() == 'Mau yang mana?'
    assert 'tombol_cepat' not in session.history[-1]['content']
    assert metrics.leaked_tool_text == 1


async def test_quick_replies_written_as_text_become_buttons(catalog):
    written = 'Sudah masuk keranjang.\n\nTombol cepat: Lihat makanan | Lihat minuman | Selesai'
    llm = FakeLLM([Step(text=written)])

    events, metrics = await collect(llm, catalog, new_session(), [], 'itu aja')

    sent = ''.join(e['data']['delta'] for e in events if e['event'] == 'teks')
    assert 'Tombol cepat' not in sent
    buttons = next(e['data']['pilihan'] for e in events if e['event'] == 'tombol_cepat')
    assert [b['label'] for b in buttons] == ['Lihat makanan', 'Lihat minuman', 'Selesai']
    assert metrics.leaked_tool_text == 1


async def test_quick_reply_tool_wins_over_written_buttons(catalog):
    llm = FakeLLM(
        [
            Step(tool_calls=[('tombol_cepat', {'pilihan': ['Ya', 'Tidak']})]),
            Step(text='Lanjut?\nTombol cepat: Ya | Tidak | Mungkin'),
        ]
    )

    events, _ = await collect(llm, catalog, new_session(), [], 'halo')

    buttons = [e['data']['pilihan'] for e in events if e['event'] == 'tombol_cepat']
    assert len(buttons) == 1 and [b['label'] for b in buttons[0]] == ['Ya', 'Tidak']


async def test_status_is_sent_while_tools_run(catalog):
    soto = menu(catalog, 'Soto Ayam').id
    llm = FakeLLM(
        [
            Step(tool_calls=[('cari_menu', {'kata_kunci': 'soto'})]),
            Step(tool_calls=[('detail_menu', {'menu_id': soto})]),
            Step(
                tool_calls=[
                    ('tambah_ke_keranjang', {'menu_id': soto, 'jumlah': 1}),
                    ('tombol_cepat', {'pilihan': ['Lanjut']}),
                ]
            ),
            Step(text='Soto ayam masuk keranjang.'),
        ]
    )

    events, _ = await collect(llm, catalog, new_session(), [], 'soto ayam satu')

    statuses = [e['data']['teks'] for e in events if e['event'] == 'status']
    # Label yang sama berturut-turut dikirim sekali; tool keluaran tidak punya status.
    assert statuses == ['Mencari menu…', 'Memperbarui keranjang…']
    assert names(events).index('status') < names(events).index('teks')


async def test_raw_quick_reply_arguments_become_buttons(catalog):
    written = 'Sudah ditambahkan.\n{"pilihan":["Lihat makanan","Selesai"]}'
    llm = FakeLLM([Step(text=written)])

    events, metrics = await collect(llm, catalog, new_session(), [], 'nasi goreng')

    sent = ''.join(e['data']['delta'] for e in events if e['event'] == 'teks')
    assert '{' not in sent and 'pilihan' not in sent
    buttons = next(e['data']['pilihan'] for e in events if e['event'] == 'tombol_cepat')
    assert [b['label'] for b in buttons] == ['Lihat makanan', 'Selesai']
    assert metrics.leaked_tool_text == 1


async def test_a_silent_step_after_tools_gets_one_more_chance(catalog):
    soto = menu(catalog, 'Soto Ayam').id
    llm = FakeLLM(
        [
            Step(tool_calls=[('detail_menu', {'menu_id': soto})]),
            Step(text=''),
            Step(text='Soto ayamnya mau berapa porsi?'),
        ]
    )

    events, metrics = await collect(llm, catalog, new_session(), [], 'soto ayam')

    sent = ''.join(e['data']['delta'] for e in events if e['event'] == 'teks')
    assert sent.strip() == 'Soto ayamnya mau berapa porsi?'
    assert metrics.llm_calls == 3
    # Pesan asisten kosong dibuang; model menerima satu dorongan untuk menjawab.
    last_call = llm.calls[-1]
    assert last_call[-1]['role'] == 'user' and 'Belum ada balasan' in last_call[-1]['content']
    assert not any(
        m['role'] == 'assistant' and not m.get('content') and not m.get('tool_calls')
        for m in last_call
    )


async def test_a_model_that_stays_silent_still_gets_the_fallback(catalog):
    llm = FakeLLM([Step(text=''), Step(text='')])

    events, metrics = await collect(llm, catalog, new_session(), [], 'halo')

    sent = ''.join(e['data']['delta'] for e in events if e['event'] == 'teks')
    assert sent == FALLBACK_TEXT and metrics.llm_calls == 2

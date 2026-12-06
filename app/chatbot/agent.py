"""Loop agen satu giliran: panggil model, jalankan tool, alirkan event SSE (kontrak 5.2)."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field

from app.chatbot.cart import CartLine, WorkingCart
from app.chatbot.catalog import Catalog
from app.chatbot.intent import Intent, is_general_task
from app.chatbot.intent_service import INTENT_TO_ROUTE, RouteDecision, RouteName
from app.chatbot.llm.base import LLM, LLMError, TextDelta, ToolCalls, ToolStarted, Usage
from app.chatbot.prompts import system_prompt, turn_context
from app.chatbot.store import SessionState
from app.chatbot.text_filter import ToolTextFilter
from app.chatbot.tools import (
    MAX_QUICK_REPLIES,
    TOOL_ARGUMENTS,
    TOOL_STATUS,
    TOOLS,
    QuickReplyArgs,
    Recommender,
    TurnState,
    execute_tool,
    prefetch_recommendations,
    tombol_cepat,
    tool_definitions,
)

FALLBACK_TEXT = 'Maaf, aku belum bisa memproses itu. Coba ulangi dengan kalimat lain, ya.'
OUT_OF_SCOPE_REPLY = (
    'Maaf, aku asisten pemesanan restoran ini sehingga hanya bisa membantu seputar daftar menu, '
    'harga, rekomendasi hidangan, informasi fasilitas/jam buka restoran, atau pesanan di mejamu. '
    'Mau lihat rekomendasi menu favorit kami hari ini?'
)
OUT_OF_SCOPE_QUICK_REPLIES = ['Rekomendasi hari ini', 'Lihat makanan', 'Lihat minuman']

ROUTE_GUIDANCE: dict[RouteName, str] = {
    'out_of_scope_guard': 'Tolak sopan pertanyaan di luar konteks restoran dan arahkan ke menu.',
    'complaint_escalation': (
        'Pelanggan menyampaikan keluhan. Tanggapi dengan empati singkat dan panggil '
        'laporkan_keluhan bila keluhan menyangkut pengalaman pesanan/layanan yang sedang dialami.'
    ),
    'restaurant_info_lookup': (
        'Pelanggan menanyakan informasi operasional restoran. Panggil info_tenant untuk menjawab '
        'akurat berdasarkan data resmi restoran.'
    ),
    'catalog_discovery': (
        'Pelanggan mencari informasi menu, harga, atau rekomendasi. Gunakan cari_menu / '
        'rekomendasi_menu / detail_menu dan tampilkan_kartu_menu yang relevan.'
    ),
    'order_cart_flow': (
        'Pelanggan ingin menambah, mengubah, atau mengecek pesanan di keranjang. Gunakan tool '
        'keranjang dengan tepat dan pastikan opsi wajib terpenuhi.'
    ),
    'greeting_flow': (
        'Sapaan atau penutup percakapan. Balas ramah, ringkas, dan tawarkan bantuan menu '
        'bila perlu.'
    ),
    'general_agent': '',
}

ROUTE_ALLOWED_TOOLS: dict[RouteName, frozenset[str] | None] = {
    'out_of_scope_guard': frozenset(),
    'complaint_escalation': frozenset(
        {'laporkan_keluhan', 'info_tenant', 'lihat_keranjang', 'cari_menu', 'tombol_cepat'}
    ),
    'restaurant_info_lookup': frozenset(
        {'info_tenant', 'cari_menu', 'detail_menu', 'tampilkan_kartu_menu', 'tombol_cepat'}
    ),
    'catalog_discovery': frozenset(
        {
            'cari_menu',
            'detail_menu',
            'rekomendasi_menu',
            'tampilkan_kartu_menu',
            'lihat_keranjang',
            'tambah_ke_keranjang',
            'tombol_cepat',
        }
    ),
    'order_cart_flow': frozenset(
        {
            'cari_menu',
            'detail_menu',
            'tambah_ke_keranjang',
            'ubah_item_keranjang',
            'hapus_item_keranjang',
            'lihat_keranjang',
            'rekomendasi_menu',
            'rekomendasi_tambahan',
            'tampilkan_kartu_menu',
            'tombol_cepat',
        }
    ),
    'greeting_flow': frozenset(
        {
            'rekomendasi_menu',
            'tampilkan_kartu_menu',
            'lihat_keranjang',
            'info_tenant',
            'tombol_cepat',
        }
    ),
    'general_agent': None,
}
# Model kadang berhenti tanpa teks setelah membaca hasil tool; diminta menjawab sekali lagi.
NUDGE = (
    'Belum ada balasan untuk pelanggan. Balas sekarang berdasarkan hasil di atas, '
    'termasuk menanyakan opsi wajib yang masih kurang.'
)


@dataclass
class TurnMetrics:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tools: list[str] = field(default_factory=list)
    first_text_ms: float | None = None
    # Jumlah pemanggilan tool yang ditulis model sebagai teks lalu dibuang.
    leaked_tool_text: int = 0
    # Keluhan dari laporkan_keluhan; router mengirimnya ke Nest setelah giliran.
    complaints: list[dict] = field(default_factory=list)
    routed_intent: str | None = None
    selected_route: str | None = None
    total_ms: float = 0.0
    error: str | None = None


def event(name: str, data: dict) -> dict:
    return {'event': name, 'data': data}


async def run_turn(
    llm: LLM,
    catalog: Catalog,
    session: SessionState,
    cart_lines: list[CartLine],
    message: str,
    *,
    max_steps: int,
    max_output_tokens: int,
    history_turns: int,
    metrics: TurnMetrics | None = None,
    complaints: bool = True,
    recommender: Recommender | None = None,
    classify: Callable[[], Awaitable[Intent | None]] | None = None,
    route_decision: RouteDecision | None = None,
    provider_name: str | None = None,
) -> AsyncIterator[dict]:
    metrics = metrics or TurnMetrics()
    started = time.perf_counter()
    state = TurnState(catalog, WorkingCart(catalog, cart_lines), session)
    state.complaints_enabled = complaints
    state.recommender = recommender
    metrics.complaints = state.complaints

    explicit_route = route_decision is not None
    if route_decision is None and classify is not None:
        classified = await classify()
        if classified is not None:
            route_decision = RouteDecision(
                intent=classified,
                route=INTENT_TO_ROUTE.get(classified, 'general_agent'),
                confidence=None,
                short_circuit=(classified == 'di_luar_topik'),
            )

    if is_general_task(message) and (route_decision is None or not route_decision.short_circuit):
        route_decision = RouteDecision(
            intent='di_luar_topik',
            route='out_of_scope_guard',
            confidence=route_decision.confidence if route_decision else None,
            model_version=route_decision.model_version if route_decision else None,
            short_circuit=True,
        )

    if route_decision is not None:
        metrics.routed_intent = route_decision.intent
        metrics.selected_route = route_decision.route

    def build_done_payload() -> dict:
        payload: dict = {'messageId': str(uuid.uuid4())}
        if explicit_route and route_decision is not None:
            payload['intent'] = route_decision.intent
            payload['route'] = route_decision.route
            payload['intentConfidence'] = route_decision.confidence
            payload['shortCircuit'] = route_decision.short_circuit
            if provider_name:
                payload['provider'] = provider_name
        return payload

    if route_decision is not None and route_decision.short_circuit:
        metrics.first_text_ms = (time.perf_counter() - started) * 1000
        yield event('teks', {'delta': OUT_OF_SCOPE_REPLY})
        tombol_cepat(state, QuickReplyArgs(pilihan=OUT_OF_SCOPE_QUICK_REPLIES))
        if state.quick_replies:
            yield event('tombol_cepat', {'pilihan': state.quick_replies})
        session.remember(message, OUT_OF_SCOPE_REPLY, state.cards)
        metrics.total_ms = (time.perf_counter() - started) * 1000
        yield event('selesai', build_done_payload())
        return

    context = turn_context(
        state.cart.describe(), session.upsell_done, catalog.context.tenant.openingStatus
    )
    allowed_tools: frozenset[str] | None = None
    system_text = system_prompt(catalog, complaints=complaints)
    if route_decision is not None:
        guidance = ROUTE_GUIDANCE.get(route_decision.route, '')
        if guidance:
            system_text += f'\nPetunjuk alur untuk giliran ini: {guidance}'
        allowed_tools = ROUTE_ALLOWED_TOOLS.get(route_decision.route)

    messages: list[dict] = [
        {'role': 'system', 'content': system_text},
        *session.llm_history(history_turns),
        {
            'role': 'user',
            'content': (f'{context}\n\nPESAN PELANGGAN:\n{message}'),
        },
    ]
    tools = tool_definitions(complaints=complaints, allowed_tools=allowed_tools)
    reply_parts: list[str] = []
    written_quick_replies: list[str] = []
    shown_status: list[str] = []
    nudged = False

    def status(tool_name: str) -> list[dict]:
        # Satu event per perubahan label; widget menampilkannya sampai teks datang.
        label = TOOL_STATUS.get(tool_name)
        if not label or (shown_status and shown_status[-1] == label):
            return []
        shown_status.append(label)
        return [event('status', {'teks': label})]

    try:
        for step in range(max_steps + 1):
            # Langkah terakhir tanpa tool memaksa model menutup dengan teks.
            step_tools = tools if step < max_steps else []
            step_text: list[str] = []
            text_filter = ToolTextFilter(list(TOOLS), TOOL_ARGUMENTS)
            calls = None
            metrics.llm_calls += 1
            async for item in llm.stream(messages, step_tools, max_output_tokens):
                if isinstance(item, TextDelta):
                    for delta in _emit(text_filter.feed(item.text), step_text, reply_parts):
                        if metrics.first_text_ms is None:
                            metrics.first_text_ms = (time.perf_counter() - started) * 1000
                        yield delta
                elif isinstance(item, ToolStarted):
                    for update in status(item.name):
                        yield update
                elif isinstance(item, ToolCalls):
                    calls = item.calls
                elif isinstance(item, Usage):
                    metrics.input_tokens += item.input_tokens
                    metrics.output_tokens += item.output_tokens
            for delta in _emit(text_filter.flush(), step_text, reply_parts):
                yield delta
            metrics.leaked_tool_text += text_filter.removed
            written_quick_replies = text_filter.quick_reply_labels or written_quick_replies
            if ''.join(step_text).strip():
                reply_parts.append(''.join(step_text).strip())
            assistant: dict = {'role': 'assistant', 'content': ''.join(step_text) or None}
            if calls:
                assistant['tool_calls'] = [
                    {
                        'id': c.id,
                        'type': 'function',
                        'function': {'name': c.name, 'arguments': c.arguments},
                    }
                    for c in calls
                ]
            messages.append(assistant)
            if not calls:
                if not reply_parts and not nudged and step < max_steps:
                    # Pesan asisten kosong tanpa tool_calls tidak dikirim ulang ke model.
                    nudged = True
                    messages.pop()
                    messages.append({'role': 'user', 'content': NUDGE})
                    continue
                break
            for call in calls:
                # Penyedia yang tidak mengalirkan nama tool lebih awal tetap mendapat status.
                for update in status(call.name):
                    yield update
                metrics.tools.append(call.name)
                cards_before = len(state.cards)
                await prefetch_recommendations(state, call.name)
                result = execute_tool(state, call.name, call.arguments)
                messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': result})
                for card in state.cards[cards_before:]:
                    yield event('kartu_menu', card)
    except LLMError as error:
        metrics.error = str(error)
        metrics.total_ms = (time.perf_counter() - started) * 1000
        # Operasi keranjang dibuang supaya giliran gagal tidak menerapkan setengah perubahan.
        yield event(
            'galat',
            {
                'kode': 'UPSTREAM_UNAVAILABLE',
                'pesan': 'Maaf, asisten sedang bermasalah. Kamu tetap bisa memesan lewat menu.',
            },
        )
        return

    if not reply_parts:
        reply_parts.append(FALLBACK_TEXT)
        yield event('teks', {'delta': FALLBACK_TEXT})
    if state.cart.operations:
        yield event(
            'keranjang_berubah',
            {'operasi': [op.model_dump(exclude_none=True) for op in state.cart.operations]},
        )
    if not state.quick_replies and written_quick_replies:
        # Model menulis tombol sebagai teks alih-alih memanggil tool; tetap tampilkan tombolnya.
        tombol_cepat(state, QuickReplyArgs(pilihan=written_quick_replies[:MAX_QUICK_REPLIES]))
    if state.quick_replies:
        yield event('tombol_cepat', {'pilihan': state.quick_replies})
    session.remember(message, ' '.join(reply_parts), state.cards)
    metrics.total_ms = (time.perf_counter() - started) * 1000
    yield event('selesai', build_done_payload())


def _emit(text: str, step_text: list[str], reply_parts: list[str]) -> list[dict]:
    """Event teks untuk potongan yang lolos penyaring; spasi pemisah antarlangkah."""
    if not text:
        return []
    events = []
    if not step_text and reply_parts:
        events.append(event('teks', {'delta': ' '}))
    step_text.append(text)
    events.append(event('teks', {'delta': text}))
    return events

"""Tool chatbot (PRD bagian 6, kontrak 5.3).

Semua tool bekerja atas katalog dan salinan keranjang satu giliran. Parameter
model tidak pernah memuat tenant, meja, atau sesi; validasi dilakukan di kode.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.chatbot.cart import CartError, WorkingCart
from app.chatbot.catalog import Catalog
from app.chatbot.restaurant_info import opening_status_text, restaurant_info_text
from app.chatbot.store import SessionState, mask_personal_data

MAX_CARDS = 5
MAX_QUICK_REPLIES = 6
MAX_UPSELL = 2
MAX_SEARCH_RESULTS = 10
# Keluhan (rencana-intent.md Fase B): diteruskan ke Nest setelah giliran selesai.
MAX_COMPLAINTS_PER_SESSION = 3
MAX_COMPLAINT_SUMMARY = 140
ComplaintCategory = Literal['lama', 'salah_pesanan', 'kualitas_makanan', 'pelayanan', 'lainnya']


# (tempat, id menu di keranjang) -> [{menuItemId, source, anchor}]
Recommender = Callable[[str, list[str]], Awaitable[list[dict]]]
RECOMMENDATION_SURFACE = {'rekomendasi_menu': 'chat', 'rekomendasi_tambahan': 'chat_tambahan'}
# Sama dengan teks alasan di kartu frontend (rencana-rekomendasi.md 4.3).
REASON_BY_SOURCE = {
    'kurasi': 'cocok dengan {anchor}',
    'pembelian_bersama': 'sering dipesan bersama {anchor}',
    'kategori': 'pas untuk melengkapi pesanan',
    'terlaris': 'paling laris saat ini',
    'andalan': 'andalan restoran',
    'terlaris_cadangan': 'paling laris',
}


class TurnState:
    def __init__(self, catalog: Catalog, cart: WorkingCart, session: SessionState):
        self.catalog = catalog
        self.cart = cart
        self.session = session
        self.cards: list[dict] = []
        self.quick_replies: list[dict] = []
        # Keluhan giliran ini: {'category', 'summary'}, dikirim ke Nest oleh router.
        self.complaints: list[dict] = []
        self.complaints_enabled = True
        # Mesin rekomendasi lewat Nest (rencana-rekomendasi.md R3); None = logika terlaris lama.
        self.recommender: Recommender | None = None
        # Hasil per tempat (`chat`, `chat_tambahan`), diisi agen sebelum tool dijalankan;
        # None berarti Nest gagal dan tool memakai cadangan terlaris.
        self.recommended: dict[str, list[dict] | None] = {}


class SearchArgs(BaseModel):
    kata_kunci: str | None = Field(default=None, max_length=100)
    kategori: str | None = Field(default=None, max_length=100)


class MenuArgs(BaseModel):
    menu_id: str = Field(max_length=64)


class AddArgs(BaseModel):
    menu_id: str = Field(max_length=64)
    jumlah: int
    opsi_ids: list[str] = Field(default_factory=list, max_length=30)
    catatan: str = Field(default='', max_length=200)


class UpdateArgs(BaseModel):
    line_id: str = Field(max_length=600)
    jumlah: int | None = None
    opsi_ids: list[str] | None = Field(default=None, max_length=30)
    catatan: str | None = Field(default=None, max_length=200)


class LineArgs(BaseModel):
    line_id: str = Field(max_length=600)


class CardArgs(BaseModel):
    judul: str = Field(min_length=1, max_length=80)
    menu_ids: list[str] = Field(min_length=1, max_length=20)


class QuickReplyArgs(BaseModel):
    pilihan: list[str] = Field(min_length=1, max_length=MAX_QUICK_REPLIES)


class NoArgs(BaseModel):
    pass


class ComplaintArgs(BaseModel):
    kategori: ComplaintCategory
    ringkasan: str = Field(min_length=1, max_length=300)


def _summary(catalog: Catalog, menu_id: str) -> dict:
    item = catalog.items[menu_id]
    return {
        'menu_id': item.id,
        'nama': item.name,
        'kategori': catalog.category_of[item.id].name,
        'tersedia': item.effectiveAvailable,
        'opsi_wajib': [g.name for g in item.optionGroups if g.minSelections > 0],
        'punya_opsi_opsional': any(g.minSelections == 0 for g in item.optionGroups),
    }


def cari_menu(state: TurnState, args: SearchArgs) -> dict:
    results = state.catalog.search(args.kata_kunci, args.kategori)[:MAX_SEARCH_RESULTS]
    return {'hasil': [_summary(state.catalog, item.id) for item in results]}


def detail_menu(state: TurnState, args: MenuArgs) -> dict:
    item = state.catalog.get(args.menu_id)
    if not item:
        return {'galat': 'Menu tidak ditemukan di katalog restoran ini.'}
    return {
        'menu_id': item.id,
        'nama': item.name,
        'deskripsi': item.description,
        'harga': item.price,
        'tersedia': item.effectiveAvailable,
        'grup_opsi': [
            {
                'nama': group.name,
                'wajib': group.minSelections > 0,
                'min': group.minSelections,
                'maks': group.maxSelections,
                'pilihan': [
                    {'opsi_id': c.id, 'nama': c.name, 'tambahan_harga': c.priceDelta}
                    for c in group.choices
                ],
            }
            for group in item.optionGroups
        ],
    }


CLOSED_ERROR = (
    'Restoran sedang tutup, keranjang tidak bisa diisi. Sampaikan kapan buka lagi '
    'dari STATUS SAAT INI dan jangan menawarkan pesan untuk nanti.'
)


def _closed(state: TurnState) -> bool:
    # Hanya status yang dikonfigurasi pemilik; jam buka belum diisi tidak memblokir.
    status = state.catalog.context.tenant.openingStatus
    return status.configured and status.isOpen is False


def tambah_ke_keranjang(state: TurnState, args: AddArgs) -> dict:
    if _closed(state):
        return {'galat': CLOSED_ERROR}
    line = state.cart.add(args.menu_id, args.jumlah, args.opsi_ids, args.catatan)
    return {'berhasil': True, 'line_id': line.id, 'jumlah_di_keranjang': line.quantity}


def ubah_item_keranjang(state: TurnState, args: UpdateArgs) -> dict:
    if _closed(state):
        return {'galat': CLOSED_ERROR}
    line = state.cart.update(args.line_id, args.jumlah, args.opsi_ids, args.catatan)
    return {'berhasil': True, 'line_id': line.id, 'jumlah_di_keranjang': line.quantity}


def hapus_item_keranjang(state: TurnState, args: LineArgs) -> dict:
    state.cart.remove(args.line_id)
    return {'berhasil': True}


def lihat_keranjang(state: TurnState, _: NoArgs) -> dict:
    return {'keranjang': state.cart.describe()}


async def prefetch_recommendations(state: TurnState, tool_name: str) -> None:
    """Ambil daftar dari Nest sebelum tool rekomendasi dijalankan; galat = pakai cadangan."""
    surface = RECOMMENDATION_SURFACE.get(tool_name)
    if surface is None or state.recommender is None or surface in state.recommended:
        return
    if surface == 'chat_tambahan' and state.session.upsell_done:
        return
    cart = sorted({line.menuItemId for line in state.cart.lines})
    try:
        state.recommended[surface] = await state.recommender(surface, cart)
    except Exception:  # Nest atau layanan AI bermasalah: tool memakai logika terlaris
        state.recommended[surface] = None


def _recommended(state: TurnState, surface: str, limit: int) -> list[dict] | None:
    """Daftar dari mesin rekomendasi dengan alasan, hanya menu yang masih tersedia."""
    items = state.recommended.get(surface)
    if not items:
        return None
    catalog = state.catalog
    result = []
    for entry in items:
        item = catalog.get(entry['menuItemId'])
        if not item or not item.effectiveAvailable:
            continue
        anchor = catalog.get(entry.get('anchor') or '')
        reason = REASON_BY_SOURCE.get(entry.get('source', ''), 'paling laris')
        result.append(
            {
                **_summary(catalog, item.id),
                'alasan': reason.format(anchor=anchor.name if anchor else 'pesananmu'),
            }
        )
    return result[:limit] or None


def rekomendasi_menu(state: TurnState, _: NoArgs) -> dict:
    """Rekomendasi hari ini dari mesin rekomendasi; cadangan terlaris lalu urutan katalog."""
    recommended = _recommended(state, 'chat', MAX_CARDS)
    if recommended:
        return {'sumber': 'mesin_rekomendasi', 'menu': recommended}
    catalog = state.catalog
    ids = [
        menu_id
        for menu_id in catalog.context.bestSellers
        if (item := catalog.get(menu_id)) and item.effectiveAvailable
    ][:MAX_CARDS]
    source = 'terlaris'
    if not ids:
        ids = [item.id for item in catalog.ordered() if item.effectiveAvailable][:MAX_CARDS]
        source = 'urutan_katalog'
    return {'sumber': source, 'menu': [_summary(catalog, menu_id) for menu_id in ids]}


def rekomendasi_tambahan(state: TurnState, _: NoArgs) -> dict:
    """Kandidat tawaran dari menu terlaris (PRD 7.3); hanya sekali per sesi."""
    if state.session.upsell_done:
        return {'kandidat': [], 'alasan': 'Tawaran tambahan sudah diberikan di sesi ini.'}
    state.session.upsell_done = True
    recommended = _recommended(state, 'chat_tambahan', MAX_UPSELL)
    if recommended:
        return {'kandidat': recommended}
    catalog = state.catalog
    in_cart = {line.menuItemId for line in state.cart.lines}
    cart_categories = {catalog.category_of[menu_id].id for menu_id in in_cart}
    ranked = [
        (rank, menu_id)
        for rank, menu_id in enumerate(catalog.context.bestSellers)
        if (item := catalog.get(menu_id)) and item.effectiveAvailable and menu_id not in in_cart
    ]
    if not ranked:
        return {
            'kandidat': [],
            'alasan': 'Data menu terlaris belum cukup; jangan menawarkan apa pun.',
        }
    # Utamakan kategori yang belum ada di keranjang, lalu peringkat terlaris.
    ranked.sort(key=lambda entry: (catalog.category_of[entry[1]].id in cart_categories, entry[0]))
    return {'kandidat': [_summary(catalog, menu_id) for _, menu_id in ranked[:MAX_UPSELL]]}


def tampilkan_kartu_menu(state: TurnState, args: CardArgs) -> dict:
    ids = list(dict.fromkeys(args.menu_ids))
    unknown = [menu_id for menu_id in ids if not state.catalog.get(menu_id)]
    if unknown:
        return {'galat': 'Ada id menu yang tidak ada di katalog. Pakai id dari hasil tool.'}
    items = [state.catalog.items[menu_id] for menu_id in ids]
    unavailable = [item.name for item in items if not item.effectiveAvailable]
    if unavailable:
        return {'galat': f'Menu habis tidak boleh ditampilkan: {", ".join(unavailable)}.'}
    if len(ids) > MAX_CARDS:
        return {'galat': f'Maksimal {MAX_CARDS} kartu per tampilan.'}
    state.cards.append({'judul': args.judul, 'menuItemIds': ids})
    return {'berhasil': True, 'catatan': 'Jangan ulangi nama, harga, atau deskripsi di teks.'}


def tombol_cepat(state: TurnState, args: QuickReplyArgs) -> dict:
    labels = [label.strip()[:40] for label in args.pilihan if label.strip()]
    state.quick_replies = [
        {'id': f'q{index}', 'label': label} for index, label in enumerate(labels, start=1)
    ]
    return {'berhasil': True}


def info_tenant(state: TurnState, _: NoArgs) -> dict:
    tenant = state.catalog.context.tenant
    return {
        'nama': tenant.name,
        'kota': tenant.city,
        'metode_pembayaran': [m.method for m in tenant.paymentMethods if m.enabled],
        'harga_belum_termasuk_pajak': not tenant.priceIncludesTax,
        'status_saat_ini': opening_status_text(tenant.openingStatus),
        'informasi': restaurant_info_text(tenant),
    }


def laporkan_keluhan(state: TurnState, args: ComplaintArgs) -> dict:
    if not state.complaints_enabled:
        return {'galat': 'Tool ini tidak tersedia.'}
    if state.complaints:
        return {'galat': 'Keluhan di pesan ini sudah diteruskan; jangan laporkan lagi.'}
    if state.session.complaints_reported >= MAX_COMPLAINTS_PER_SESSION:
        return {
            'galat': 'Batas laporan keluhan sesi ini sudah tercapai. Minta maaf dan sarankan '
            'pelanggan menyampaikannya langsung ke staf.'
        }
    # Ringkasan tampil di dasbor pemilik: nomor telepon disamarkan, panjang dibatasi.
    summary = mask_personal_data(' '.join(args.ringkasan.split()))[:MAX_COMPLAINT_SUMMARY]
    state.complaints.append({'category': args.kategori, 'summary': summary})
    state.session.complaints_reported += 1
    return {
        'berhasil': True,
        'catatan': 'Minta maaf singkat dan sampaikan keluhan sudah diteruskan ke staf. Jangan '
        'menjanjikan waktu, kompensasi, atau perubahan pesanan.',
    }


ToolFunction = Callable[[TurnState, Any], dict]

# Status yang ditampilkan widget selama tool dan langkah model berikutnya berjalan.
# Tool keluaran (tombol, kartu) selesai seketika, jadi tidak diberi status.
TOOL_STATUS: dict[str, str] = {
    'cari_menu': 'Mencari menu…',
    'detail_menu': 'Mencari menu…',
    'tambah_ke_keranjang': 'Memperbarui keranjang…',
    'ubah_item_keranjang': 'Memperbarui keranjang…',
    'hapus_item_keranjang': 'Memperbarui keranjang…',
    'lihat_keranjang': 'Memeriksa keranjang…',
    'rekomendasi_menu': 'Menyiapkan rekomendasi…',
    'rekomendasi_tambahan': 'Menyiapkan rekomendasi…',
    'info_tenant': 'Mencari info restoran…',
    'laporkan_keluhan': 'Meneruskan ke staf…',
}

TOOLS: dict[str, tuple[type[BaseModel], ToolFunction, str]] = {
    'cari_menu': (
        SearchArgs,
        cari_menu,
        'Cari menu berdasarkan kata kunci (toleran salah ketik) atau kategori.',
    ),
    'detail_menu': (
        MenuArgs,
        detail_menu,
        'Ambil harga dan grup opsi menu: wajib/opsional, min/maks, opsi_id.',
    ),
    'tambah_ke_keranjang': (
        AddArgs,
        tambah_ke_keranjang,
        'Tambah item. Opsi wajib harus lengkap. Porsi dengan opsi berbeda '
        'ditambahkan sebagai panggilan terpisah.',
    ),
    'ubah_item_keranjang': (
        UpdateArgs,
        ubah_item_keranjang,
        'Ubah jumlah, opsi, atau catatan satu baris keranjang (line_id).',
    ),
    'hapus_item_keranjang': (LineArgs, hapus_item_keranjang, 'Hapus satu baris keranjang.'),
    'lihat_keranjang': (
        NoArgs,
        lihat_keranjang,
        'Isi keranjang terbaru beserta line_id (tanpa harga).',
    ),
    'rekomendasi_menu': (NoArgs, rekomendasi_menu, 'Kandidat rekomendasi menu hari ini (maks 5).'),
    'rekomendasi_tambahan': (
        NoArgs,
        rekomendasi_tambahan,
        'Kandidat tawaran tambahan saat pelanggan menandakan sudah selesai. Hanya sekali per sesi.',
    ),
    'tampilkan_kartu_menu': (
        CardArgs,
        tampilkan_kartu_menu,
        'Tampilkan kartu menu (maks 5) dari id hasil tool lain.',
    ),
    'tombol_cepat': (
        QuickReplyArgs,
        tombol_cepat,
        'Tampilkan tombol pilihan cepat untuk jawaban pelanggan (maks 6).',
    ),
    'info_tenant': (
        NoArgs,
        info_tenant,
        'Info restoran: status buka saat ini, jam buka, libur, wifi, reservasi, kebijakan, '
        'fasilitas, metode pembayaran.',
    ),
    'laporkan_keluhan': (
        ComplaintArgs,
        laporkan_keluhan,
        'Teruskan keluhan pelanggan atas pengalaman yang sudah terjadi ke staf restoran. '
        'Ringkasan satu kalimat (maks 140 karakter) tanpa data pribadi. Sekali per keluhan.',
    ),
}
# Tool yang hanya tersedia bila endpoint keluhan Nest sudah aktif (COMPLAINTS_ENABLED).
COMPLAINT_TOOLS = frozenset({'laporkan_keluhan'})


# Nama argumen semua tool, untuk mengenali argumen yang ditulis model sebagai teks JSON.
TOOL_ARGUMENTS = sorted({field for model, _, _ in TOOLS.values() for field in model.model_fields})


def tool_definitions(
    *, complaints: bool = True, allowed_tools: frozenset[str] | set[str] | None = None
) -> list[dict]:
    definitions = []
    for name, (model, _, description) in TOOLS.items():
        if name in COMPLAINT_TOOLS and not complaints:
            continue
        if allowed_tools is not None and name not in allowed_tools:
            continue
        schema = model.model_json_schema()
        schema.pop('title', None)
        for prop in schema.get('properties', {}).values():
            prop.pop('title', None)
        definitions.append(
            {
                'type': 'function',
                'function': {'name': name, 'description': description, 'parameters': schema},
            }
        )
    return definitions


def execute_tool(state: TurnState, name: str, raw_arguments: str) -> str:
    entry = TOOLS.get(name)
    if not entry:
        return json.dumps({'galat': f'Tool {name} tidak ada.'})
    model, function, _ = entry
    try:
        args = model.model_validate(json.loads(raw_arguments or '{}'))
        result = function(state, args)
    except (json.JSONDecodeError, ValidationError):
        result = {'galat': 'Argumen tool tidak valid.'}
    except CartError as error:
        result = {'galat': str(error)}
    return json.dumps(result, ensure_ascii=False)

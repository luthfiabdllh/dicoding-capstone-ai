import json

from app.chatbot.cart import WorkingCart
from app.chatbot.catalog import Catalog
from app.chatbot.store import SessionState
from app.chatbot.tools import TurnState, execute_tool, tool_definitions
from tests.conftest import line, load_context, menu


def make_state(catalog, lines=(), upsell_done=False):
    session = SessionState('s', 't', 'tbl', upsell_done=upsell_done)
    return TurnState(catalog, WorkingCart(catalog, list(lines)), session)


def call(state, name, **arguments):
    return json.loads(execute_tool(state, name, json.dumps(arguments)))


def test_tool_definitions_never_expose_tenant_or_session():
    definitions = tool_definitions()
    names = {d['function']['name'] for d in definitions}

    assert 'tambah_ke_keranjang' in names and 'buat_pesanan' not in names
    for definition in definitions:
        properties = definition['function']['parameters'].get('properties', {})
        assert not {'tenant_id', 'meja', 'session_id'} & set(properties)


def test_today_recommendation_uses_available_best_sellers(catalog):
    result = call(make_state(catalog), 'rekomendasi_menu')

    assert result['sumber'] == 'terlaris'
    assert [m['nama'] for m in result['menu']] == [
        'Nasi Goreng Spesial',
        'Teh Melati',
        'Ayam Penyet',
        'Kopi Susu Gula Aren',
        'Mie Goreng Jawa',
    ]


def test_today_recommendation_falls_back_to_catalog_order():
    catalog = Catalog(load_context(bestSellers=[]))

    result = call(make_state(catalog), 'rekomendasi_menu')

    assert result['sumber'] == 'urutan_katalog'
    assert [m['nama'] for m in result['menu']] == [
        'Nasi Goreng Spesial',
        'Nasi Goreng Seafood',
        'Mie Goreng Jawa',
        'Mie Rebus Jawa',
        'Ayam Penyet',
    ]


def test_upsell_prefers_missing_categories_and_runs_once(catalog):
    state = make_state(catalog, [line(catalog, 'Nasi Goreng Spesial', 1, 'Pedas')])

    first = call(state, 'rekomendasi_tambahan')
    second = call(state, 'rekomendasi_tambahan')

    assert [m['nama'] for m in first['kandidat']] == ['Teh Melati', 'Kopi Susu Gula Aren']
    assert second['kandidat'] == []
    assert state.session.upsell_done


def test_upsell_is_empty_without_best_seller_data():
    catalog = Catalog(load_context(bestSellers=[]))

    result = call(make_state(catalog), 'rekomendasi_tambahan')

    assert result['kandidat'] == []


def test_cards_only_accept_known_available_ids(catalog):
    state = make_state(catalog)
    spesial = menu(catalog, 'Nasi Goreng Spesial').id
    teh_tarik = menu(catalog, 'Teh Tarik').id

    assert 'galat' in call(state, 'tampilkan_kartu_menu', judul='x', menu_ids=['tenant-lain'])
    assert 'galat' in call(state, 'tampilkan_kartu_menu', judul='x', menu_ids=[teh_tarik])
    six = [item.id for item in catalog.ordered() if item.effectiveAvailable][:6]
    assert 'galat' in call(state, 'tampilkan_kartu_menu', judul='x', menu_ids=six)
    assert state.cards == []

    result = call(state, 'tampilkan_kartu_menu', judul='Pilihan', menu_ids=[spesial, spesial])
    assert result['berhasil']
    assert state.cards == [{'judul': 'Pilihan', 'menuItemIds': [spesial]}]


def test_cart_errors_reach_the_model_as_messages(catalog):
    state = make_state(catalog)
    penyet = menu(catalog, 'Ayam Penyet').id

    result = call(state, 'tambah_ke_keranjang', menu_id=penyet, jumlah=1)

    assert 'Bagian Ayam' in result['galat'] and 'Level Sambal' in result['galat']
    assert state.cart.operations == []


def test_invalid_arguments_and_unknown_tools(catalog):
    state = make_state(catalog)

    assert 'galat' in json.loads(execute_tool(state, 'tambah_ke_keranjang', '{bukan json'))
    assert 'galat' in call(state, 'tambah_ke_keranjang', menu_id='x', jumlah='banyak')
    assert 'galat' in call(state, 'buat_pesanan')


def test_detail_includes_option_ids_and_exact_prices(catalog):
    result = call(make_state(catalog), 'detail_menu', menu_id=menu(catalog, 'Ayam Penyet').id)

    assert result['harga'] == 30000
    groups = {group['nama']: group for group in result['grup_opsi']}
    assert groups['Bagian Ayam']['wajib'] is True
    assert {c['nama']: c['tambahan_harga'] for c in groups['Bagian Ayam']['pilihan']} == {
        'Paha': 0,
        'Dada': 3000,
    }


def _with_status(**status):
    context = load_context()
    context.tenant.openingStatus = context.tenant.openingStatus.model_copy(update=status)
    return Catalog(context)


def test_cart_stays_unchanged_while_the_restaurant_is_closed():
    catalog = _with_status(configured=True, isOpen=False, reason='closure')
    teh = menu(catalog, 'Air Mineral').id
    state = make_state(catalog, [line(catalog, 'Air Mineral')])
    line_id = state.cart.lines[0].id

    added = call(state, 'tambah_ke_keranjang', menu_id=teh, jumlah=1)
    changed = call(state, 'ubah_item_keranjang', line_id=line_id, jumlah=3)

    assert 'sedang tutup' in added['galat']
    assert 'sedang tutup' in changed['galat']
    assert state.cart.operations == []
    # Menghapus dan melihat keranjang tetap boleh.
    assert call(state, 'lihat_keranjang')['keranjang']
    assert call(state, 'hapus_item_keranjang', line_id=line_id) == {'berhasil': True}


def test_cart_is_open_when_open_or_hours_are_not_configured():
    for status in ({'configured': True, 'isOpen': True}, {'configured': False, 'isOpen': None}):
        catalog = _with_status(**status)
        state = make_state(catalog)
        teh = menu(catalog, 'Air Mineral').id

        result = call(state, 'tambah_ke_keranjang', menu_id=teh, jumlah=1)

        assert result.get('berhasil') is True, status

import json

from app.cart import WorkingCart
from app.catalog import Catalog, ShortIds
from app.prompts import system_prompt
from app.store import SessionState
from app.tools import TurnState, execute_tool, tool_definitions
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


def test_short_ids_are_unique_prefixes_and_grow_on_collision():
    ids = ShortIds(
        [
            'aaaa1111-0000-4000-8000-000000000001',
            'aaaa2222-0000-4000-8000-000000000002',
            'bbbb3333-0000-4000-8000-000000000003',
        ]
    )

    assert set(ids.short_of.values()) == {'aaaa1', 'aaaa2', 'bbbb3'}
    assert ids.full('AAAA1') == 'aaaa1111-0000-4000-8000-000000000001'
    # UUID penuh dan id tak dikenal diteruskan apa adanya.
    assert ids.full('aaaa1111-0000-4000-8000-000000000001').startswith('aaaa1111')
    assert ids.full('zzzz') == 'zzzz'


def test_the_model_works_with_short_ids_but_the_cart_keeps_uuids(catalog):
    state = make_state(catalog)
    soto = call(state, 'cari_menu', kata_kunci='soto ayam')['hasil'][0]['menu_id']
    teh = menu(catalog, 'Teh Melati')
    groups = call(state, 'detail_menu', menu_id=catalog.short(teh.id))['grup_opsi']
    options = [group['pilihan'][0]['opsi_id'] for group in groups if group['wajib']]

    assert len(soto) < 36 and all(len(option) < 36 for option in options)
    added = call(state, 'tambah_ke_keranjang', menu_id=soto, jumlah=1)
    call(state, 'tambah_ke_keranjang', menu_id=catalog.short(teh.id), jumlah=1, opsi_ids=options)
    line_ids = [entry['line_id'] for entry in call(state, 'lihat_keranjang')['keranjang']]
    assert added['line_id'] in line_ids
    call(state, 'ubah_item_keranjang', line_id=added['line_id'], jumlah=3)
    call(state, 'tampilkan_kartu_menu', judul='Pilihan', menu_ids=[soto])

    operations = [op.model_dump(exclude_none=True) for op in state.cart.operations]
    assert operations[0]['menuItemId'] == catalog.full(soto) in catalog.items
    assert set(operations[1]['optionChoiceIds']) == {catalog.full(o) for o in options}
    assert operations[2]['lineId'] == catalog.full_line(added['line_id'])
    assert state.cards[0]['menuItemIds'] == [catalog.full(soto)]
    assert not any(menu_id in system_prompt(catalog) for menu_id in catalog.items)

import pytest

from app.chatbot.cart import CartError, CartLine, WorkingCart, cart_line_id
from tests.conftest import choice_ids, line, menu


def test_line_id_matches_frontend_format():
    # Frontend: [menuItemId, sorted(optionChoiceIds).join(','), note.trim()].join('|')
    assert cart_line_id('m1', ['b', 'a'], '  tanpa bawang ') == 'm1|a,b|tanpa bawang'
    assert cart_line_id('m1', [], '') == 'm1||'


def test_adds_item_without_options(catalog):
    cart = WorkingCart(catalog, [])
    soto = menu(catalog, 'Soto Ayam')

    added = cart.add(soto.id, 2, [], '')

    assert added.quantity == 2
    assert cart.operations[0].model_dump() == {
        'op': 'tambah',
        'menuItemId': soto.id,
        'optionChoiceIds': [],
        'note': '',
        'quantity': 2,
    }


def test_requires_every_mandatory_group(catalog):
    cart = WorkingCart(catalog, [])
    penyet = menu(catalog, 'Ayam Penyet')

    with pytest.raises(CartError) as error:
        cart.add(penyet.id, 1, choice_ids(catalog, 'Ayam Penyet', 'Paha'), '')

    assert 'Level Sambal' in str(error.value)
    assert 'Bagian Ayam' not in str(error.value)
    assert cart.operations == []


def test_rejects_unavailable_and_foreign_items(catalog):
    cart = WorkingCart(catalog, [])
    kampung = menu(catalog, 'Nasi Goreng Kampung')
    spesial = menu(catalog, 'Nasi Goreng Spesial')

    with pytest.raises(CartError, match='habis'):
        cart.add(kampung.id, 1, choice_ids(catalog, 'Nasi Goreng Kampung', 'Pedas'), '')
    with pytest.raises(CartError, match='tidak ditemukan'):
        cart.add('menu-tenant-lain', 1, [], '')
    # Pilihan milik menu lain tidak boleh dipakai.
    with pytest.raises(CartError, match='tidak valid'):
        cart.add(spesial.id, 1, choice_ids(catalog, 'Mie Goreng Jawa', 'Pedas'), '')


def test_merges_identical_lines_up_to_the_line_limit(catalog):
    soto = menu(catalog, 'Soto Ayam')
    cart = WorkingCart(catalog, [line(catalog, 'Soto Ayam', 15)])

    cart.add(soto.id, 5, [], '')
    assert cart.lines[0].quantity == 20
    with pytest.raises(CartError, match='maksimal 20'):
        cart.add(soto.id, 1, [], '')


def test_enforces_total_quantity(catalog):
    lines = [line(catalog, name, 20) for name in ['Soto Ayam', 'Gado-gado', 'Tahu Crispy']]
    lines += [line(catalog, 'Air Mineral', 20), line(catalog, 'Es Campur', 20)]
    cart = WorkingCart(catalog, lines)

    with pytest.raises(CartError, match='100'):
        cart.add(menu(catalog, 'Puding Cokelat').id, 1, [], '')


def test_updates_options_and_reports_the_old_line_id(catalog):
    original = line(catalog, 'Teh Melati', 1, 'Normal', 'Dingin')
    cart = WorkingCart(catalog, [original])

    updated = cart.update(
        original.id, option_ids=choice_ids(catalog, 'Teh Melati', 'Normal', 'Hangat')
    )

    assert updated.id != original.id
    operation = cart.operations[0].model_dump(exclude_none=True)
    assert operation['op'] == 'ubah'
    assert operation['lineId'] == original.id
    assert 'quantity' not in operation


def test_update_and_remove_need_a_known_line(catalog):
    cart = WorkingCart(catalog, [line(catalog, 'Soto Ayam')])

    with pytest.raises(CartError):
        cart.update('tidak-ada', quantity=2)
    with pytest.raises(CartError):
        cart.remove('tidak-ada')
    cart.remove(cart.lines[0].id)
    assert cart.lines == []


def test_ignores_snapshot_lines_outside_the_catalog(catalog):
    foreign = CartLine(id='x||', menuItemId='menu-tenant-lain', quantity=1)

    cart = WorkingCart(catalog, [foreign, line(catalog, 'Soto Ayam')])

    assert [entry['menu'] for entry in cart.describe()] == ['Soto Ayam']


def test_describe_has_no_prices(catalog):
    cart = WorkingCart(catalog, [line(catalog, 'Nasi Goreng Spesial', 2, 'Pedas', 'Kerupuk')])

    described = cart.describe()[0]

    assert set(described['opsi']) == {'Pedas', 'Kerupuk'}
    assert 'harga' not in described and 'total' not in described

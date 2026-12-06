from app.chatbot.intent import DS_LABEL, INTENT_BY_TOOL, LABELS, intent_from_tools
from app.chatbot.intent_dataset import (
    CONTEXTS,
    JAWA,
    TEMPLATES,
    _fill,
    _slots,
    generate,
    menu_from_master_data,
)
from app.chatbot.tools import TOOLS

MENU = {
    'makanan': ['Gurame Bakar Madu', 'Nasi Goreng Seafood', 'Lele Goreng', 'Cha Kangkung'],
    'minuman': ['Juice Alpukat', 'Es Teh', 'Lemon Tea Jumbo'],
    'kategori': ['Gurame', 'Nasi Goreng', 'Juice'],
}


def test_intent_from_tools_uses_priority():
    assert intent_from_tools(['tambah_ke_keranjang', 'info_tenant']) == 'pemesanan'
    assert intent_from_tools(['info_tenant', 'cari_menu']) == 'info_resto'
    assert intent_from_tools(['laporkan_keluhan', 'tambah_ke_keranjang']) == 'keluhan'


def test_display_tools_do_not_decide_intent():
    assert intent_from_tools([]) is None
    assert intent_from_tools(['tombol_cepat', 'tampilkan_kartu_menu', 'detail_menu']) is None


def test_rule_tools_exist_in_agent():
    # `laporkan_keluhan` ditambahkan di Fase B; tool lain harus ada di agen saat ini.
    assert set(INTENT_BY_TOOL) - {'laporkan_keluhan'} <= set(TOOLS)


def test_every_label_maps_to_ds_class():
    assert set(DS_LABEL) == set(LABELS)
    assert set(DS_LABEL.values()) == {
        'pemesanan',
        'tanya_menu',
        'info_resto',
        'keluhan',
        'lainnya',
    }


def test_templates_cover_every_label_and_known_contexts():
    assert set(TEMPLATES) == set(LABELS) == set(JAWA)
    for groups in (*TEMPLATES.values(), *JAWA.values()):
        for _, contexts, sentences in groups:
            assert sentences
            assert set(contexts) <= set(CONTEXTS)


def test_template_ids_are_unique():
    ids = [entry[0] for groups in (*TEMPLATES.values(), *JAWA.values()) for entry in groups]
    assert len(ids) == len(set(ids))


def test_generate_is_balanced_unique_and_deterministic():
    examples = generate(MENU, per_label=60, seed=1)
    counts = {label: sum(ex.label == label for ex in examples) for label in LABELS}
    assert set(counts.values()) == {60}
    assert len({(ex.sebelumnya.lower(), ex.pesan.lower()) for ex in examples}) == len(examples)
    assert examples == generate(MENU, per_label=60, seed=1)
    assert 0.05 < sum(ex.bahasa == 'jw' for ex in examples) / len(examples) < 0.25


def test_context_and_message_share_slots():
    import random

    slots = _slots(MENU, random.Random(3))
    context = _fill('Maksudnya {makanan} atau {makanan2}?', slots)
    assert _fill('{makanan}', slots) in context


def test_menu_from_master_data_skips_packaging_and_splits_drinks():
    master = {
        'menu_items': [
            {'name': 'Gurame Bakar', 'category_name': 'Gurame', 'is_active': True},
            {'name': 'Juice Jambu', 'category_name': 'Juice', 'is_active': True},
            {'name': 'Mika Besar', 'category_name': 'Kemasan Take Away', 'is_active': True},
            {'name': 'Lele Lama', 'category_name': 'Lele', 'is_active': False},
        ]
    }
    assert menu_from_master_data(master) == {
        'makanan': ['Gurame Bakar'],
        'minuman': ['Juice Jambu'],
        'kategori': ['Gurame', 'Juice'],
    }
def test_general_tasks_preserve_restaurant_requests():
    from app.chatbot.intent import is_general_task

    assert is_general_task('Tolong selesaikan persamaan kuadrat.')
    assert not is_general_task('Ada fasilitas untuk nonton film?')
    assert not is_general_task('Rekomendasi film dan menu untuk acara di restoran?')



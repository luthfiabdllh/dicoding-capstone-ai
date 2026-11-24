import pytest

from app.chatbot.text_filter import ToolTextFilter
from app.chatbot.tools import TOOL_ARGUMENTS, TOOLS


def run(text: str, size: int) -> tuple[str, int]:
    text_filter = ToolTextFilter(list(TOOLS), TOOL_ARGUMENTS)
    pieces = [text_filter.feed(text[i : i + size]) for i in range(0, len(text), size)]
    return ''.join(pieces) + text_filter.flush(), text_filter.removed


CASES = [
    (
        'Sudah masuk keranjang. Tombol: <tombol_cepat pilihan=["Ya","Tidak"]>',
        'Sudah masuk keranjang. ',
        1,
    ),
    (
        'Berikut tambahannya: tampilkan_kartu_menu({ judul: "Tambahan", menu_ids: ["a"] }); '
        'Silakan tekan tombol "Pesan".',
        # Label tepat di depan pemanggilan ("tambahannya:") ikut dibuang.
        'Berikut Silakan tekan tombol "Pesan".',
        1,
    ),
    ('Yang mana? [tombol_cepat pilihan=["Spesial","Seafood"]]', 'Yang mana? ', 1),
    (
        'Pilih level pedas.\ntombol_cepat pilihan=["Sedang","Pedas"]\nAtau ada lagi?',
        'Pilih level pedas.\n\nAtau ada lagi?',
        1,
    ),
    ('Pilih ya <tombol_cepat pilihan=["A"', 'Pilih ya ', 1),
    (
        'Harga: Rp28.000 per porsi. Mau pesan berapa?',
        'Harga: Rp28.000 per porsi. Mau pesan berapa?',
        0,
    ),
    ('Catatan: tidak pedas ya.', 'Catatan: tidak pedas ya.', 0),
    (
        'Halo! Kami buka jam 10.00.\n\nTombol cepat: Rekomendasi hari ini | Lihat makanan',
        'Halo! Kami buka jam 10.00.\n\n',
        1,
    ),
    (
        'Mau yang mana?\nPilihan cepat: Sedang, Pedas\nAtau ada lagi?',
        'Mau yang mana?\n\nAtau ada lagi?',
        1,
    ),
    ('Tombol "Pesan" ada di bawah.', 'Tombol "Pesan" ada di bawah.', 0),
    ('Pilihan level pedasnya apa?', 'Pilihan level pedasnya apa?', 0),
]


@pytest.mark.parametrize('size', [1, 3, 7, 1000])
@pytest.mark.parametrize(('text', 'expected', 'removed'), CASES)
def test_tool_calls_written_as_text_are_removed_for_any_chunking(text, expected, removed, size):
    assert run(text, size) == (expected, removed)


def test_safe_text_is_released_without_waiting_for_the_end():
    text_filter = ToolTextFilter(list(TOOLS))

    # Model bisa berhenti lama (memanggil tool) setelah kata yang sudah lengkap.
    assert text_filter.feed('Sebentar ') == 'Sebentar '
    assert text_filter.feed('ya, aku cek') == 'ya, aku '
    assert text_filter.feed(' dulu.') == 'cek dulu.'


@pytest.mark.parametrize('size', [1, 4, 1000])
def test_quick_reply_lines_keep_their_labels(size):
    text_filter = ToolTextFilter(list(TOOLS))
    text = 'Sudah masuk.\nTombol cepat: Lihat makanan | "Lihat minuman" | Selesai'
    for i in range(0, len(text), size):
        text_filter.feed(text[i : i + size])
    text_filter.flush()

    assert text_filter.quick_reply_labels == ['Lihat makanan', 'Lihat minuman', 'Selesai']


JSON_CASES = [
    (
        # E14: argumen tombol_cepat ditulis mentah setelah teks.
        'Nasi Goreng Spesial sudah ditambahkan.\n{"pilihan":["Lihat makanan","Lihat minuman"]}',
        'Nasi Goreng Spesial sudah ditambahkan.\n',
        ['Lihat makanan', 'Lihat minuman'],
    ),
    (
        'Pilih ya. Tombol: { "pilihan": ["Pedas", "Sedang"] } Ada lagi?',
        'Pilih ya. Ada lagi?',
        ['Pedas', 'Sedang'],
    ),
    (
        'Ini kartunya {"judul": "Minuman", "menu_ids": ["a1"]}',
        'Ini kartunya ',
        [],
    ),
    ('Harga {promo} tidak ada, ya.', 'Harga {promo} tidak ada, ya.', []),
    ('Kode {"warna": "merah"} aman.', 'Kode {"warna": "merah"} aman.', []),
]


@pytest.mark.parametrize('size', [1, 3, 7, 1000])
@pytest.mark.parametrize(('text', 'expected', 'labels'), JSON_CASES)
def test_raw_tool_arguments_are_removed_for_any_chunking(text, expected, labels, size):
    text_filter = ToolTextFilter(list(TOOLS), TOOL_ARGUMENTS)
    pieces = [text_filter.feed(text[i : i + size]) for i in range(0, len(text), size)]

    assert ''.join(pieces) + text_filter.flush() == expected
    assert text_filter.quick_reply_labels == labels
    assert text_filter.removed == (1 if expected != text else 0)


def test_only_braces_that_may_be_tool_arguments_are_held_back():
    text_filter = ToolTextFilter(list(TOOLS), TOOL_ARGUMENTS)

    assert text_filter.feed('Harga {promo} murah ') == 'Harga {promo} murah '
    assert text_filter.feed('lalu {"pil') == 'lalu '
    assert text_filter.feed('ihan": ["Ya"]} oke ') == 'oke '

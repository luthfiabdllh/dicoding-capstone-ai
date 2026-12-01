"""Label intent pesan pelanggan untuk analitik (rencana-intent.md).

Intent tidak pernah mengarahkan alur agen. Label diambil dari tool yang dipanggil
agen bila ada tool penentu; sisanya diisi model ringan atau LLM setelah giliran selesai.
Definisi tiap label ada di docs/intent/pedoman-pelabelan.md.
"""

from __future__ import annotations

from typing import Literal

Intent = Literal[
    'pemesanan',
    'tanya_menu',
    'info_resto',
    'keluhan',
    'sapaan_penutup',
    'di_luar_topik',
]

# Urutan prioritas bila satu pesan punya beberapa maksud.
LABELS: tuple[Intent, ...] = (
    'keluhan',
    'pemesanan',
    'info_resto',
    'tanya_menu',
    'sapaan_penutup',
    'di_luar_topik',
)
INTENT_VERSION = 'v1'

# Tool tampilan (`tombol_cepat`, `tampilkan_kartu_menu`) dan `detail_menu` sengaja tidak
# ada: dipanggil di banyak alur sehingga tidak menunjukkan maksud pelanggan.
INTENT_BY_TOOL: dict[str, Intent] = {
    'laporkan_keluhan': 'keluhan',
    'tambah_ke_keranjang': 'pemesanan',
    'ubah_item_keranjang': 'pemesanan',
    'hapus_item_keranjang': 'pemesanan',
    'rekomendasi_tambahan': 'pemesanan',
    'info_tenant': 'info_resto',
    'cari_menu': 'tanya_menu',
    'rekomendasi_menu': 'tanya_menu',
    'lihat_keranjang': 'tanya_menu',
}

# Embel-embel nama menu yang sering tidak diketik pelanggan ("Gurame Bakar Spesial BB").
MENU_DROP_WORDS = frozenset(
    {'spesial', 'bb', 'bp', 'banyu', 'bening', 'hotplate', 'sig.', 'tok', 'ori'}
)

# Label laporan tim DS (Kode D) yang memakai 5 kelas.
DS_LABEL: dict[Intent, str] = {
    'pemesanan': 'pemesanan',
    'tanya_menu': 'tanya_menu',
    'info_resto': 'info_resto',
    'keluhan': 'keluhan',
    'sapaan_penutup': 'lainnya',
    'di_luar_topik': 'lainnya',
}


def intent_from_tools(tools: list[str]) -> Intent | None:
    """Label dari tool penentu dengan prioritas tertinggi, atau None bila tidak ada."""
    found = {INTENT_BY_TOOL[name] for name in tools if name in INTENT_BY_TOOL}
    return next((label for label in LABELS if label in found), None)

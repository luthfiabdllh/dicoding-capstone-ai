"""Penyusunan rekomendasi menu (rencana-rekomendasi.md 4.2).

Kandidat berlapis dari yang paling dipercaya: pendamping kurasi pemilik, pembelian
bersama (hanya bila Nest menandai datanya cukup), aturan peran kategori, dan terlaris
pada waktu makan ini. Margin hanya menambah sedikit agar tidak mengalahkan relevansi.
Fungsi murni dan deterministik: input yang sama selalu menghasilkan urutan yang sama.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.recommendation.schemas import (
    CatalogItem,
    RecommendedItem,
    RecommendRequest,
    Role,
    Source,
)

# Peran yang ditawarkan untuk tiap peran yang sudah ada di keranjang (rencana 3.2).
PAIRING_RULES: dict[Role, tuple[Role, ...]] = {
    'utama': ('minuman', 'sambal', 'pendamping'),
    'minuman': ('pendamping', 'utama'),
    'pendamping': ('minuman',),
    'paket': ('minuman', 'penutup'),
    'penutup': ('minuman',),
    'sambal': (),
    'lainnya': (),
}

CURATED_BASE = 10.0
CURATED_STEP = 0.1
CATEGORY_BASE = 0.05
CATEGORY_WEIGHT = 0.5
POPULAR_WEIGHT = 0.3
FEATURED_BONUS = 0.2
FEATURED_BASE = 0.5
# Di bawah bobot relevansi terkecil: hanya memisahkan kandidat yang skornya mirip.
MARGIN_WEIGHT = 0.1
CO_PURCHASE_SHRINK = 10
SURFACES_WITH_FEATURED = frozenset({'menu', 'chat'})


@dataclass
class _Candidate:
    score: float
    source: Source
    anchor: str | None


def recommend(request: RecommendRequest) -> list[RecommendedItem]:
    catalog = {item.id: item for item in request.catalog}
    order = {item.id: index for index, item in enumerate(request.catalog)}
    meal = request.mealTime
    in_cart = set(request.cart)
    # Acuan: menu yang sedang dilihat dulu, lalu isi keranjang sesuai urutan.
    anchors = [
        menu_id
        for menu_id in dict.fromkeys([request.anchor, *request.cart])
        if menu_id and menu_id in catalog
    ]
    excluded = in_cart | set(anchors)
    candidates: dict[str, _Candidate] = {}

    def popularity(item: CatalogItem) -> float:
        return item.popularity.get(meal, 0.0)

    def offer(menu_id: str, score: float, source: Source, anchor: str | None, curated: bool):
        item = catalog.get(menu_id)
        if item is None or not item.available or menu_id in excluded:
            return
        # Peran `lainnya` (kemasan, gratis, minuman jumbo) hanya lewat kurasi pemilik.
        if item.role == 'lainnya' and not curated:
            return
        current = candidates.get(menu_id)
        if current is None or score > current.score:
            candidates[menu_id] = _Candidate(score, source, anchor)

    # 1. Pendamping pilihan pemilik selalu paling atas, sesuai urutannya.
    for rank, anchor in enumerate(anchors):
        for position, companion in enumerate(request.companions.get(anchor, [])):
            offer(
                companion,
                CURATED_BASE - rank - position * CURATED_STEP,
                'kurasi',
                anchor,
                curated=True,
            )

    # 2. Pembelian bersama dari pesanan nyata (lift yang disusutkan, dinormalisasi 0-1).
    if request.coPurchase.active and anchors:
        anchor_set = set(anchors)
        strengths: list[tuple[str, str, float]] = []
        for pair in request.coPurchase.pairs:
            for anchor, other in ((pair.a, pair.b), (pair.b, pair.a)):
                if anchor in anchor_set:
                    shrink = pair.cooc / (pair.cooc + CO_PURCHASE_SHRINK)
                    strengths.append((other, anchor, shrink * pair.lift))
        top = max((strength for _, _, strength in strengths), default=0.0)
        for other, anchor, strength in strengths:
            if top > 0:
                offer(other, strength / top, 'pembelian_bersama', anchor, curated=False)

    # 3. Aturan peran kategori: lengkapi peran yang belum ada di keranjang.
    cart_roles = (
        {catalog[menu_id].role for menu_id in anchors} if request.useCategoryRules else set()
    )
    wanted = {
        role
        for anchor_role in cart_roles
        for role in PAIRING_RULES[anchor_role]
        if role not in cart_roles
    }
    for item in request.catalog:
        if item.role in wanted:
            offer(
                item.id,
                CATEGORY_BASE + CATEGORY_WEIGHT * popularity(item),
                'kategori',
                None,
                curated=False,
            )

    # 4. Andalan (halaman menu dan chat) dan terlaris pada waktu makan ini.
    for item in request.catalog:
        if item.featured and request.surface in SURFACES_WITH_FEATURED:
            offer(
                item.id,
                FEATURED_BASE + POPULAR_WEIGHT * popularity(item),
                'andalan',
                None,
                curated=False,
            )
        # Alasan "Paling laris" hanya untuk menu yang memang terjual pada waktu makan ini;
        # saat ada keranjang, peran yang sudah dipesan tidak ditawarkan lagi lewat terlaris.
        if popularity(item) > 0 and item.role not in cart_roles:
            offer(item.id, POPULAR_WEIGHT * popularity(item), 'terlaris', None, curated=False)

    def final_score(menu_id: str, candidate: _Candidate) -> float:
        item = catalog[menu_id]
        score = candidate.score + MARGIN_WEIGHT * (item.marginPercentile or 0.0)
        if item.featured and candidate.source != 'andalan':
            score += FEATURED_BONUS if request.surface in SURFACES_WITH_FEATURED else 0.0
        return round(score, 4)

    ranked = sorted(
        (
            (menu_id, candidate, final_score(menu_id, candidate))
            for menu_id, candidate in candidates.items()
        ),
        key=lambda entry: (-entry[2], order[entry[0]]),
    )

    # Keberagaman: satu menu per kategori per tampilan, kecuali kurasi pemilik.
    picked: list[RecommendedItem] = []
    used_categories: set[str] = set()
    for menu_id, candidate, score in ranked:
        category = catalog[menu_id].categoryId
        if candidate.source != 'kurasi' and category in used_categories:
            continue
        used_categories.add(category)
        picked.append(
            RecommendedItem(
                menuItemId=menu_id,
                source=candidate.source,
                anchor=candidate.anchor,
                score=score,
            )
        )
        if len(picked) >= request.limit:
            break
    return picked

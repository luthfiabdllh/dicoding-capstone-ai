"""Model konteks dari Nest (`GET /internal/chatbot/context`) dan pencarian menu."""

from __future__ import annotations

import difflib
import re
import unicodedata

from pydantic import BaseModel, Field


class OptionChoice(BaseModel):
    id: str
    name: str
    priceDelta: int


class OptionGroup(BaseModel):
    id: str
    name: str
    minSelections: int
    maxSelections: int
    choices: list[OptionChoice]


class MenuItem(BaseModel):
    id: str
    name: str
    description: str | None = None
    price: int
    effectiveAvailable: bool
    optionGroups: list[OptionGroup] = Field(default_factory=list)


class Category(BaseModel):
    id: str
    name: str
    items: list[MenuItem]


class PaymentMethod(BaseModel):
    method: str
    enabled: bool


class OpeningSession(BaseModel):
    open: str
    close: str


class Closure(BaseModel):
    date: str
    note: str = ''


class Wifi(BaseModel):
    ssid: str
    # None bila pemilik menyembunyikannya; Nest tidak pernah mengirimnya.
    password: str | None = None
    passwordHidden: bool = False


class Reservation(BaseModel):
    accepted: bool | None = None
    contact: str | None = None
    note: str = ''


class Policies(BaseModel):
    halal: str = 'unknown'
    takeaway: bool | None = None
    outsideFood: bool | None = None
    note: str = ''


class RestaurantInfo(BaseModel):
    """Info restoran terstruktur (kontrak-chatbot.md 3.4); None berarti belum diisi."""

    weeklyHours: dict[str, list[OpeningSession]] = Field(default_factory=dict)
    upcomingClosures: list[Closure] = Field(default_factory=list)
    wifi: Wifi | None = None
    reservation: Reservation = Field(default_factory=Reservation)
    policies: Policies = Field(default_factory=Policies)
    facilities: list[str] = Field(default_factory=list)
    facilityNote: str = ''


class OpeningStatus(BaseModel):
    """Dihitung Nest dari jam buka dan zona waktu tenant saat konteks diminta."""

    configured: bool = False
    isOpen: bool | None = None
    localNow: str | None = None
    closesAt: str | None = None
    nextOpenAt: str | None = None
    reason: str | None = None
    closureNote: str | None = None


class Tenant(BaseModel):
    name: str
    city: str
    timezone: str
    paymentMethods: list[PaymentMethod]
    priceIncludesTax: bool
    taxRateBps: int
    # Catatan lain dari pemilik; info terstruktur ada di `info`.
    knowledge: str = ''
    # Default agar tetap berjalan dengan Nest yang belum mengirim info terstruktur.
    info: RestaurantInfo = Field(default_factory=RestaurantInfo)
    openingStatus: OpeningStatus = Field(default_factory=OpeningStatus)


class Table(BaseModel):
    code: str
    name: str


class ChatContext(BaseModel):
    generatedAt: str
    tenant: Tenant
    table: Table
    categories: list[Category]
    bestSellers: list[str]


# Singkatan umum pelanggan. Hanya membantu pencarian; model tetap memilih dari hasil.
_SYNONYMS = {
    'nasgor': 'nasi goreng',
    'migor': 'mie goreng',
    'mi': 'mie',
    'kopsu': 'kopi susu',
    'esteh': 'es teh',
    'aqua': 'air mineral',
}


FULL_MATCH = 0.7


def normalize(text: str) -> str:
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode().lower()
    text = re.sub(r'[^a-z0-9 ]+', ' ', text)
    words = [_SYNONYMS.get(word, word) for word in text.split()]
    return ' '.join(' '.join(words).split())


class Catalog:
    def __init__(self, context: ChatContext):
        self.context = context
        self.items: dict[str, MenuItem] = {}
        self.category_of: dict[str, Category] = {}
        for category in context.categories:
            for item in category.items:
                self.items[item.id] = item
                self.category_of[item.id] = category

    def get(self, menu_id: str) -> MenuItem | None:
        return self.items.get(menu_id)

    def ordered(self) -> list[MenuItem]:
        return [item for category in self.context.categories for item in category.items]

    def search(self, keyword: str | None = None, category: str | None = None) -> list[MenuItem]:
        items = self.ordered()
        if category:
            wanted = normalize(category)
            items = [item for item in items if wanted in normalize(self.category_of[item.id].name)]
        if not keyword:
            return items
        query = normalize(keyword)
        scored: list[tuple[float, int, MenuItem]] = []
        for position, item in enumerate(items):
            score = _match_score(query, normalize(item.name), normalize(item.description or ''))
            if score >= 0.6:
                scored.append((score, -position, item))
        # Cocok sebagian hanya dipakai bila tidak ada yang cocok penuh, supaya
        # "nasi goreng" tidak ikut memunculkan "Mie Goreng Jawa".
        if any(score >= FULL_MATCH for score, _, _ in scored):
            scored = [entry for entry in scored if entry[0] >= FULL_MATCH]
        scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [item for _, _, item in scored]


def _match_score(query: str, name: str, description: str) -> float:
    if query in name:
        return 1.0
    query_words = query.split()
    name_words = name.split()
    if not query_words:
        return 0.0
    # Toleran salah ketik: kata kueri cocok bila cukup mirip salah satu kata nama.
    word_scores = [
        max(
            (difflib.SequenceMatcher(None, word, candidate).ratio() for candidate in name_words),
            default=0.0,
        )
        for word in query_words
    ]
    matched = [score for score in word_scores if score >= 0.75]
    if len(matched) == len(query_words):
        return FULL_MATCH + 0.3 * (sum(matched) / len(matched))
    # Sebagian kata cocok ("es teh" -> "Teh Melati"); peringkat lebih rendah.
    if len(matched) * 2 >= len(query_words):
        return 0.6
    if all(word in description.split() for word in query_words):
        return 0.6
    return 0.0

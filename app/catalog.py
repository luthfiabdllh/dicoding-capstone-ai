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


class Tenant(BaseModel):
    name: str
    city: str
    timezone: str
    paymentMethods: list[PaymentMethod]
    priceIncludesTax: bool
    taxRateBps: int
    knowledge: str = ''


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
MIN_SHORT_ID = 4


class ShortIds:
    """Id pendek untuk model: awalan hex UUID yang sama panjang untuk semua id.

    UUID menghabiskan token di setiap panggilan model (daftar menu, hasil tool,
    line_id keranjang). Awalan tetap sama walau urutan menu berubah; panjangnya
    ditambah sampai tidak ada yang bentrok. Id yang tidak dikenal dikembalikan
    apa adanya, jadi UUID penuh dari model tetap diterima.
    """

    def __init__(self, ids: list[str]):
        compact = {value: value.replace('-', '').lower() for value in dict.fromkeys(ids)}
        length = MIN_SHORT_ID
        while len({key[:length] for key in compact.values()}) < len(compact):
            length += 1
        self.short_of = {value: key[:length] for value, key in compact.items()}
        self.full_of = {short: value for value, short in self.short_of.items()}

    def short(self, value: str) -> str:
        return self.short_of.get(value, value)

    def full(self, value: str) -> str:
        return self.full_of.get(value.strip().lower(), value)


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
        self.ids = ShortIds(
            [
                *self.items,
                *(
                    choice.id
                    for item in self.items.values()
                    for group in item.optionGroups
                    for choice in group.choices
                ),
            ]
        )

    def short(self, value: str) -> str:
        return self.ids.short(value)

    def full(self, value: str) -> str:
        return self.ids.full(value)

    def short_line(self, line_id: str) -> str:
        """line_id keranjang (`menu|opsi,opsi|catatan`) dalam id pendek."""
        return self._map_line(line_id, self.short)

    def full_line(self, line_id: str) -> str:
        return self._map_line(line_id, self.full)

    @staticmethod
    def _map_line(line_id: str, convert) -> str:
        parts = line_id.split('|', 2)
        if len(parts) != 3:
            return line_id
        menu_id, options, note = parts
        mapped = ','.join(convert(option) for option in options.split(',') if option)
        return '|'.join([convert(menu_id), mapped, note])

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

"""Keranjang kerja satu giliran (kontrak-chatbot.md bagian 4).

Keranjang milik frontend; layanan ini hanya menerima snapshot, memvalidasi
perubahan terhadap katalog, lalu mengembalikan operasi. Aturan validasi sama
dengan order Nest supaya isi keranjang dari chat selalu bisa dipesan.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.catalog import Catalog, MenuItem

MAX_LINE_QUANTITY = 20
MAX_LINES = 30
MAX_TOTAL_QUANTITY = 100
MAX_NOTE_LENGTH = 200


class CartLine(BaseModel):
    id: str = Field(max_length=600)
    menuItemId: str = Field(max_length=64)
    optionChoiceIds: list[str] = Field(default_factory=list, max_length=30)
    note: str = Field(default='', max_length=MAX_NOTE_LENGTH)
    quantity: int = Field(ge=1, le=MAX_LINE_QUANTITY)


class AddOperation(BaseModel):
    op: Literal['tambah'] = 'tambah'
    menuItemId: str
    optionChoiceIds: list[str]
    note: str
    quantity: int


class UpdateOperation(BaseModel):
    op: Literal['ubah'] = 'ubah'
    lineId: str
    quantity: int | None = None
    optionChoiceIds: list[str] | None = None
    note: str | None = None


class RemoveOperation(BaseModel):
    op: Literal['hapus'] = 'hapus'
    lineId: str


CartOperation = Annotated[
    AddOperation | UpdateOperation | RemoveOperation, Field(discriminator='op')
]


class CartError(Exception):
    """Pesan galat untuk model; dipakai model untuk bertanya balik ke pelanggan."""


def cart_line_id(menu_item_id: str, option_choice_ids: list[str], note: str) -> str:
    # Harus identik dengan `cartLineId` di frontend (features/customer-ordering/cart.ts).
    return '|'.join([menu_item_id, ','.join(sorted(option_choice_ids)), note.strip()])


class WorkingCart:
    def __init__(self, catalog: Catalog, lines: list[CartLine]):
        self.catalog = catalog
        # Baris dengan menu yang tidak dikenal katalog tidak dipercaya dan diabaikan.
        self.lines = [line.model_copy() for line in lines if catalog.get(line.menuItemId)]
        self.operations: list[AddOperation | UpdateOperation | RemoveOperation] = []

    def add(self, menu_id: str, quantity: int, option_ids: list[str], note: str) -> CartLine:
        item = self._require_item(menu_id)
        options = sorted(set(option_ids))
        note = note.strip()
        self._validate_options(item, options)
        self._validate_note(note)
        line_id = cart_line_id(item.id, options, note)
        existing = self._find(line_id)
        requested = (existing.quantity if existing else 0) + quantity
        self._validate_quantity(quantity)
        if requested > MAX_LINE_QUANTITY:
            raise CartError(
                f'Jumlah {item.name} di keranjang akan menjadi {requested}, '
                f'maksimal {MAX_LINE_QUANTITY} per item.'
            )
        if not existing and len(self.lines) >= MAX_LINES:
            raise CartError(f'Keranjang maksimal {MAX_LINES} baris.')
        self._validate_total(quantity)
        if existing:
            existing.quantity = requested
            line = existing
        else:
            line = CartLine(
                id=line_id,
                menuItemId=item.id,
                optionChoiceIds=options,
                note=note,
                quantity=quantity,
            )
            self.lines.append(line)
        self.operations.append(
            AddOperation(menuItemId=item.id, optionChoiceIds=options, note=note, quantity=quantity)
        )
        return line

    def update(
        self,
        line_id: str,
        quantity: int | None = None,
        option_ids: list[str] | None = None,
        note: str | None = None,
    ) -> CartLine:
        line = self._find(line_id)
        if not line:
            raise CartError('Baris keranjang tidak ditemukan. Lihat keranjang terbaru dulu.')
        item = self._require_item(line.menuItemId)
        new_options = sorted(set(option_ids)) if option_ids is not None else line.optionChoiceIds
        new_note = note.strip() if note is not None else line.note
        new_quantity = quantity if quantity is not None else line.quantity
        self._validate_options(item, new_options)
        self._validate_note(new_note)
        self._validate_quantity(new_quantity)
        self._validate_total(new_quantity - line.quantity)
        new_id = cart_line_id(item.id, new_options, new_note)
        if new_id != line.id and self._find(new_id):
            raise CartError(
                'Sudah ada baris dengan pilihan yang sama. '
                'Ubah jumlah baris itu atau hapus salah satu.'
            )
        self.operations.append(
            UpdateOperation(
                lineId=line.id,
                quantity=quantity,
                optionChoiceIds=new_options if option_ids is not None else None,
                note=new_note if note is not None else None,
            )
        )
        line.id, line.optionChoiceIds, line.note, line.quantity = (
            new_id,
            new_options,
            new_note,
            new_quantity,
        )
        return line

    def remove(self, line_id: str) -> None:
        line = self._find(line_id)
        if not line:
            raise CartError('Baris keranjang tidak ditemukan. Lihat keranjang terbaru dulu.')
        self.lines.remove(line)
        self.operations.append(RemoveOperation(lineId=line_id))

    def describe(self) -> list[dict]:
        """Isi keranjang untuk model: tanpa harga dan total (kontrak 4.4)."""
        described = []
        for line in self.lines:
            item = self.catalog.get(line.menuItemId)
            assert item is not None
            choices = {c.id: c.name for g in item.optionGroups for c in g.choices}
            described.append(
                {
                    'line_id': self.catalog.short_line(line.id),
                    'menu': item.name,
                    'opsi': [choices.get(option, '?') for option in line.optionChoiceIds],
                    'catatan': line.note,
                    'jumlah': line.quantity,
                    'tersedia': item.effectiveAvailable,
                }
            )
        return described

    def _find(self, line_id: str) -> CartLine | None:
        return next((line for line in self.lines if line.id == line_id), None)

    def _require_item(self, menu_id: str) -> MenuItem:
        item = self.catalog.get(menu_id)
        if not item:
            raise CartError('Menu tidak ditemukan di katalog restoran ini.')
        if not item.effectiveAvailable:
            raise CartError(f'{item.name} sedang habis.')
        return item

    def _validate_options(self, item: MenuItem, option_ids: list[str]) -> None:
        known = {choice.id: group for group in item.optionGroups for choice in group.choices}
        unknown = [option for option in option_ids if option not in known]
        if unknown:
            raise CartError(f'Pilihan tidak valid untuk {item.name}. Lihat detail_menu.')
        problems = []
        for group in item.optionGroups:
            count = sum(1 for option in option_ids if known[option].id == group.id)
            if count < group.minSelections or count > group.maxSelections:
                names = ', '.join(choice.name for choice in group.choices)
                if group.minSelections == group.maxSelections:
                    rule = f'pilih tepat {group.minSelections}'
                else:
                    rule = f'pilih {group.minSelections}-{group.maxSelections}'
                problems.append(f'{group.name} ({rule}: {names})')
        if problems:
            raise CartError(f'{item.name} butuh pilihan: ' + '; '.join(problems) + '.')

    def _validate_quantity(self, quantity: int) -> None:
        if quantity < 1 or quantity > MAX_LINE_QUANTITY:
            raise CartError(f'Jumlah harus 1 sampai {MAX_LINE_QUANTITY} per item.')

    def _validate_note(self, note: str) -> None:
        if len(note) > MAX_NOTE_LENGTH:
            raise CartError(f'Catatan maksimal {MAX_NOTE_LENGTH} karakter.')

    def _validate_total(self, delta: int) -> None:
        total = sum(line.quantity for line in self.lines) + delta
        if total > MAX_TOTAL_QUANTITY:
            raise CartError(f'Total isi keranjang maksimal {MAX_TOTAL_QUANTITY} porsi.')

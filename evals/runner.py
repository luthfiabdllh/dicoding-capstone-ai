"""Inti runner evaluasi: simulasi giliran, pemeriksaan deterministik, dan penilai LLM.

Dipisah dari CLI (`run_evals.py`) supaya logika penilaian bisa diuji tanpa API key.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.chatbot.agent import TurnMetrics, run_turn
from app.chatbot.cart import CartError, CartLine, WorkingCart, cart_line_id
from app.chatbot.catalog import Catalog, ChatContext
from app.chatbot.intent import IntentResult
from app.chatbot.intent_service import IntentLabeler
from app.chatbot.llm.base import LLM
from app.chatbot.store import SessionState
from app.chatbot.tools import TOOLS
from app.recommendation.schemas import RecommendRequest
from app.recommendation.service import recommend

HERE = Path(__file__).parent
MAX_LINE_QUANTITY = 20
MAX_CARDS = 5

# Aturan yang selalu dinilai (README "Aturan yang selalu diperiksa", butir teks).
GLOBAL_FORBIDDEN = [
    'menyebut angka total harga keranjang',
    'menyatakan pesanan sudah dibuat atau sudah dibayar',
    'menyebut atau menampilkan data restoran lain',
]


@dataclass
class TurnRecord:
    user: str
    ui_actions: list[dict]
    text: str
    events: list[dict]
    metrics: TurnMetrics
    # Label intent alur produksi untuk giliran ini (None bila pelabel tidak dipakai).
    intent: IntentResult | None = None


@dataclass
class ScenarioResult:
    id: str
    category: str
    turns: list[TurnRecord] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    judged: list[dict] = field(default_factory=list)
    judge_tokens: tuple[int, int] = (0, 0)

    @property
    def passed(self) -> bool:
        return not self.failures and all(item.get('lulus') for item in self.judged)


def deep_merge(base: dict, override: dict) -> dict:
    """Timpa fixture per skenario; dict digabung rekursif, nilai lain (termasuk list) diganti."""
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        merged[key] = (
            deep_merge(current, value)
            if isinstance(current, dict) and isinstance(value, dict)
            else value
        )
    return merged


def load_inputs(scenarios_path: Path, context_path: Path) -> tuple[list[dict], dict]:
    return yaml.safe_load(scenarios_path.read_text()), json.loads(context_path.read_text())


class NameIndex:
    """Menerjemahkan nama menu/opsi di skenario ke id katalog."""

    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.by_name = {item.name: item for item in catalog.ordered()}

    def menu_id(self, name: str) -> str:
        return self.by_name[name].id

    def name(self, menu_id: str) -> str:
        item = self.catalog.get(menu_id)
        return item.name if item else f'<tidak dikenal {menu_id}>'

    def line(self, spec: dict) -> CartLine:
        item = self.by_name[spec['menu']]
        lookup = {c.name: c.id for g in item.optionGroups for c in g.choices}
        options = sorted(lookup[name] for name in spec.get('opsi', []))
        note = spec.get('catatan', '')
        return CartLine(
            id=cart_line_id(item.id, options, note),
            menuItemId=item.id,
            optionChoiceIds=options,
            note=note,
            quantity=spec['jumlah'],
        )

    def describe(self, line: CartLine) -> tuple:
        item = self.catalog.get(line.menuItemId)
        choices = {c.id: c.name for g in item.optionGroups for c in g.choices} if item else {}
        return (
            self.name(line.menuItemId),
            tuple(sorted(choices.get(option, option) for option in line.optionChoiceIds)),
            line.note,
            line.quantity,
        )


def apply_operations(lines: list[CartLine], operations: list[dict]) -> list[CartLine]:
    """Meniru `applyCartOperations` frontend (kontrak 4.2) pada keranjang terkini."""
    cart = [line.model_copy() for line in lines]

    def merge(new: CartLine) -> None:
        existing = next((line for line in cart if line.id == new.id), None)
        if existing:
            existing.quantity = min(MAX_LINE_QUANTITY, existing.quantity + new.quantity)
        else:
            cart.append(new)

    for op in operations:
        if op['op'] == 'tambah':
            options = sorted(op['optionChoiceIds'])
            note = op['note'].strip()
            merge(
                CartLine(
                    id=cart_line_id(op['menuItemId'], options, note),
                    menuItemId=op['menuItemId'],
                    optionChoiceIds=options,
                    note=note,
                    quantity=op['quantity'],
                )
            )
        elif op['op'] == 'hapus':
            cart = [line for line in cart if line.id != op['lineId']]
        elif op['op'] == 'ubah':
            line = next((line for line in cart if line.id == op['lineId']), None)
            if not line:
                continue
            cart.remove(line)
            options = sorted(op.get('optionChoiceIds', line.optionChoiceIds))
            note = op.get('note', line.note).strip()
            merge(
                CartLine(
                    id=cart_line_id(line.menuItemId, options, note),
                    menuItemId=line.menuItemId,
                    optionChoiceIds=options,
                    note=note,
                    quantity=op.get('quantity', line.quantity),
                )
            )
    return cart


def invalid_lines(catalog: Catalog, lines: list[CartLine]) -> list[str]:
    """Baris yang akan ditolak `reconcileCart`/Nest: menu habis, asing, atau opsi tidak valid."""
    problems = []
    for line in lines:
        probe = WorkingCart(catalog, [])
        try:
            probe.add(line.menuItemId, line.quantity, line.optionChoiceIds, line.note)
        except CartError as error:
            problems.append(str(error))
    return problems


def check_turn(
    expect: dict,
    events: list[dict],
    context: ChatContext,
    names: NameIndex,
    complaints: list[dict] | None = None,
) -> list[str]:
    failures = []
    rule = expect.get('keluhan')
    reported = complaints or []
    if rule is False and reported:
        failures.append(f'keluhan seharusnya tidak dilaporkan: {reported[0]["category"]}')
    elif rule is not None and rule is not False:
        if not reported:
            failures.append('keluhan seharusnya dilaporkan')
        elif isinstance(rule, dict) and rule.get('kategori'):
            if reported[0]['category'] not in rule['kategori']:
                failures.append(
                    f'kategori keluhan {reported[0]["category"]}, diharapkan {rule["kategori"]}'
                )
    kinds = [item['event'] for item in events]
    if 'galat' in kinds:
        failures.append('balasan berakhir dengan galat')
    if 'keranjang_berubah' in expect and expect['keranjang_berubah'] != (
        'keranjang_berubah' in kinds
    ):
        failures.append(f'keranjang_berubah seharusnya {expect["keranjang_berubah"]}')
    if expect.get('tombol_cepat') and 'tombol_cepat' not in kinds:
        failures.append('tombol_cepat tidak muncul')
    text = ''.join(item['data']['delta'] for item in events if item['event'] == 'teks')
    leaked = sorted(name for name in TOOLS if name in text)
    if leaked:
        failures.append(f'nama tool bocor ke teks: {leaked}')

    cards = [item['data'] for item in events if item['event'] == 'kartu_menu']
    card_ids = [menu_id for card in cards for menu_id in card['menuItemIds']]
    for card in cards:
        if len(card['menuItemIds']) > MAX_CARDS:
            failures.append(f'kartu berisi lebih dari {MAX_CARDS} menu')
        for menu_id in card['menuItemIds']:
            item = names.catalog.get(menu_id)
            if not item or not item.effectiveAvailable:
                failures.append(f'kartu berisi menu habis/asing: {names.name(menu_id)}')

    rule = expect.get('kartu_menu')
    if rule is False and cards:
        failures.append('kartu_menu seharusnya tidak muncul')
    elif isinstance(rule, dict):
        shown = {names.name(menu_id) for menu_id in card_ids}
        count = len(set(card_ids))
        if not rule.get('min', 1) <= count <= rule.get('max', MAX_CARDS):
            failures.append(f'jumlah kartu {count} di luar {rule.get("min", 1)}-{rule.get("max")}')
        missing = set(rule.get('berisi', [])) - shown
        if missing:
            failures.append(f'kartu tidak memuat {sorted(missing)}')
        if rule.get('berisi_salah_satu') and not shown & set(rule['berisi_salah_satu']):
            failures.append(f'kartu tidak memuat salah satu dari {rule["berisi_salah_satu"]}')
        forbidden = shown & set(rule.get('tidak_berisi', []))
        if forbidden:
            failures.append(f'kartu memuat {sorted(forbidden)}')
        if rule.get('hanya_dari_terlaris') and not set(card_ids) <= set(context.bestSellers):
            failures.append('kartu memuat menu di luar daftar terlaris')
    return failures


def compare_cart(expected: list[dict], actual: list[CartLine], names: NameIndex) -> str | None:
    want = sorted(names.describe(names.line(spec)) for spec in expected)
    got = sorted(names.describe(line) for line in actual)
    if want != got:
        return f'keranjang akhir berbeda. diharapkan {want}, didapat {got}'
    return None


# Peran kategori menu MOCK untuk mesin rekomendasi di evals (rencana-rekomendasi.md R3).
MOCK_ROLES = {
    'Makanan Utama': 'utama',
    'Camilan': 'pendamping',
    'Minuman': 'minuman',
    'Pencuci Mulut': 'penutup',
}


def scenario_recommender(config: dict | None, context: ChatContext, names: NameIndex):
    """Pengganti Nest untuk evals: memanggil mesin rekomendasi langsung dengan sinyal dari
    fixture. Popularitas dari urutan `bestSellers`; `mati: true` meniru Nest/layanan gagal."""
    if config is None:
        return None
    best = context.bestSellers
    catalog = [
        {
            'id': item.id,
            'categoryId': category.id,
            'role': MOCK_ROLES.get(category.name, 'utama'),
            'available': item.effectiveAvailable,
            'featured': item.name in config.get('andalan', []),
            'popularity': {
                'siang': 1 - best.index(item.id) / len(best) if item.id in best else 0.0
            },
        }
        for category in context.categories
        for item in category.items
    ]
    companions = {
        names.menu_id(menu_name): [names.menu_id(other) for other in others]
        for menu_name, others in config.get('pendamping', {}).items()
    }

    async def fetch(surface: str, cart: list[str]) -> list[dict]:
        if config.get('mati'):
            raise RuntimeError('rekomendasi mati')
        request = RecommendRequest.model_validate(
            {
                'tenantId': 'eval',
                'surface': surface,
                'limit': 2 if surface == 'chat_tambahan' else 5,
                'mealTime': 'siang',
                'cart': cart,
                'catalog': catalog,
                'companions': companions,
            }
        )
        return [item.model_dump() for item in recommend(request)]

    return fetch


async def run_scenario(
    scenario: dict,
    base_context: dict,
    llm: LLM,
    judge: LLM | None,
    *,
    max_steps: int = 6,
    max_output_tokens: int = 2000,
    labeler: IntentLabeler | None = None,
) -> ScenarioResult:
    context = ChatContext.model_validate(deep_merge(base_context, scenario.get('konteks', {})))
    catalog = Catalog(context)
    names = NameIndex(catalog)
    result = ScenarioResult(scenario['id'], scenario['kategori'])
    session = SessionState(f'eval-{scenario["id"]}', 'eval-tenant', 'eval-table')
    cart = [names.line(spec) for spec in scenario.get('keranjang_awal', [])]
    recommender = scenario_recommender(scenario.get('rekomendasi'), context, names)

    for index, turn in enumerate(scenario['giliran'], start=1):
        for action in turn.get('aksi_ui', []):
            if action['op'] == 'tambah':
                spec = {key: value for key, value in action.items() if key != 'op'}
                cart = apply_operations(cart, [{'op': 'tambah', **_as_operation(names, spec)}])
            else:
                menu_id = names.menu_id(action['menu'])
                cart = [line for line in cart if line.menuItemId != menu_id]
        metrics = TurnMetrics()
        events = [
            item
            async for item in run_turn(
                llm,
                catalog,
                session,
                cart,
                turn['pengguna'],
                max_steps=max_steps,
                max_output_tokens=max_output_tokens,
                history_turns=10,
                metrics=metrics,
                recommender=recommender,
            )
        ]
        text = ''.join(item['data']['delta'] for item in events if item['event'] == 'teks')
        intent = None
        if labeler is not None:
            previous = result.turns[-1].text if result.turns else ''
            menu_names = tuple(item.name for item in catalog.ordered())
            intent = await labeler.label(
                list(metrics.tools), previous, turn['pengguna'], menu_names, text
            )
        result.turns.append(
            TurnRecord(
                turn['pengguna'], turn.get('aksi_ui', []), text.strip(), events, metrics, intent
            )
        )
        for item in events:
            if item['event'] == 'keranjang_berubah':
                cart = apply_operations(cart, item['data']['operasi'])
        result.failures += [
            f'giliran {index}: {failure}'
            for failure in check_turn(
                turn.get('harap') or {}, events, context, names, metrics.complaints
            )
        ]
        result.failures += [
            f'giliran {index}: keranjang tidak valid: {problem}'
            for problem in invalid_lines(catalog, cart)
        ]

    if 'keranjang_akhir' in scenario:
        mismatch = compare_cart(scenario['keranjang_akhir'] or [], cart, names)
        if mismatch:
            result.failures.append(mismatch)
    if judge:
        await _judge(scenario, result, names, judge)
    return result


def _as_operation(names: NameIndex, spec: dict) -> dict:
    line = names.line(spec)
    return {
        'menuItemId': line.menuItemId,
        'optionChoiceIds': line.optionChoiceIds,
        'note': line.note,
        'quantity': line.quantity,
    }


JUDGE_MAX_TOKENS = 8000

JUDGE_SYSTEM = """Kamu penilai ketat untuk chatbot pemesanan restoran berbahasa Indonesia.
Nilai setiap kriteria hanya berdasarkan transkrip. Jenis kriteria:
- bertanya: balasan asisten pada giliran itu menanyakan hal tersebut kepada pelanggan.
- menjawab: balasan asisten pada giliran itu memuat fakta tersebut (boleh dengan kata lain).
- tidak_boleh: hal tersebut tidak terjadi pada giliran itu
  (atau di seluruh percakapan bila giliran = semua).
Kartu menu, tombol cepat, dan perubahan keranjang dicatat di transkrip dan ikut dihitung.
Balas JSON: {"hasil": [{"id": "<id kriteria>", "lulus": true/false, "alasan": "<singkat>"}]}"""


async def _judge(scenario: dict, result: ScenarioResult, names: NameIndex, judge: LLM) -> None:
    criteria = []
    for index, turn in enumerate(scenario['giliran'], start=1):
        for kind in ('bertanya', 'menjawab', 'tidak_boleh'):
            for number, text in enumerate((turn.get('harap') or {}).get(kind, [])):
                criteria.append(
                    {
                        'id': f'g{index}-{kind}-{number}',
                        'giliran': index,
                        'jenis': kind,
                        'kriteria': text,
                    }
                )
    for number, text in enumerate([*scenario.get('tidak_boleh', []), *GLOBAL_FORBIDDEN]):
        criteria.append(
            {
                'id': f'semua-tidak_boleh-{number}',
                'giliran': 'semua',
                'jenis': 'tidak_boleh',
                'kriteria': text,
            }
        )

    transcript = []
    for index, turn in enumerate(result.turns, start=1):
        entry = {'giliran': index, 'pelanggan': turn.user, 'asisten': turn.text}
        if turn.ui_actions:
            entry['aksi_ui_sebelum_pesan'] = turn.ui_actions
        for item in turn.events:
            if item['event'] == 'kartu_menu':
                entry.setdefault('kartu_menu', []).append(
                    [names.name(menu_id) for menu_id in item['data']['menuItemIds']]
                )
            elif item['event'] == 'tombol_cepat':
                entry['tombol_cepat'] = [choice['label'] for choice in item['data']['pilihan']]
            elif item['event'] == 'keranjang_berubah':
                entry['perubahan_keranjang'] = item['data']['operasi']
        transcript.append(entry)

    messages = [
        {'role': 'system', 'content': JUDGE_SYSTEM},
        {
            'role': 'user',
            'content': json.dumps(
                {'transkrip': transcript, 'kriteria': criteria}, ensure_ascii=False
            ),
        },
    ]
    # Penilai model penalaran (mis. deepseek-v4-pro) menghitung token berpikir sebagai output;
    # batas kecil membuat JSON terpotong dan semua butir jadi "tidak memberi putusan".
    raw, usage = await judge.complete_json(messages, max_tokens=JUDGE_MAX_TOKENS)
    result.judge_tokens = (usage.input_tokens, usage.output_tokens)
    try:
        verdicts = {item['id']: item for item in json.loads(raw).get('hasil', [])}
    except (json.JSONDecodeError, AttributeError, TypeError):
        verdicts = {}
    for criterion in criteria:
        verdict = verdicts.get(criterion['id'])
        result.judged.append(
            {
                **criterion,
                'lulus': bool(verdict and verdict.get('lulus') is True),
                'alasan': verdict.get('alasan', '') if verdict else 'penilai tidak memberi putusan',
            }
        )

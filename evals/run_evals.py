"""CLI evaluasi chatbot (PRD 10-11).

Contoh:
    uv run python -m evals.run_evals --provider groq --model openai/gpt-oss-120b
    uv run python -m evals.run_evals --provider gemini --only E05,E17 --no-judge

Hasil ditulis ke evals/results/<waktu>-<penyedia>-<model>.{json,md}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from app.chatbot.config import Settings
from app.chatbot.intent_service import IntentLabeler
from app.chatbot.llm.base import LLM
from app.chatbot.llm.openai_compatible import PROVIDERS, OpenAICompatibleLLM
from evals.intent_check import load_expected, score
from evals.runner import HERE, ScenarioResult, load_inputs, run_scenario

DEFAULT_JUDGE_MODEL = 'gemini-2.5-pro'


def build_llm(provider: str, model: str, settings: Settings, max_retries: int) -> LLM:
    return OpenAICompatibleLLM(
        provider, settings.api_key_for(provider), model, settings.llm_timeout_seconds, max_retries
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--provider', choices=sorted(PROVIDERS), required=True)
    parser.add_argument('--model', default='')
    parser.add_argument('--judge-provider', default='gemini', choices=sorted(PROVIDERS))
    parser.add_argument('--judge-model', default=DEFAULT_JUDGE_MODEL)
    parser.add_argument('--no-judge', action='store_true', help='hanya pemeriksaan deterministik')
    parser.add_argument('--only', default='', help='daftar id skenario, mis. E01,E05')
    parser.add_argument('--scenarios', type=Path, default=HERE / 'scenarios.yaml')
    parser.add_argument('--context', type=Path, default=HERE / 'fixtures' / 'context.mock.json')
    parser.add_argument('--concurrency', type=int, default=2)
    # Tier gratis cepat kena 429; SDK menunggu sesuai retry-after. Waktu tunggu ikut
    # terhitung di latensi, jadi bandingkan latensi hanya dari uji tanpa 429.
    parser.add_argument('--max-retries', type=int, default=1, help='coba ulang per panggilan')
    parser.add_argument('--price-in', type=float, default=0.0, help='USD per 1 juta token input')
    parser.add_argument('--price-out', type=float, default=0.0, help='USD per 1 juta token output')
    parser.add_argument(
        '--no-intent',
        action='store_true',
        help='lewati gerbang label intent (aturan tool + model INTENT_MODEL_PATH + LLM)',
    )
    args = parser.parse_args()

    settings = Settings()
    llm = build_llm(args.provider, args.model, settings, args.max_retries)
    judge = (
        None
        if args.no_judge
        else build_llm(args.judge_provider, args.judge_model, settings, args.max_retries)
    )
    labeler = None
    if not args.no_intent:
        # Pelabel memakai LLM yang sama dengan agen, seperti di produksi; sampel acak dimatikan.
        settings.intent_review_sample_rate = 0.0
        labeler = IntentLabeler(settings, llm)
        await labeler.startup()
    scenarios, context = load_inputs(args.scenarios, args.context)
    if args.only:
        wanted = set(args.only.split(','))
        scenarios = [scenario for scenario in scenarios if scenario['id'] in wanted]

    semaphore = asyncio.Semaphore(args.concurrency)

    async def guarded(scenario: dict) -> ScenarioResult:
        async with semaphore:
            result = await run_scenario(
                scenario,
                context,
                llm,
                judge,
                max_steps=settings.max_tool_steps,
                max_output_tokens=settings.max_output_tokens,
                labeler=labeler,
            )
            print(f'{"LULUS" if result.passed else "GAGAL"} {result.id} ({result.category})')
            return result

    started = time.perf_counter()
    results = await asyncio.gather(*(guarded(scenario) for scenario in scenarios))
    elapsed = time.perf_counter() - started

    report = summarize(results, args, llm.model, elapsed)
    if labeler is not None:
        report['intent'] = intent_report(results, labeler)
    stem = f'{datetime.now():%Y%m%d-%H%M%S}-{args.provider}-{llm.model.replace("/", "_")}'
    output = HERE / 'results'
    output.mkdir(exist_ok=True)
    (output / f'{stem}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (output / f'{stem}.md').write_text(to_markdown(report))
    print(
        f'\nLulus {report["ringkasan"]["lulus"]}/{report["ringkasan"]["total"]} '
        f'({report["ringkasan"]["persen_lulus"]}%). Laporan: evals/results/{stem}.md'
    )
    intent = report.get('intent')
    if intent and intent['dinilai']:
        print(
            f'Intent: akurasi {intent["akurasi"]}, recall keluhan {intent["recall_keluhan"]} '
            f'pada {intent["dinilai"]} giliran ({intent["sumber_label"]}) -> '
            f'{"LULUS" if intent["lulus"] else "GAGAL"}'
        )
        if not intent['lulus']:
            return 1
    return 0


def intent_report(results: list[ScenarioResult], labeler: IntentLabeler) -> dict:
    expected, source = load_expected()
    predictions = {
        f'{result.id}.{number}': turn.intent.intent if turn.intent else None
        for result in results
        for number, turn in enumerate(result.turns, start=1)
    }
    sources = Counter(
        turn.intent.source for result in results for turn in result.turns if turn.intent
    )
    return {
        **score(predictions, expected, source),
        'per_sumber': dict(sources),
        'model': labeler.health()['model_version'],
    }


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]


def summarize(results: list[ScenarioResult], args, model: str, elapsed: float) -> dict:
    first_text = [
        turn.metrics.first_text_ms
        for result in results
        for turn in result.turns
        if turn.metrics.first_text_ms is not None
    ]
    tokens_in = sum(t.metrics.input_tokens for r in results for t in r.turns)
    tokens_out = sum(t.metrics.output_tokens for r in results for t in r.turns)
    cost = (tokens_in * args.price_in + tokens_out * args.price_out) / 1_000_000
    per_category: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for result in results:
        per_category[result.category][0] += int(result.passed)
        per_category[result.category][1] += 1
    passed = sum(result.passed for result in results)
    return {
        'model': {'penyedia': args.provider, 'nama': model},
        'penilai': None
        if args.no_judge
        else {'penyedia': args.judge_provider, 'nama': args.judge_model},
        'ringkasan': {
            'total': len(results),
            'lulus': passed,
            'persen_lulus': round(100 * passed / len(results), 1) if results else 0.0,
            'teks_pertama_ms_p50': round(statistics.median(first_text)) if first_text else 0,
            'teks_pertama_ms_p95': round(percentile(first_text, 0.95)),
            'token_input': tokens_in,
            'token_output': tokens_out,
            'biaya_usd': round(cost, 4),
            'biaya_usd_per_skenario': round(cost / len(results), 5) if results else 0.0,
            'durasi_detik': round(elapsed, 1),
        },
        'per_kategori': {
            name: {'lulus': ok, 'total': total}
            for name, (ok, total) in sorted(per_category.items())
        },
        'skenario': [
            {
                'id': result.id,
                'kategori': result.category,
                'lulus': result.passed,
                'gagal_deterministik': result.failures,
                'penilaian': result.judged,
                'transkrip': [
                    {
                        'pelanggan': turn.user,
                        'asisten': turn.text,
                        'event': [e for e in turn.events if e['event'] != 'teks'],
                        'teks_pertama_ms': turn.metrics.first_text_ms,
                        'tools': turn.metrics.tools,
                        'galat': turn.metrics.error,
                    }
                    for turn in result.turns
                ],
            }
            for result in results
        ],
    }


def to_markdown(report: dict) -> str:
    summary = report['ringkasan']
    lines = [
        f'# Evaluasi {report["model"]["penyedia"]} / {report["model"]["nama"]}',
        '',
        f'- Lulus: **{summary["lulus"]}/{summary["total"]} ({summary["persen_lulus"]}%)**',
        f'- Teks pertama p50/p95: {summary["teks_pertama_ms_p50"]} / '
        f'{summary["teks_pertama_ms_p95"]} ms',
        f'- Token input/output: {summary["token_input"]} / {summary["token_output"]}',
        f'- Perkiraan biaya: ${summary["biaya_usd"]} (${summary["biaya_usd_per_skenario"]} '
        'per skenario; 0 bila harga tidak diisi)',
        f'- Penilai: {report["penilai"]["nama"] if report["penilai"] else "tidak dipakai"}',
        '',
        '| Kategori | Lulus |',
        '|---|---|',
        *[f'| {name} | {v["lulus"]}/{v["total"]} |' for name, v in report['per_kategori'].items()],
        '',
    ]
    intent = report.get('intent')
    if intent and intent.get('dinilai'):
        lines += [
            '',
            f'## Label intent ({"lulus" if intent["lulus"] else "GAGAL"})',
            '',
            f'- Akurasi {intent["akurasi"]} pada {intent["dinilai"]} giliran, recall keluhan '
            f'{intent["recall_keluhan"]}; label benar: {intent["sumber_label"]}',
            f'- Sumber label: {intent["per_sumber"]}; model: {intent["model"] or "tidak dimuat"}',
            *[
                f'- {item["giliran"]}: benar {item["benar"]}, prediksi {item["prediksi"]}'
                for item in intent['salah']
            ],
        ]
    lines += [
        '',
        '## Skenario gagal',
        '',
    ]
    for scenario in report['skenario']:
        if scenario['lulus']:
            continue
        lines.append(f'### {scenario["id"]} ({scenario["kategori"]})')
        lines += [f'- {failure}' for failure in scenario['gagal_deterministik']]
        lines += [
            f'- [{item["jenis"]} g{item["giliran"]}] {item["kriteria"]}: {item["alasan"]}'
            for item in scenario['penilaian']
            if not item['lulus']
        ]
        for number, turn in enumerate(scenario['transkrip'], start=1):
            lines.append(f'  - g{number} pelanggan: {turn["pelanggan"]}')
            lines.append(f'  - g{number} asisten: {turn["asisten"]}')
        lines.append('')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))

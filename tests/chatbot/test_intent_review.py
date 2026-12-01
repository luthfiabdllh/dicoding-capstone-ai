"""Validasi mingguan Fase V: sampel, penggabungan pelabel, akurasi, dan kriteria lepas beta."""

import csv
import json
from datetime import datetime

import pytest

from scripts import intent_review


def _read(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def _write(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(intent_review, 'WORK_ROOT', tmp_path / 'validasi')
    monkeypatch.setattr(intent_review, 'HISTORY_PATH', tmp_path / 'riwayat.json')
    monkeypatch.setattr(intent_review, 'SUMMARY_PATH', tmp_path / 'ringkasan.md')
    monkeypatch.setattr(intent_review, 'REPO_ROOT', tmp_path)
    return tmp_path


def queue(count_random=70, count_hard=10):
    rows = []
    for index in range(count_random + count_hard):
        hard = index >= count_random
        rows.append(
            {
                'id': index + 1,
                'tenant_id': 'tenant',
                'session_id': f'sesi-{index % 20}',
                'reason': 'sulit' if hard else 'acak',
                'previous': '',
                # Pesan unik agar pelabel uji bisa mencocokkan baris.
                'message': f'pesan {index}',
                'intent': 'keluhan' if index % 10 == 0 else 'pemesanan',
                'intent_source': 'llm' if hard else 'aturan',
                'model_intent': 'tanya_menu' if hard else None,
                'model_confidence': 0.4 if hard else None,
                'llm_intent': 'pemesanan' if hard else None,
            }
        )
    return rows


def label_all(directory, decide):
    for labeler in (1, 2):
        path = directory / f'pelabel_{labeler}.csv'
        rows = _read(path)
        for row in rows:
            row['label'] = decide(labeler, row['pesan_pelanggan'])
        _write(path, rows, intent_review.LABELER_COLUMNS)


def test_week_range_uses_restaurant_timezone():
    start, end = intent_review.week_range('2026-W49', 'Asia/Jakarta')
    assert start.isoformat() == '2026-11-30T00:00:00+07:00'
    assert (end - start).days == 7
    assert start < datetime.fromisoformat('2026-11-30T00:30:00+07:00') < end


def test_sample_prefers_random_rows_and_hides_production_labels(workspace):
    intent_review.prepare('2026-W49', queue(), random_count=60, hard_count=5, force=False)
    directory = workspace / 'validasi' / '2026-W49'
    sample = _read(directory / 'sampel.csv')
    assert [row['alasan'] for row in sample].count('acak') == 60
    assert [row['alasan'] for row in sample].count('sulit') == 5
    labeler = _read(directory / 'pelabel_1.csv')
    assert list(labeler[0]) == intent_review.LABELER_COLUMNS
    assert 'pemesanan' not in json.dumps(labeler)
    # Sampel berulang untuk minggu yang sama.
    again = intent_review.choose_sample(queue(), '2026-W49', 60, 5)
    assert [row['id'] for row in again] == [int(row['id']) for row in sample]
    with pytest.raises(SystemExit):
        intent_review.prepare('2026-W49', queue(), 60, 5, force=False)


def test_merge_scores_production_labels_and_beta_criteria(workspace):
    for week in ('2026-W49', '2026-W50'):
        intent_review.prepare(week, queue(), random_count=70, hard_count=10, force=False)
        directory = workspace / 'validasi' / week
        production = {
            row['pesan']: row['label_produksi'] for row in _read(directory / 'sampel.csv')
        }

        def decide(labeler, message, production=production):
            number = int(message.split()[-1])
            # Pelabel 2 berbeda pada satu pesan; label produksi salah pada 3 pesan acak.
            if labeler == 2 and number == 1:
                return 'tanya_menu'
            if number in (2, 3, 4):
                return 'info_resto'
            return production[message]

        label_all(directory, decide)
        result = intent_review.merge(week)

    assert result['acak']['jumlah'] == 69  # satu baris acak belum disepakati
    assert result['acak']['akurasi'] == pytest.approx(66 / 69, abs=0.001)
    assert result['acak']['ci95'][0] < result['acak']['akurasi'] < result['acak']['ci95'][1]
    assert result['recall_keluhan'] == 1.0
    assert result['per_sumber']['llm']['akurasi'] == 1.0
    assert result['sulit_model_saja'] == 0.0
    assert result['lulus'] is True
    assert intent_review.beta_ready(json.loads((workspace / 'riwayat.json').read_text()))
    summary = (workspace / 'ringkasan.md').read_text()
    assert 'Siap lepas beta: **ya**' in summary and 'pesan 1' not in summary

    diffs = _read(workspace / 'validasi' / '2026-W50' / 'perbedaan.csv')
    assert [row['pesan'] for row in diffs] == ['pesan 1']


def test_beta_needs_consecutive_passing_weeks():
    assert not intent_review.beta_ready({'2026-W49': {'lulus': True}})
    assert not intent_review.beta_ready({'2026-W49': {'lulus': True}, '2026-W50': {'lulus': False}})
    assert intent_review.beta_ready(
        {'2026-W48': {'lulus': False}, '2026-W49': {'lulus': True}, '2026-W50': {'lulus': True}}
    )


def test_too_few_random_rows_cannot_pass():
    result = {'acak': {'akurasi': 1.0, 'jumlah': 20}, 'recall_keluhan': 1.0}
    assert not intent_review.passes(result)


def test_export_collects_final_labels_with_sessions(workspace):
    intent_review.prepare('2026-W49', queue(), random_count=10, hard_count=0, force=False)
    directory = workspace / 'validasi' / '2026-W49'
    label_all(directory, lambda labeler, message: 'pemesanan')
    intent_review.merge('2026-W49')
    output = workspace / 'nyata.csv'
    assert intent_review.export_real(output) == 10
    rows = _read(output)
    assert set(rows[0]) == {'sebelumnya', 'pesan', 'label', 'sesi', 'minggu'}
    assert {row['minggu'] for row in rows} == {'2026-W49'}

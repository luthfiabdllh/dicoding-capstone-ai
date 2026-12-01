import csv

import pytest

from scripts import intent_labeling
from scripts.build_intent_data import TEST_COLUMNS


def _write(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _read(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    test_path = tmp_path / 'uji.csv'
    rows = [
        {'id': 'E01.1', 'sebelumnya': '', 'pesan': 'halo', 'label_draf': 'sapaan_penutup'},
        {'id': 'E02.1', 'sebelumnya': '', 'pesan': 'soto 1', 'label_draf': 'pemesanan'},
        {'id': 'T01', 'sebelumnya': '', 'pesan': 'lama banget', 'label_draf': 'keluhan'},
    ]
    _write(test_path, [{c: r.get(c, '') for c in TEST_COLUMNS} for r in rows], TEST_COLUMNS)
    work = tmp_path / 'pelabelan'
    monkeypatch.setattr(intent_labeling, 'TEST_PATH', test_path)
    monkeypatch.setattr(intent_labeling, 'WORK_DIR', work)
    monkeypatch.setattr(intent_labeling, 'REPO_ROOT', tmp_path)
    monkeypatch.setattr(
        intent_labeling,
        'LABELER_FILES',
        {1: work / 'pelabel_1.csv', 2: work / 'pelabel_2.csv'},
    )
    monkeypatch.setattr(intent_labeling, 'DIFF_PATH', work / 'perbedaan.csv')
    return test_path, work


def _fill(path, answers):
    rows = _read(path)
    by_message = {row['pesan_pelanggan']: row for row in rows}
    for message, label in answers.items():
        by_message[message]['label'] = label
    _write(path, rows, intent_labeling.LABELER_COLUMNS)


def test_parse_label_accepts_numbers_and_names():
    assert intent_labeling.parse_label(' 1 ') == 'pemesanan'
    assert intent_labeling.parse_label('Di Luar Topik') == 'di_luar_topik'
    assert intent_labeling.parse_label('') is None
    with pytest.raises(ValueError):
        intent_labeling.parse_label('7')


def test_prepared_files_hide_draft_labels_and_ids(workspace):
    _, work = workspace
    intent_labeling.prepare(force=False)
    rows = _read(work / 'pelabel_1.csv')
    assert list(rows[0]) == intent_labeling.LABELER_COLUMNS
    assert {row['pesan_pelanggan'] for row in rows} == {'halo', 'soto 1', 'lama banget'}
    assert not any('E01' in value for row in rows for value in row.values())


def test_prepare_refuses_to_overwrite_labels(workspace):
    _, work = workspace
    intent_labeling.prepare(force=False)
    _fill(work / 'pelabel_1.csv', {'halo': '5'})
    with pytest.raises(SystemExit):
        intent_labeling.prepare(force=False)


def test_merge_writes_agreed_final_labels_and_differences(workspace):
    test_path, work = workspace
    intent_labeling.prepare(force=False)
    _fill(work / 'pelabel_1.csv', {'halo': '5', 'soto 1': 'pemesanan', 'lama banget': '4'})
    _fill(work / 'pelabel_2.csv', {'halo': 'sapaan_penutup', 'soto 1': '1', 'lama banget': '2'})
    intent_labeling.merge()

    rows = {row['id']: row for row in _read(test_path)}
    assert rows['E01.1']['label_final'] == 'sapaan_penutup'
    assert rows['E02.1']['label_final'] == 'pemesanan'
    assert rows['T01']['label_final'] == ''
    diffs = _read(work / 'perbedaan.csv')
    assert [(d['id'], d['pelabel_1'], d['pelabel_2']) for d in diffs] == [
        ('T01', 'keluhan', 'tanya_menu')
    ]


def test_merge_keeps_manual_resolution(workspace):
    test_path, work = workspace
    intent_labeling.prepare(force=False)
    _fill(work / 'pelabel_1.csv', {'halo': '5', 'soto 1': '1', 'lama banget': '4'})
    _fill(work / 'pelabel_2.csv', {'halo': '5', 'soto 1': '1', 'lama banget': '2'})
    intent_labeling.merge()
    rows = _read(test_path)
    for row in rows:
        if row['id'] == 'T01':
            row['label_final'] = 'keluhan'
    _write(test_path, rows, TEST_COLUMNS)
    intent_labeling.merge()
    assert {r['id']: r['label_final'] for r in _read(test_path)}['T01'] == 'keluhan'


def test_merge_rejects_unknown_labels(workspace):
    _, work = workspace
    intent_labeling.prepare(force=False)
    _fill(work / 'pelabel_1.csv', {'halo': 'salam'})
    with pytest.raises(SystemExit):
        intent_labeling.merge()

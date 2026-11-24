"""Architecture boundary guard berbasis AST untuk menjaga isolasi modular monolith.

Aturan yang ditegakkan otomatis di CI / pytest:
1. `app/core/` tidak boleh mengimpor modul domain mana pun atau `app.main`.
2. Setiap modul domain (`app/chatbot/`, `app/sentiment/`, dan modul baru di `app/<domain>/`)
   hanya boleh mengimpor modulnya sendiri dan `app.core` — dilarang lintas-impor
   antar modul domain atau mengimpor `app.main`.
"""

from __future__ import annotations

import ast
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / 'app'
SHARED_PACKAGE = 'core'


def _domain_packages() -> set[str]:
    return {
        child.name
        for child in APP_ROOT.iterdir()
        if child.is_dir() and (child / '__init__.py').is_file() and child.name != SHARED_PACKAGE
    }


def _imported_app_targets(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    targets: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == 'app' or alias.name.startswith('app.'):
                    targets.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == 'app' or node.module.startswith('app.'):
                targets.append(node.module)
    return targets


def test_core_does_not_import_domain_modules_or_main():
    core_dir = APP_ROOT / SHARED_PACKAGE
    domains = _domain_packages()
    violations: list[str] = []

    for py_file in sorted(core_dir.rglob('*.py')):
        for target in _imported_app_targets(py_file):
            parts = target.split('.')
            if len(parts) < 2:
                continue
            top = parts[1]
            if top == 'main' or top in domains:
                rel = py_file.relative_to(APP_ROOT.parent)
                violations.append(f'{rel} mengimpor {target}')

    assert not violations, 'Pelanggaran batas app/core:\n' + '\n'.join(violations)


def test_domain_modules_do_not_cross_import():
    domains = _domain_packages()
    assert {'chatbot', 'sentiment'}.issubset(domains)
    violations: list[str] = []

    for domain in sorted(domains):
        domain_dir = APP_ROOT / domain
        forbidden = (domains - {domain}) | {'main'}
        for py_file in sorted(domain_dir.rglob('*.py')):
            for target in _imported_app_targets(py_file):
                parts = target.split('.')
                if len(parts) < 2:
                    continue
                top = parts[1]
                if top in forbidden:
                    rel = py_file.relative_to(APP_ROOT.parent)
                    violations.append(f'{rel} mengimpor {target} (dilarang dari app/{domain}/)')

    assert not violations, 'Pelanggaran isolasi modular monolith:\n' + '\n'.join(violations)

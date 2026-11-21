"""Penyaring teks pemanggilan tool yang ditulis model sebagai teks biasa.

Beberapa model menulis `<tombol_cepat pilihan=[...]>` atau
`tampilkan_kartu_menu({...});` di balasan alih-alih memanggil fungsi, atau hanya
argumennya (`{"pilihan": [...]}`) dan baris "Tombol cepat: A | B". Teks itu
tidak boleh sampai ke pelanggan; label tombol yang terbaca disimpan supaya
tombolnya tetap bisa ditampilkan. Penyaring bekerja per potongan streaming:
teks yang aman langsung dikirim, sedangkan ekor yang mungkin awal pemanggilan
tool ditahan sampai jelas.
"""

from __future__ import annotations

import json
import re

_OPENERS = {'<': '>', '[': ']', '{': '}', '(': ')'}
_CLOSERS = set(_OPENERS.values())
# Label pendek di depan pemanggilan, mis. "Tombol: <tombol_cepat ...>".
_LABEL = re.compile(r'(?<![A-Za-z])[A-Za-z]{1,15}:\s*$')
# Kata terakhir yang belum selesai bisa menjadi label; tahan sampai jelas.
_TRAILING_WORD = re.compile(r'(?<![A-Za-z])[A-Za-z]{1,15}(:\s*)?$')
_ATTRIBUTE = re.compile(r'\w+\s*=')
_PARTIAL_WORD = re.compile(r'\w+\s*$')
_MAX_HOLD = 400
# Baris tombol yang ditulis sebagai teks, mis. "Tombol cepat: Ya | Tidak".
_QUICK_LINE = re.compile(r'(?:tombol|pilihan)[ \t]+cepat[ \t]*:[^\n]*', re.IGNORECASE)
_QUICK_PREFIXES = ('tombol cepat:', 'pilihan cepat:')
_QUICK_SEPARATORS = re.compile(r'\s*[|;•/]\s*|,\s+')
_JSON_KEY = re.compile(r'\{\s*"([a-z_]+)"\s*:')


class ToolTextFilter:
    def __init__(self, tool_names: list[str], argument_names: list[str] = ()):
        self.names = sorted(tool_names, key=len, reverse=True)
        # Objek JSON yang diawali nama argumen tool adalah argumen yang bocor ke teks.
        self.argument_names = set(argument_names)
        self.buffer = ''
        self.removed = 0
        # Label dari baris "Tombol cepat: ..." yang dibuang, untuk dipakai sebagai tombol.
        self.quick_reply_labels: list[str] = []
        # Setelah membuang pemanggilan, buang juga `;` dan spasi yang menempel.
        self.trim_next = False

    def feed(self, text: str) -> str:
        self.buffer += text
        return self._drain(final=False)

    def flush(self) -> str:
        return self._drain(final=True)

    def _drain(self, final: bool) -> str:
        out: list[str] = []
        while True:
            self._trim_leading()
            quick = _QUICK_LINE.search(self.buffer)
            found = self._find_name(self.buffer)
            arguments = self._find_arguments(self.buffer)
            if arguments is not None and all(
                other is None or arguments <= other
                for other in (quick.start() if quick else None, found[0] if found else None)
            ):
                label = _LABEL.search(self.buffer[:arguments])
                start = label.start() if label else arguments
                end = _matching_end(self.buffer, arguments)
                out.append(self.buffer[:start])
                if end is None:
                    if final or len(self.buffer) - start > _MAX_HOLD:
                        self.buffer = ''
                        self.removed += 1
                        break
                    self.buffer = self.buffer[start:]
                    return ''.join(out)
                labels = _json_quick_labels(self.buffer[arguments:end])
                if labels:
                    self.quick_reply_labels = labels
                self.buffer = self.buffer[end:]
                self.trim_next = True
                self.removed += 1
                continue
            if quick and (found is None or quick.start() <= found[0]):
                out.append(self.buffer[: quick.start()])
                if quick.end() == len(self.buffer) and not final:
                    # Baris belum selesai; label lengkap baru diketahui setelah baris berakhir.
                    self.buffer = self.buffer[quick.start() :]
                    return ''.join(out)
                self.quick_reply_labels = _quick_labels(quick.group())
                self.buffer = self.buffer[quick.end() :]
                self.removed += 1
                continue
            if found is None:
                break
            index, name = found
            start = self._span_start(self.buffer, index)
            end = self._span_end(self.buffer, start, index + len(name))
            if end is None:
                if final or len(self.buffer) - start > _MAX_HOLD:
                    # Pemanggilan tidak pernah ditutup: buang sisanya.
                    out.append(self.buffer[:start])
                    self.buffer = ''
                    self.removed += 1
                    break
                out.append(self.buffer[:start])
                self.buffer = self.buffer[start:]
                return ''.join(out)
            out.append(self.buffer[:start])
            self.buffer = self.buffer[end:]
            self.trim_next = True
            self.removed += 1
        if final:
            out.append(self.buffer)
            self.buffer = ''
        else:
            hold = self._hold_from(self.buffer)
            out.append(self.buffer[:hold])
            self.buffer = self.buffer[hold:]
        return ''.join(out)

    def _trim_leading(self) -> None:
        if not self.trim_next:
            return
        trimmed = self.buffer.lstrip('; ')
        if trimmed:
            self.trim_next = False
        self.buffer = trimmed

    def _find_arguments(self, text: str) -> int | None:
        for match in _JSON_KEY.finditer(text):
            if match.group(1) in self.argument_names:
                return match.start()
        return None

    def _could_be_arguments(self, tail: str) -> bool:
        """`tail` dimulai `{` dan masih bisa berkembang menjadi `{"<argumen>":`."""
        rest = tail[1:].replace(' ', '').replace('\n', '')
        return not rest or any(f'"{name}":'.startswith(rest) for name in self.argument_names)

    def _find_name(self, text: str) -> tuple[int, str] | None:
        best = None
        for name in self.names:
            index = text.find(name)
            if index >= 0 and (best is None or index < best[0]):
                best = (index, name)
        return best

    def _span_start(self, text: str, index: int) -> int:
        start = index
        while start > 0 and text[start - 1] in _OPENERS:
            start -= 1
        label = _LABEL.search(text[:start])
        return label.start() if label else start

    def _span_end(self, text: str, start: int, after_name: int) -> int | None:
        """Akhir pemanggilan (eksklusif), atau None bila belum lengkap."""
        opener = next((i for i in range(start, after_name) if text[i] in _OPENERS), None)
        if opener is None:
            following = text[after_name:].lstrip(' ')
            if not following or _PARTIAL_WORD.match(following):
                return None
            if _ATTRIBUTE.match(following):
                # `tombol_cepat pilihan=[...]` tanpa pembuka: buang sampai akhir baris.
                newline = text.find('\n', after_name)
                return newline if newline >= 0 else None
            if following[0] not in _OPENERS:
                return after_name
            opener = after_name + (len(text[after_name:]) - len(following))
        depth, quote = 0, ''
        for position in range(opener, len(text)):
            char = text[position]
            if quote:
                if char == quote:
                    quote = ''
            elif char in '"\'':
                quote = char
            elif char in _OPENERS:
                depth += 1
            elif char in _CLOSERS:
                depth -= 1
                if depth == 0:
                    return position + 1
        return None

    def _hold_from(self, text: str) -> int:
        """Posisi awal ekor yang mungkin bagian dari pemanggilan tool."""
        hold = len(text)
        for name in self.names:
            for size in range(min(len(name) - 1, len(text)), 0, -1):
                if text.endswith(name[:size]):
                    hold = min(hold, len(text) - size)
                    break
        tail = text[max(0, hold - 20) : hold]
        while tail and tail[-1] in _OPENERS:
            tail = tail[:-1]
            hold -= 1
        word = _TRAILING_WORD.search(text[:hold])
        if word:
            hold = word.start()
        # `{` yang bisa menjadi argumen tool mentah ditahan sampai kuncinya terbaca.
        brace = text.rfind('{', 0, hold)
        if brace >= 0 and self._could_be_arguments(text[brace:hold]):
            label = _LABEL.search(text[:brace])
            hold = label.start() if label else brace
        # Awal baris yang bisa menjadi "Tombol cepat:" ditahan sampai jelas.
        line_start = text.rfind('\n', 0, hold) + 1
        line = text[line_start:hold].lstrip(' \t').lower()
        if line and any(prefix.startswith(line) for prefix in _QUICK_PREFIXES):
            hold = line_start
        return hold


def _matching_end(text: str, opener: int) -> int | None:
    """Posisi setelah kurung penutup pasangan `text[opener]`, atau None bila belum ada."""
    depth, quote = 0, ''
    for position in range(opener, len(text)):
        char = text[position]
        if quote:
            if char == quote:
                quote = ''
        elif char == '"':
            quote = char
        elif char in _OPENERS:
            depth += 1
        elif char in _CLOSERS:
            depth -= 1
            if depth == 0:
                return position + 1
    return None


def _json_quick_labels(raw: str) -> list[str]:
    try:
        value = json.loads(raw)
    except ValueError:
        return []
    choices = value.get('pilihan') if isinstance(value, dict) else None
    if not isinstance(choices, list):
        return []
    return [choice.strip() for choice in choices if isinstance(choice, str) and choice.strip()]


def _quick_labels(line: str) -> list[str]:
    labels = _QUICK_SEPARATORS.split(line.split(':', 1)[1])
    cleaned = [label.strip(' \t"\'[]().*-') for label in labels]
    return [label for label in cleaned if label]

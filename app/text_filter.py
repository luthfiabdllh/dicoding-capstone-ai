"""Penyaring teks pemanggilan tool yang ditulis model sebagai teks biasa.

Beberapa model menulis `<tombol_cepat pilihan=[...]>` atau
`tampilkan_kartu_menu({...});` di balasan alih-alih memanggil fungsi. Teks itu
tidak boleh sampai ke pelanggan. Penyaring bekerja per potongan streaming:
teks yang aman langsung dikirim, sedangkan ekor yang mungkin awal pemanggilan
tool ditahan sampai jelas.
"""

from __future__ import annotations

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


class ToolTextFilter:
    def __init__(self, tool_names: list[str]):
        self.names = sorted(tool_names, key=len, reverse=True)
        self.buffer = ''
        self.removed = 0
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
            found = self._find_name(self.buffer)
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
        return hold

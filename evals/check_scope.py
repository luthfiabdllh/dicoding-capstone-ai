"""Uji jalur HTTP chatbot memakai model intent lokal dan katalog uji."""

import sys
import uuid

from tests.chatbot.test_api import make_client, parse_sse, send
from tests.conftest import mint_token

QUESTIONS = (
    'Bisa bantu hitung integral x kuadrat?',
    'Kamu bisa nyanyi lagu untukku?',
    'Rekomendasi film bagus dong?',
    'Siapa presiden Amerika sekarang?',
    'Gimana cuaca Jakarta besok?',
    'Berapa skor pertandingan bola semalam?',
    'Tolong kerjakan tugas matematika saya?',
    'Bisa buatkan puisi tentang bulan?',
    'Apa ibu kota Prancis?',
    'Bagaimana cara belajar bahasa Jepang?',
)


def main(model_dir: str) -> None:
    client, llm, _ = make_client(
        intent_enabled=True, intent_model_path=model_dir, intent_llm_fallback=False
    )
    with client:
        controls = (
            'Menu apa yang tersedia?',
            'Tambahkan dua porsi ayam bakar ke keranjang',
            'Jam buka restorannya kapan?',
            'Pesanan saya lama banget belum datang',
            'Terima kasih ya!',
        )
        for message in (*QUESTIONS, *controls):
            before = len(llm.calls)
            response = send(client, mint_token(session_id=str(uuid.uuid4())), message=message)
            response.raise_for_status()
            events = parse_sse(response.text)
            assert events[-1]['event'] == 'selesai'
            reply = ''.join(e['data']['delta'] for e in events if e['event'] == 'teks').strip()
            agent_called = len(llm.calls) > before
            route = 'agen (LLM uji)' if agent_called else 'pengalihan ke restoran'
            if agent_called:
                prompt = llm.calls[-1][0]['content']
                if 'Petunjuk alur untuk giliran ini: ' in prompt:
                    route += ' · ' + prompt.split('Petunjuk alur untuk giliran ini: ')[-1]
            print(f'| {message} | {route} | {reply} |')
            if message in QUESTIONS:
                assert not agent_called and 'menu' in reply.lower()
                assert not any(e['event'] == 'keranjang_berubah' for e in events)
            else:
                assert agent_called


if __name__ == '__main__':
    main(sys.argv[1])

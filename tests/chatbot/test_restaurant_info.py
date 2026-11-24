import json

from app.chatbot.catalog import Catalog, ChatContext, OpeningStatus, Tenant
from app.chatbot.prompts import system_prompt, turn_context
from app.chatbot.restaurant_info import opening_status_text, restaurant_info_text
from tests.conftest import FIXTURE


def raw_context() -> dict:
    return json.loads(FIXTURE.read_text())


def tenant(**overrides) -> Tenant:
    base = raw_context()['tenant']
    return Tenant.model_validate({**base, **overrides})


def test_renders_sessions_closed_days_and_unknown_days():
    text = restaurant_info_text(
        tenant(
            info={
                'weeklyHours': {
                    'mon': [
                        {'open': '10:00', 'close': '14:00'},
                        {'open': '17:00', 'close': '22:00'},
                    ],
                    'sat': [{'open': '16:00', 'close': '02:00'}],
                    'sun': [],
                },
                'upcomingClosures': [{'date': '2026-12-25', 'note': 'Natal'}],
            }
        )
    )

    assert '- Senin: 10.00-14.00, 17.00-22.00' in text
    assert '- Sabtu: 16.00-02.00 (lewat tengah malam)' in text
    assert '- Minggu: tutup' in text
    assert '- Selasa: belum ada info' in text
    assert 'Jumat 25 Desember 2026 (Natal)' in text


def test_hidden_wifi_password_never_reaches_the_prompt():
    hidden = tenant(
        info={'wifi': {'ssid': 'Resto-Guest', 'password': None, 'passwordHidden': True}}
    )
    shown = tenant(
        info={'wifi': {'ssid': 'Resto-Guest', 'password': 'nasgor123', 'passwordHidden': False}}
    )

    assert 'kata sandi ditanyakan ke kasir' in restaurant_info_text(hidden)
    assert 'kata sandi nasgor123' in restaurant_info_text(shown)


def test_unfilled_info_says_so_instead_of_no():
    text = restaurant_info_text(tenant(info={}, knowledge=''))

    assert 'JAM BUKA\n- belum ada info' in text
    assert 'WIFI: belum ada info' in text
    assert 'RESERVASI: belum ada info' in text
    assert 'bawa makanan dari luar: belum ada info' in text
    assert 'FASILITAS: belum ada info' in text
    assert 'CATATAN LAIN: tidak ada' in text


def test_policies_facilities_and_other_notes():
    text = restaurant_info_text(
        tenant(
            knowledge='Dapur tutup 30 menit sebelum resto tutup.',
            info={
                'reservation': {'accepted': True, 'contact': '08123', 'note': 'minimal H-1'},
                'policies': {'halal': 'yes', 'takeaway': True, 'outsideFood': False},
                'facilities': ['parking', 'prayer_room'],
                'facilityNote': 'area outdoor',
            },
        )
    )

    assert 'RESERVASI: menerima reservasi; kontak 08123; minimal H-1' in text
    assert 'status halal menurut pemilik: halal' in text
    assert 'bawa makanan dari luar: tidak boleh' in text
    assert 'FASILITAS: parkir, mushola, area outdoor' in text
    assert 'PEMBAYARAN: tunai, QRIS' in text
    assert 'CATATAN LAIN: Dapur tutup 30 menit sebelum resto tutup.' in text


def test_opening_status_text():
    open_now = OpeningStatus(
        configured=True,
        isOpen=True,
        localNow='2026-11-28T23:30:00+07:00',
        closesAt='2026-11-29T02:00:00+07:00',
    )
    holiday = OpeningStatus(
        configured=True,
        isOpen=False,
        localNow='2026-11-23T12:00:00+07:00',
        nextOpenAt='2026-11-30T10:00:00+07:00',
        reason='closure',
        closureNote='Renovasi',
    )
    break_time = OpeningStatus(
        configured=True,
        isOpen=False,
        localNow='2026-11-23T15:00:00+07:00',
        nextOpenAt='2026-11-23T17:00:00+07:00',
        reason='outside_hours',
    )

    assert opening_status_text(open_now) == 'BUKA sekarang (Sabtu 23.30), tutup besok pukul 02.00'
    assert opening_status_text(holiday) == (
        'TUTUP sekarang (Senin 12.00) karena libur khusus (Renovasi). '
        'Buka lagi Senin 30 November 2026 pukul 10.00'
    )
    assert opening_status_text(break_time).endswith('Buka lagi hari ini pukul 17.00')
    assert 'belum diisi' in opening_status_text(OpeningStatus())


def test_status_goes_to_the_turn_context_not_the_cached_system_prompt():
    data = raw_context()
    data['tenant']['openingStatus'] = {
        'configured': True,
        'isOpen': True,
        'localNow': '2026-11-23T18:30:00+07:00',
        'closesAt': '2026-11-23T22:00:00+07:00',
    }
    context = ChatContext.model_validate(data)

    assert 'BUKA sekarang' not in system_prompt(Catalog(context))
    assert turn_context([], False, context.tenant.openingStatus).startswith(
        'STATUS SAAT INI: BUKA sekarang (Senin 18.30), tutup hari ini pukul 22.00'
    )


def test_context_from_an_older_nest_without_structured_info_still_validates():
    data = raw_context()
    data['tenant'].pop('info', None)
    data['tenant'].pop('openingStatus', None)

    context = ChatContext.model_validate(data)

    assert context.tenant.openingStatus.configured is False
    assert 'INFORMASI RESTORAN' in system_prompt(Catalog(context))

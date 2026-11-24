"""Teks info restoran dan status buka untuk prompt dan tool `info_tenant`."""

from __future__ import annotations

from datetime import date, datetime

from app.chatbot.catalog import OpeningSession, OpeningStatus, Tenant

DAYS = [
    ('mon', 'Senin'),
    ('tue', 'Selasa'),
    ('wed', 'Rabu'),
    ('thu', 'Kamis'),
    ('fri', 'Jumat'),
    ('sat', 'Sabtu'),
    ('sun', 'Minggu'),
]
MONTHS = [
    'Januari',
    'Februari',
    'Maret',
    'April',
    'Mei',
    'Juni',
    'Juli',
    'Agustus',
    'September',
    'Oktober',
    'November',
    'Desember',
]
FACILITIES = {
    'parking': 'parkir',
    'prayer_room': 'mushola',
    'smoking_area': 'area merokok',
    'air_conditioning': 'ruangan ber-AC',
    'power_outlets': 'colokan listrik',
    'toilet': 'toilet',
    'kids_area': 'area bermain anak',
    'wheelchair_access': 'akses kursi roda',
}
PAYMENT_METHODS = {'cash': 'tunai', 'qris': 'QRIS'}
UNKNOWN = 'belum ada info'


def _time(value: str) -> str:
    return value.replace(':', '.')


def _session(session: OpeningSession) -> str:
    text = f'{_time(session.open)}-{_time(session.close)}'
    overnight = session.close < session.open and session.close != '00:00'
    return f'{text} (lewat tengah malam)' if overnight else text


def _date(value: str) -> str:
    day = date.fromisoformat(value)
    return f'{DAYS[day.weekday()][1]} {day.day} {MONTHS[day.month - 1]} {day.year}'


def _choice(value: bool | None, yes: str, no: str) -> str:
    return UNKNOWN if value is None else yes if value else no


def restaurant_info_text(tenant: Tenant) -> str:
    """Info terstruktur sebagai teks ringkas. Bagian ini statis sehingga aman di-cache."""
    info = tenant.info
    lines = ['JAM BUKA']
    if info.weeklyHours:
        for key, name in DAYS:
            sessions = info.weeklyHours.get(key)
            if sessions is None:
                lines.append(f'- {name}: {UNKNOWN}')
            elif not sessions:
                lines.append(f'- {name}: tutup')
            else:
                lines.append(f'- {name}: ' + ', '.join(_session(s) for s in sessions))
    else:
        lines.append(f'- {UNKNOWN}')

    closures = [_date(c.date) + (f' ({c.note})' if c.note else '') for c in info.upcomingClosures]
    lines.append(
        'LIBUR KHUSUS 30 HARI KE DEPAN: ' + ('; '.join(closures) if closures else 'tidak ada')
    )

    if info.wifi is None:
        lines.append(f'WIFI: {UNKNOWN}')
    elif info.wifi.passwordHidden or not info.wifi.password:
        lines.append(f'WIFI: nama jaringan {info.wifi.ssid}, kata sandi ditanyakan ke kasir')
    else:
        lines.append(f'WIFI: nama jaringan {info.wifi.ssid}, kata sandi {info.wifi.password}')

    reservation = info.reservation
    parts = [_choice(reservation.accepted, 'menerima reservasi', 'tidak menerima reservasi')]
    if reservation.contact:
        parts.append(f'kontak {reservation.contact}')
    if reservation.note:
        parts.append(reservation.note)
    lines.append('RESERVASI: ' + '; '.join(parts))

    policies = info.policies
    halal = {'yes': 'halal', 'no': 'tidak halal'}.get(policies.halal, UNKNOWN)
    policy_parts = [
        f'status halal menurut pemilik: {halal}',
        'bawa pulang: ' + _choice(policies.takeaway, 'bisa', 'tidak bisa'),
        'bawa makanan dari luar: ' + _choice(policies.outsideFood, 'boleh', 'tidak boleh'),
    ]
    if policies.note:
        policy_parts.append(policies.note)
    lines.append('KEBIJAKAN: ' + '; '.join(policy_parts))

    facilities = [FACILITIES.get(f, f) for f in info.facilities]
    if info.facilityNote:
        facilities.append(info.facilityNote)
    lines.append('FASILITAS: ' + (', '.join(facilities) if facilities else UNKNOWN))

    methods = [PAYMENT_METHODS.get(m.method, m.method) for m in tenant.paymentMethods if m.enabled]
    lines.append('PEMBAYARAN: ' + (', '.join(methods) if methods else UNKNOWN))
    lines.append('CATATAN LAIN: ' + (tenant.knowledge.strip() or 'tidak ada'))
    return '\n'.join(lines)


def _when(value: str, now: datetime) -> str:
    moment = datetime.fromisoformat(value)
    days = (moment.date() - now.date()).days
    clock = moment.strftime('%H.%M')
    if days == 0:
        return f'hari ini pukul {clock}'
    if days == 1:
        return f'besok pukul {clock}'
    return f'{_date(moment.date().isoformat())} pukul {clock}'


def opening_status_text(status: OpeningStatus) -> str:
    """Status buka saat ini. Berubah seiring waktu, jadi dikirim per giliran."""
    if not status.configured or not status.localNow:
        return 'jam buka belum diisi pemilik; jangan menyebut sedang buka atau tutup'
    now = datetime.fromisoformat(status.localNow)
    stamp = f'{DAYS[now.weekday()][1]} {now:%H.%M}'
    if status.isOpen:
        closes = f', tutup {_when(status.closesAt, now)}' if status.closesAt else ''
        return f'BUKA sekarang ({stamp}){closes}'
    if status.reason == 'closure':
        reason = 'libur khusus' + (f' ({status.closureNote})' if status.closureNote else '')
        text = f'TUTUP sekarang ({stamp}) karena {reason}'
    else:
        text = f'TUTUP sekarang ({stamp}), di luar jam buka'
    if status.nextOpenAt:
        return f'{text}. Buka lagi {_when(status.nextOpenAt, now)}'
    return f'{text}. Belum ada jadwal buka dalam 14 hari ke depan'

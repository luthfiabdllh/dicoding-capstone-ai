"""Agregat untuk dasbor Asisten AI (kontrak-chatbot.md 5.7).

Hanya angka per tenant; isi pesan, kartu, dan event tidak pernah dikembalikan.
Hari dan jam dihitung menurut zona waktu tenant yang dikirim Nest.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.chatbot.intent import INFO_TOPICS, INTENT_VERSION, LABELS

MAX_RANGE_DAYS = 31
MAX_TENANTS = 100


class MetricsTenant(BaseModel):
    id: str = Field(pattern=r'^[0-9a-fA-F-]{36}$')
    timezone: str

    @field_validator('timezone')
    @classmethod
    def known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError('zona waktu tidak dikenal') from error
        return value


class MetricsRequest(BaseModel):
    start: datetime = Field(alias='from')
    end: datetime = Field(alias='to')
    tenants: list[MetricsTenant] = Field(min_length=1, max_length=MAX_TENANTS)
    # Agregat gabungan semua tenant; persentil tidak bisa dijumlahkan di Nest.
    combined: bool = False
    # Id sesi yang bertanya menu, agar Nest bisa mencocokkannya dengan pesanan.
    includeSessions: bool = False

    @model_validator(mode='after')
    def bounded_range(self) -> MetricsRequest:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError('from dan to harus memakai zona waktu')
        if self.end <= self.start:
            raise ValueError('to harus setelah from')
        if (self.end - self.start).total_seconds() > MAX_RANGE_DAYS * 86_400:
            raise ValueError(f'rentang maksimal {MAX_RANGE_DAYS} hari')
        if self.combined and len({tenant.timezone for tenant in self.tenants}) > 1:
            raise ValueError('combined butuh zona waktu yang sama untuk semua tenant')
        return self


_TENANTS = 'CAST(:tenants AS uuid[])'
_RANGE = f'tenant_id = ANY({_TENANTS}) AND created_at >= :start AND created_at < :end'
_M_RANGE = f'm.tenant_id = ANY({_TENANTS}) AND m.created_at >= :start AND m.created_at < :end'

_USAGE = text(f"""
    SELECT count(*) AS messages,
           count(DISTINCT session_id) AS conversations,
           count(*) FILTER (WHERE quick_reply) AS quick_reply_messages,
           count(*) FILTER (WHERE status = 'failed') AS failed_turns,
           count(*) FILTER (WHERE status = 'aborted') AS aborted_turns
    FROM chatbot.messages
    WHERE role = 'user' AND {_RANGE}
""")

# Token dan biaya ada di baris asisten, atau di baris pelanggan bila giliran gagal.
_COST_AND_LATENCY = text(f"""
    SELECT coalesce(sum(tokens_in), 0) AS tokens_in,
           coalesce(sum(tokens_out), 0) AS tokens_out,
           coalesce(sum(cost_estimate), 0) AS cost_usd,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY first_text_ms)
               FILTER (WHERE role = 'assistant') AS first_text_p50,
           percentile_cont(0.95) WITHIN GROUP (ORDER BY first_text_ms)
               FILTER (WHERE role = 'assistant') AS first_text_p95,
           percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)
               FILTER (WHERE role = 'assistant') AS turn_p95
    FROM chatbot.messages
    WHERE {_RANGE}
""")

# Jumlah item dari operasi `tambah` pada event keranjang_berubah yang terkirim.
_ITEMS_BY_DAY = text(f"""
    SELECT (m.created_at AT TIME ZONE :tz)::date AS day,
           coalesce(sum((op ->> 'quantity')::int), 0) AS items
    FROM chatbot.messages m
    CROSS JOIN LATERAL jsonb_array_elements(
        CASE WHEN jsonb_typeof(m.events) = 'array' THEN m.events ELSE '[]'::jsonb END
    ) AS ev
    CROSS JOIN LATERAL jsonb_array_elements(
        CASE
            WHEN ev ->> 'event' = 'keranjang_berubah'
                 AND jsonb_typeof(ev -> 'data' -> 'operasi') = 'array'
            THEN ev -> 'data' -> 'operasi'
            ELSE '[]'::jsonb
        END
    ) AS op
    WHERE m.role = 'assistant' AND op ->> 'op' = 'tambah' AND {_M_RANGE}
    GROUP BY 1
""")

_DAILY = text(f"""
    SELECT (created_at AT TIME ZONE :tz)::date AS day,
           count(*) FILTER (WHERE role = 'user') AS messages,
           count(DISTINCT session_id) FILTER (WHERE role = 'user') AS conversations,
           coalesce(sum(cost_estimate), 0) AS cost_usd
    FROM chatbot.messages
    WHERE {_RANGE}
    GROUP BY 1
    ORDER BY 1
""")

_HOURLY = text(f"""
    SELECT extract(hour FROM created_at AT TIME ZONE :tz)::int AS hour, count(*) AS messages
    FROM chatbot.messages
    WHERE role = 'user' AND {_RANGE}
    GROUP BY 1
""")


UNLABELED = 'belum_berlabel'
CONFIDENCE_BUCKETS = 10

# Label intent pesan pelanggan (rencana-intent.md Fase A); belum berlabel ikut dihitung.
_INTENTS_BY_DAY = text(f"""
    SELECT (created_at AT TIME ZONE :tz)::date AS day,
           coalesce(intent, '{UNLABELED}') AS intent,
           count(*) AS messages
    FROM chatbot.messages
    WHERE role = 'user' AND {_RANGE}
    GROUP BY 1, 2
""")

# Kesehatan model untuk tim dan Platform Admin; Nest tidak meneruskannya ke tenant.
_INTENT_HEALTH = text(f"""
    SELECT count(*) FILTER (WHERE intent_source = 'aturan') AS aturan,
           count(*) FILTER (WHERE intent_source = 'model') AS model,
           count(*) FILTER (WHERE intent_source = 'llm') AS llm,
           coalesce(sum(intent_tokens_in), 0) AS tokens_in,
           coalesce(sum(intent_tokens_out), 0) AS tokens_out,
           coalesce(sum(intent_cost_estimate), 0) AS cost_usd
    FROM chatbot.messages
    WHERE role = 'user' AND {_RANGE}
""")

_INTENT_CONFIDENCE = text(f"""
    SELECT least(width_bucket(intent_confidence, 0, 1, {CONFIDENCE_BUCKETS}),
                 {CONFIDENCE_BUCKETS}) AS bucket,
           count(*) AS messages
    FROM chatbot.messages
    WHERE role = 'user' AND intent_source = 'model' AND intent_confidence IS NOT NULL
          AND {_RANGE}
    GROUP BY 1
""")

# Pesan yang dilabeli LLM setelah model kurang yakin: seberapa sering keduanya berbeda.
_INTENT_DISAGREEMENT = text(f"""
    SELECT count(*) AS checked,
           count(*) FILTER (WHERE model_intent <> llm_intent) AS disagreed
    FROM chatbot.intent_review_queue
    WHERE model_intent IS NOT NULL AND llm_intent IS NOT NULL AND {_RANGE}
""")


# Label utama dan label kedua dihitung bersama: pesan "lama, tambah soto" ikut pemesanan.
_INTENTS_ANY = text(f"""
    SELECT label, count(*) AS messages
    FROM chatbot.messages m
    CROSS JOIN LATERAL unnest(array_prepend(m.intent, m.intent_secondary)) AS label
    WHERE m.role = 'user' AND m.intent IS NOT NULL AND {_M_RANGE}
    GROUP BY 1
""")

_INFO_TOPICS = text(f"""
    SELECT intent_topic AS topic,
           count(*) AS messages,
           count(*) FILTER (WHERE intent_unanswered) AS unanswered
    FROM chatbot.messages
    WHERE role = 'user' AND intent_topic IS NOT NULL AND {_RANGE}
    GROUP BY 1
""")

# Pertanyaan yang dijawab "belum punya informasinya", per topik info atau per label.
_UNANSWERED = text(f"""
    SELECT coalesce(intent_topic, intent, '{UNLABELED}') AS key, count(*) AS messages
    FROM chatbot.messages
    WHERE role = 'user' AND intent_unanswered AND {_RANGE}
    GROUP BY 1
""")

MAX_SESSION_IDS = 5000
_MENU_SESSIONS = text(f"""
    SELECT DISTINCT session_id::text AS session_id
    FROM chatbot.messages
    WHERE role = 'user'
      AND (intent = 'tanya_menu' OR 'tanya_menu' = ANY(intent_secondary))
      AND {_RANGE}
    LIMIT {MAX_SESSION_IDS + 1}
""")


def _ms(value: float | None) -> int | None:
    return None if value is None else round(value)


async def aggregate(
    engine: AsyncEngine,
    tenant_ids: list[str],
    timezone: str,
    start: datetime,
    end: datetime,
    *,
    include_sessions: bool = False,
) -> dict:
    """Agregat untuk satu tenant atau gabungan beberapa tenant dalam satu zona waktu."""
    params = {'tenants': tenant_ids, 'start': start, 'end': end, 'tz': timezone}
    async with engine.connect() as connection:
        usage = (await connection.execute(_USAGE, params)).mappings().one()
        cost = (await connection.execute(_COST_AND_LATENCY, params)).mappings().one()
        items = {row.day: int(row.items) for row in await connection.execute(_ITEMS_BY_DAY, params)}
        daily_rows = list(await connection.execute(_DAILY, params))
        hourly_rows = list(await connection.execute(_HOURLY, params))
        intent_rows = list(await connection.execute(_INTENTS_BY_DAY, params))
        health = (await connection.execute(_INTENT_HEALTH, params)).mappings().one()
        confidence_rows = list(await connection.execute(_INTENT_CONFIDENCE, params))
        disagreement = (await connection.execute(_INTENT_DISAGREEMENT, params)).mappings().one()
        any_rows = list(await connection.execute(_INTENTS_ANY, params))
        topic_rows = list(await connection.execute(_INFO_TOPICS, params))
        unanswered_rows = list(await connection.execute(_UNANSWERED, params))
        menu_sessions = [row.session_id for row in await connection.execute(_MENU_SESSIONS, params)]

    hourly = [0] * 24
    for row in hourly_rows:
        hourly[row.hour] = int(row.messages)
    days = sorted({row.day for row in daily_rows} | set(items))
    by_day = {row.day: row for row in daily_rows}
    daily = [
        {
            'date': day.isoformat(),
            'conversations': int(by_day[day].conversations) if day in by_day else 0,
            'messages': int(by_day[day].messages) if day in by_day else 0,
            'itemsAdded': items.get(day, 0),
            'costUsd': float(by_day[day].cost_usd) if day in by_day else 0.0,
        }
        for day in days
    ]
    return {
        'totals': {
            'conversations': int(usage['conversations']),
            'messages': int(usage['messages']),
            'quickReplyMessages': int(usage['quick_reply_messages']),
            'itemsAdded': sum(items.values()),
            'failedTurns': int(usage['failed_turns']),
            'abortedTurns': int(usage['aborted_turns']),
            'firstTextP50Ms': _ms(cost['first_text_p50']),
            'firstTextP95Ms': _ms(cost['first_text_p95']),
            'turnP95Ms': _ms(cost['turn_p95']),
            'tokensIn': int(cost['tokens_in']),
            'tokensOut': int(cost['tokens_out']),
            'costUsd': float(cost['cost_usd']),
        },
        'daily': daily,
        'hourly': hourly,
        'intents': {
            **_intents(intent_rows, health, confidence_rows, disagreement),
            **_insights(any_rows, topic_rows, unanswered_rows, menu_sessions, include_sessions),
        },
    }


def _intents(rows: list, health, confidence_rows: list, disagreement) -> dict:
    names = [*LABELS, UNLABELED]
    totals = dict.fromkeys(names, 0)
    by_day: dict = {}
    for row in rows:
        count = int(row.messages)
        totals[row.intent] = totals.get(row.intent, 0) + count
        day = by_day.setdefault(row.day, dict.fromkeys(names, 0))
        day[row.intent] = day.get(row.intent, 0) + count
    confidence = [0] * CONFIDENCE_BUCKETS
    for row in confidence_rows:
        confidence[max(int(row.bucket), 1) - 1] += int(row.messages)
    return {
        'version': INTENT_VERSION,
        'byIntent': totals,
        'byDay': [{'date': day.isoformat(), 'counts': by_day[day]} for day in sorted(by_day)],
        'health': {
            'bySource': {
                'aturan': int(health['aturan']),
                'model': int(health['model']),
                'llm': int(health['llm']),
            },
            # Keyakinan pesan berlabel model, 10 kelompok selebar 0,1 dari 0 sampai 1.
            'modelConfidence': confidence,
            'llmChecked': int(disagreement['checked']),
            'modelLlmDisagreed': int(disagreement['disagreed']),
            'tokensIn': int(health['tokens_in']),
            'tokensOut': int(health['tokens_out']),
            'costUsd': float(health['cost_usd']),
        },
    }


def _insights(
    any_rows: list,
    topic_rows: list,
    unanswered_rows: list,
    menu_sessions: list[str],
    include_sessions: bool,
) -> dict:
    any_label = dict.fromkeys(LABELS, 0)
    for row in any_rows:
        if row.label in any_label:
            any_label[row.label] = int(row.messages)
    topics = dict.fromkeys(INFO_TOPICS, 0)
    for row in topic_rows:
        topics[row.topic] = int(row.messages)
    unanswered = {row.key: int(row.messages) for row in unanswered_rows}
    truncated = len(menu_sessions) > MAX_SESSION_IDS
    menu_sessions = menu_sessions[:MAX_SESSION_IDS]
    return {
        # Pesan yang memuat label ini sebagai label utama atau label kedua.
        'byIntentAny': any_label,
        'infoTopics': topics,
        'unanswered': {'total': sum(unanswered.values()), 'byKey': unanswered},
        'menuQuestionSessions': {
            'count': len(menu_sessions),
            'truncated': truncated,
            'sessionIds': menu_sessions if include_sessions else None,
        },
    }


async def collect_metrics(engine: AsyncEngine, request: MetricsRequest) -> dict:
    tenants = [
        {
            'tenantId': tenant.id,
            **await aggregate(
                engine,
                [tenant.id],
                tenant.timezone,
                request.start,
                request.end,
                include_sessions=request.includeSessions,
            ),
        }
        for tenant in request.tenants
    ]
    combined = (
        await aggregate(
            engine,
            [tenant.id for tenant in request.tenants],
            request.tenants[0].timezone,
            request.start,
            request.end,
        )
        if request.combined
        else None
    )
    return {
        'from': request.start.isoformat(),
        'to': request.end.isoformat(),
        'tenants': tenants,
        'combined': combined,
    }

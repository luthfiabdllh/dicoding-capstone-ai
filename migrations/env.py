import asyncio

from alembic import context
from sqlalchemy import text

from app.chatbot.config import Settings
from app.chatbot.db import SCHEMA, create_engine, metadata

VERSION_TABLE = 'alembic_version'


def run(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=metadata,
        version_table_schema=SCHEMA,
        include_schemas=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def main() -> None:
    url = Settings().database_url
    if not url:
        raise SystemExit('DATABASE_URL belum diisi.')
    engine = create_engine(url)
    async with engine.connect() as connection:
        # Skema biasanya sudah dibuat admin (deploy/postgres-role.sql). Membuatnya hanya
        # bila belum ada, karena CREATE SCHEMA butuh hak CREATE di database meski IF NOT EXISTS.
        exists = await connection.scalar(
            text('SELECT 1 FROM pg_namespace WHERE nspname = :name'), {'name': SCHEMA}
        )
        if not exists:
            await connection.execute(text(f'CREATE SCHEMA {SCHEMA}'))
            await connection.commit()
        await connection.run_sync(run)
        await connection.commit()
    await engine.dispose()


if context.is_offline_mode():
    raise SystemExit('Mode offline tidak didukung; jalankan dengan DATABASE_URL.')
asyncio.run(main())

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from app.chatbot.cart import CartLine, cart_line_id
from app.chatbot.catalog import Catalog, ChatContext

FIXTURE = Path(__file__).parent.parent / 'evals' / 'fixtures' / 'context.mock.json'
TENANT_ID = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'
TABLE_ID = 'a1a1a1a1-aaaa-4aaa-8aaa-aaaaaaaaaaaa'


def _key_pair() -> tuple[str, str]:
    key = ec.generate_private_key(ec.SECP256R1())
    private = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    public = (
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )
    return private, public


PRIVATE_KEY, PUBLIC_KEY = _key_pair()
OTHER_PRIVATE_KEY, _ = _key_pair()


def mint_token(
    *,
    session_id: str | None = None,
    tenant_id: str = TENANT_ID,
    table_id: str = TABLE_ID,
    expires_in: int = 600,
    private_key: str = PRIVATE_KEY,
    algorithm: str = 'ES256',
    **overrides,
) -> str:
    now = int(time.time())
    payload = {
        'sub': session_id or str(uuid.uuid4()),
        'tid': tenant_id,
        'tbl': table_id,
        'qtv': '0123456789abcdef',
        'iss': 'tumbass-api',
        'aud': 'tumbass-chatbot',
        'iat': now,
        'exp': now + expires_in,
        **overrides,
    }
    return jwt.encode(payload, private_key, algorithm=algorithm)


def load_context(**overrides) -> ChatContext:
    data = json.loads(FIXTURE.read_text())
    data.update(overrides)
    return ChatContext.model_validate(data)


@pytest.fixture
def catalog() -> Catalog:
    return Catalog(load_context())


def menu(catalog: Catalog, name: str):
    return next(item for item in catalog.ordered() if item.name == name)


def choice_ids(catalog: Catalog, name: str, *choices: str) -> list[str]:
    item = menu(catalog, name)
    lookup = {c.name: c.id for g in item.optionGroups for c in g.choices}
    return [lookup[choice] for choice in choices]


def line(catalog: Catalog, name: str, quantity: int = 1, *choices: str, note: str = '') -> CartLine:
    item = menu(catalog, name)
    options = sorted(choice_ids(catalog, name, *choices))
    return CartLine(
        id=cart_line_id(item.id, options, note),
        menuItemId=item.id,
        optionChoiceIds=options,
        note=note,
        quantity=quantity,
    )

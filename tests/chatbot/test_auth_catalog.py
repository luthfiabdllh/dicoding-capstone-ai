import pytest

from app.chatbot.auth import ChatAuthError, verify_chat_token
from tests.conftest import OTHER_PRIVATE_KEY, PUBLIC_KEY, TABLE_ID, TENANT_ID, mint_token


def test_accepts_a_valid_es256_token():
    session_id = '5e550000-0000-4000-8000-000000000005'

    claims = verify_chat_token(mint_token(session_id=session_id), PUBLIC_KEY)

    assert (claims.session_id, claims.tenant_id, claims.table_id) == (
        session_id,
        TENANT_ID,
        TABLE_ID,
    )


@pytest.mark.parametrize(
    ('token', 'code'),
    [
        (mint_token(expires_in=-120), 'TOKEN_EXPIRED'),
        (mint_token(private_key=OTHER_PRIVATE_KEY), 'TOKEN_INVALID'),
        (
            mint_token(
                private_key='attacker-chosen-hmac-secret-0123456789abcdef', algorithm='HS256'
            ),
            'TOKEN_INVALID',
        ),
        (mint_token(aud='other-audience'), 'TOKEN_INVALID'),
        (mint_token(iss='someone-else'), 'TOKEN_INVALID'),
        (mint_token(tid=''), 'TOKEN_INVALID'),
        (mint_token(session_id='bukan-uuid'), 'TOKEN_INVALID'),
        ('not-a-jwt', 'TOKEN_INVALID'),
    ],
)
def test_rejects_invalid_tokens(token, code):
    with pytest.raises(ChatAuthError) as error:
        verify_chat_token(token, PUBLIC_KEY)

    assert error.value.code == code


def test_rejects_alg_none():
    import base64
    import json

    def encode(value: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b'=').decode()

    unsigned = f'{encode({"alg": "none", "typ": "JWT"})}.{encode({"sub": "s"})}.'

    with pytest.raises(ChatAuthError):
        verify_chat_token(unsigned, PUBLIC_KEY)


def test_requires_a_configured_public_key():
    with pytest.raises(ChatAuthError) as error:
        verify_chat_token(mint_token(), '')

    assert error.value.code == 'CHATBOT_DISABLED'


@pytest.mark.parametrize(
    ('query', 'expected_first'),
    [
        ('nasgor spesial', 'Nasi Goreng Spesial'),
        ('mie gorng jwa', 'Mie Goreng Jawa'),
        ('kopsu aren', 'Kopi Susu Gula Aren'),
        ('es teh', 'Teh Melati'),
    ],
)
def test_search_handles_slang_and_typos(catalog, query, expected_first):
    results = catalog.search(query)

    assert results and results[0].name == expected_first


def test_search_returns_every_ambiguous_match(catalog):
    names = [item.name for item in catalog.search('nasi goreng')]

    assert names == ['Nasi Goreng Spesial', 'Nasi Goreng Seafood', 'Nasi Goreng Kampung']


def test_search_filters_by_category(catalog):
    names = [item.name for item in catalog.search(category='minuman')]

    assert 'Teh Melati' in names and 'Soto Ayam' not in names

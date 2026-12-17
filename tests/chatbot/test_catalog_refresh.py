"""Exercise the HTTP chat route with changing menu data, without external services."""

import json

from app.chatbot.llm.fake import Step
from tests.chatbot.test_api import make_client, parse_sse, send
from tests.conftest import load_context, mint_token


def test_same_session_reads_latest_price_and_availability():
    snapshots = [(20000, True), (22000, False), (22000, True)]
    menu_id = load_context().categories[0].items[0].id

    class ChangingContext:
        calls = 0

        async def get_context(self, claims):
            context = load_context()
            item = context.categories[0].items[0]
            item.price, item.effectiveAvailable = snapshots[self.calls]
            self.calls += 1
            return context

    steps = []
    for _ in snapshots:
        steps.extend(
            [
                Step(tool_calls=[('detail_menu', {'menu_id': menu_id})]),
                Step(text='Baik.'),
            ]
        )
    context = ChangingContext()
    client, llm, _ = make_client(steps, context)
    token = mint_token()
    with client:
        for turn, expected in enumerate(snapshots, 1):
            response = send(client, token, 'Berapa harga menu ini dan apakah masih tersedia?')
            assert response.status_code == 200
            assert parse_sse(response.text)[-1]['event'] == 'selesai'
            assert context.calls == turn
            result = llm.calls[-1][-1]
            assert result['role'] == 'tool'
            detail = json.loads(result['content'])
            assert detail['menu_id'] == menu_id
            assert (detail['harga'], detail['tersedia']) == expected

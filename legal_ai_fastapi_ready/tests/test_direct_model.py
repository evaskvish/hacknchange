import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app.main import app
from app.ml_service import app as ml_app


class DirectModelTest(unittest.TestCase):
    def test_historical_answer_and_invalid_quote(self):
        with patch.dict(os.environ, {
            'LLM_BASE_URL': 'https://model.invalid/v1',
            'LLM_API_KEY': 'test-key',
            'LLM_MODEL': 'test-model',
        }), TestClient(ml_app) as ml_client, TestClient(app) as client:
            state = ml_app.state
            backend = app.state.gateway
            original_backend = backend.client
            transport = httpx.AsyncClient(base_url="http://ai:8001", transport=httpx.ASGITransport(app=ml_app))
            backend.client = transport
            self.addCleanup(lambda: setattr(backend, "client", original_backend))
            original = state.gateway.client
            for forged in (False, True):
                with self.subTest(forged=forged):
                    def reply(request):
                        self.assertEqual(request.url.path, '/v1/chat/completions')
                        self.assertEqual(request.headers['Authorization'], 'Bearer test-key')
                        payload = json.loads(request.content)
                        context = json.loads(payload['messages'][1]['content'])
                        passage = next(p for p in context['passages'] if 'Регламент' in p['name'] and '2023' in p['name'])
                        quote = ' '.join(passage['text'].split())[:120].strip()
                        model_output = {
                            'answer': 'Тестовый ответ о редакции',
                            'status': 'answered',
                            'evidence': [{'id': passage['id'], 'section': None,
                                          'quote': 'Вымышленная цитата' if forged else quote}],
                        }
                        return httpx.Response(200, json={'choices': [
                            {'message': {'content': json.dumps(model_output)}}
                        ]})

                    mock = httpx.AsyncClient(base_url=original.base_url, headers=original.headers,
                                             transport=httpx.MockTransport(reply))
                    state.gateway.client = mock
                    try:
                        response = client.post('/api/chat/answer', json={
                            'question': 'Договор на 12 млн рублей заключали в августе 2024 года. Нужно ли одобрение генерального директора?',
                        })
                        self.assertEqual(response.status_code, 502 if forged else 200)
                        if not forged:
                            source = response.json()['sources'][0]
                            document = client.get('/api/documents/' + source['documentId']).json()
                            self.assertIn(source['quote'], ' '.join(document['content'].split()))
                    finally:
                        ml_client.portal.call(mock.aclose)
                        state.gateway.client = original

            client.portal.call(transport.aclose)
            backend.client = original_backend

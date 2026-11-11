import json
import os
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

# Test data is real, public-to-contestants knowledge base; all answer examples are synthetic.
os.environ['CATALOG_DB'] = str(Path(tempfile.gettempdir()) / 'legal-ai-api-test-catalog.sqlite3')
from app.main import app
from app.schemas import AnswerResponse


class FakeGateway:
    def __init__(self, payload=None):
        self.payload = payload
    async def close(self):
        pass
    async def answer(self, request):
        return AnswerResponse.model_validate(self.payload)


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.real_gateway = app.state.gateway
        self.doc = self.client.get('/api/documents').json()['items'][0]

    def tearDown(self):
        app.state.gateway = self.real_gateway
        self.client.__exit__(None,None,None)

    def test_catalog_real_docs(self):
        r = self.client.get('/api/documents')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['total'],21)
        r = self.client.get('/api/documents/'+self.doc['id'])
        self.assertEqual(r.status_code,200)
        self.assertTrue(r.json()['content'])

    def test_unknown_doc_and_traversal(self):
        self.assertEqual(self.client.get('/api/documents/doc-nonexistent').status_code,404)
        self.assertEqual(self.client.get('/api/documents/..%2F..%2Fsecret').status_code,404)

    def test_health(self):
        self.assertEqual(self.client.get('/health/ready').json()['documents'],21)

    def test_validation(self):
        for body in [{'question':'','history':[]},{'question':'ok','history':[{'role':'system','content':'hack'}]},{'question':'ok','history':[], 'evil':True}]:
            r=self.client.post('/api/chat/answer',json=body)
            self.assertEqual(r.status_code,422)

    def test_safe_answer(self):
        app.state.gateway=FakeGateway({'answer':'Недостаточно данных в базе знаний','status':'insufficient_data','sources':[]})
        r=self.client.post('/api/chat/answer',json={'question':'Вопрос?','history':[]})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()['status'],'insufficient_data')
        self.assertIn('nosniff',r.headers['x-content-type-options'])

    def test_source_exact_citation(self):
        doc=self.client.get('/api/documents/'+self.doc['id']).json()
        quote=doc['content'][:120].strip()
        app.state.gateway=FakeGateway({'answer':'Пример ответа', 'status':'answered', 'sources':[{'documentId':doc['id'],'documentName':doc['name'],'section':None,'quote':quote}]})
        self.assertEqual(self.client.post('/api/chat/answer',json={'question':'вопрос','history':[]}).status_code,200)

    def test_fake_citation_rejected(self):
        app.state.gateway=FakeGateway({'answer':'Выдуманный ответ', 'status':'answered', 'sources':[{'documentId':self.doc['id'],'documentName':self.doc['name'],'section':None,'quote':'НЕСУЩЕСТВУЮЩАЯ ЦИТАТА ДЛЯ ТЕСТА'}]})
        self.assertEqual(self.client.post('/api/chat/answer',json={'question':'вопрос','history':[]}).status_code,502)

    def test_body_limit(self):
        r=self.client.post('/api/chat/answer',data=b'x'*40000,headers={'content-type':'application/json'})
        self.assertEqual(r.status_code,413)

    def test_rate_limit(self):
        app.state.gateway=FakeGateway({'answer':'Нет данных', 'status':'insufficient_data','sources':[]})
        results=[self.client.post('/api/chat/answer',json={'question':'q','history':[]}).status_code for _ in range(21)]
        self.assertEqual(results.count(200),20)
        self.assertEqual(results[-1],429)


class GatewayContractTest(unittest.TestCase):
    setUp = ApiTest.setUp
    tearDown = ApiTest.tearDown

    # Exercise transport failure mapping and recovery through the public route.
    def test_transport_failures_and_recovery(self):
        import httpx

        def reply(request):
            self.assertEqual(request.url.path, '/api/v1/answer')
            self.assertEqual(json.loads(request.content), {'question': 'test', 'history': []})
            outcome = next(outcomes)
            if outcome == 'timeout':
                raise httpx.ReadTimeout('test', request=request)
            if outcome == 'offline':
                raise httpx.ConnectError('test', request=request)
            if outcome == 'malformed':
                return httpx.Response(200, content=b'{')
            if outcome == 'large':
                return httpx.Response(200, content=b' ' * (512 * 1024 + 1))
            return httpx.Response(200, json={'answer': 'Недостаточно данных', 'status': 'insufficient_data'})

        outcomes = iter(('timeout', 'offline', 'malformed', 'large', 'ok'))
        gateway = app.state.gateway
        original = gateway.client
        gateway.client = httpx.AsyncClient(base_url='http://ai:8001', transport=httpx.MockTransport(reply))
        try:
            for status in (504, 503, 502, 502, 200):
                response = self.client.post('/api/chat/answer', json={'question': 'test'})
                self.assertEqual(response.status_code, status)
                if status != 200:
                    self.assertEqual(response.json()['error']['requestId'], response.headers['X-Request-ID'])
                else:
                    self.assertEqual(response.json()['sourceVerification'], 'no_sources')
        finally:
            self.client.portal.call(gateway.client.aclose)
            gateway.client = original

    def test_overload(self):
        semaphore = app.state.semaphore

        async def saturate():
            from app.main import settings
            for _ in range(settings.max_concurrent_ai):
                await semaphore.acquire()

        self.client.portal.call(saturate)
        response = self.client.post('/api/chat/answer', json={'question': 'test'})
        self.assertEqual(response.status_code, 503)
        self.assertIn('Retry-After', response.headers)

    def test_invalid_input_and_read_only_catalog(self):
        for body in ({'question': 'x' * 4001},
                     {'question': 'test', 'history': [{'role': 'user', 'content': 'x' * 5999}] * 4},
                     {'question': 'test', 'history': [{'role': 'user', 'content': 'test'}]}):
            self.assertEqual(self.client.post('/api/chat/answer', json=body).status_code, 422)
        self.assertEqual(self.client.post('/api/chat/answer', content=b'{',
                                         headers={'Content-Type': 'application/json'}).status_code, 422)
        path = '/api/documents/' + self.doc['id']
        self.assertEqual(self.client.put(path, json={'content': 'edited'}).status_code, 405)
        self.assertEqual(self.client.get(path + '/content').json(), self.client.get(path).json())
        self.assertEqual(self.client.get(path + '/sections').status_code, 200)


if __name__ == "__main__":
    unittest.main()

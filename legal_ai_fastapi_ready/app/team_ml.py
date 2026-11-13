"""Adapt the team's ML core to the internal gateway contract."""
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import api_layer
import parsing
from fastapi import FastAPI, HTTPException, Request

from .catalog import DocumentCatalog
from .config import Settings
from .schemas import AnswerRequest, AnswerResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.load()
    catalog = DocumentCatalog(settings.kb_dir, settings.catalog_db)
    catalog.initialize()
    corpus = parsing.parse_knowledge_base(str(settings.kb_dir))
    import json
    manifest = json.loads((settings.kb_dir / 'manifest.json').read_text(encoding='utf-8'))
    by_file = {entry['filename']: catalog.get(entry['id']) for entry in manifest}
    app.state.documents = {doc['doc_id']: by_file[Path(doc['file']).name]
                           for doc in corpus['docs']}
    api_layer.warmup()
    app.state.configured = bool(api_layer.sol.API_BASE and api_layer.sol.LLM_KEY and os.getenv('LLM_MODEL'))
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get('/health')
def health(request: Request):
    if not request.app.state.configured:
        raise HTTPException(503, 'Model unavailable')
    return {'status': 'ok'}


@app.post('/api/v1/answer', response_model=AnswerResponse)
def answer(body: AnswerRequest, request: Request):
    key = os.getenv('ML_API_KEY', '')
    presented = request.headers.get('X-Internal-API-Key', '')
    if key and not secrets.compare_digest(key.encode(), presented.encode()):
        raise HTTPException(401, 'Unauthorized')
    if not request.app.state.configured:
        raise HTTPException(503, 'Model unavailable')
    result = api_layer.answer(body.question, [item.model_dump() for item in body.history])
    sources = []
    for item in result['sources']:
        document = request.app.state.documents.get(item['documentId'])
        quote = ' '.join(item['quote'].split())
        if document and quote and quote in ' '.join(document['content'].split()):
            sources.append({'documentId': document['id'], 'documentName': document['name'],
                            'section': item['section'], 'quote': quote})
    if result['sources'] and not sources or result['status'] in {'answered', 'incorrect_premise'} and not sources:
        raise HTTPException(502, 'Unable to verify AI citations')
    return {'answer': result['answer'], 'status': result['status'], 'sources': sources}

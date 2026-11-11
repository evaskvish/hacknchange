"""Internal ML service. Run separately from the public FastAPI gateway."""
import asyncio
import logging
import os
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from .catalog import DocumentCatalog
from .config import Settings
from .rag import RAGGateway
from .schemas import AnswerRequest, AnswerResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.load()
    catalog = DocumentCatalog(settings.kb_dir, settings.catalog_db)
    catalog.initialize()
    app.state.key = os.getenv('ML_API_KEY', '')
    app.state.timeout = settings.ai_timeout_seconds
    url = os.getenv('LLM_BASE_URL', '').strip()
    key = os.getenv('LLM_API_KEY', '').strip()
    model = os.getenv('LLM_MODEL', '').strip()
    app.state.gateway = None
    if url and key and model:
        try:
            app.state.gateway = RAGGateway(catalog, url, key, model, settings.ai_timeout_seconds)
        except ValueError:
            logging.getLogger(__name__).warning('Invalid model configuration. Check LLM_BASE_URL, LLM_API_KEY and LLM_MODEL.')
    else:
        logging.getLogger(__name__).warning('Model configuration missing. Chat generation is unavailable.')
    try:
        yield
    finally:
        if app.state.gateway is not None:
            await app.state.gateway.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get('/health')
async def health(request: Request):
    if request.app.state.gateway is None:
        raise HTTPException(503, 'Model unavailable')
    return {'status': 'ok'}


@app.post('/api/v1/answer', response_model=AnswerResponse)
async def answer(body: AnswerRequest, request: Request):
    key = request.app.state.key
    presented = request.headers.get('X-Internal-API-Key', '')
    if key and not secrets.compare_digest(key.encode(), presented.encode()):
        raise HTTPException(401, 'Unauthorized')
    if request.app.state.gateway is None:
        raise HTTPException(503, 'Model unavailable')
    try:
        return await asyncio.wait_for(request.app.state.gateway.answer(body), request.app.state.timeout)
    except TimeoutError:
        raise HTTPException(504, 'Model timeout') from None

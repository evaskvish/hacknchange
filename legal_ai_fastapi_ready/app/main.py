import asyncio
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, Query
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from .catalog import DocumentCatalog
from .config import Settings
from .limits import BodyLimitMiddleware, RateLimiter
from .ml import MLGateway
from starlette.exceptions import HTTPException as StarletteHTTPException
from .schemas import AnswerRequest, VerifiedAnswerResponse, DocumentPage, DocumentDetail

LOG = logging.getLogger('legal_backend')
settings = Settings.load()


@asynccontextmanager
async def lifespan(app: FastAPI):
    catalog = DocumentCatalog(settings.kb_dir, settings.catalog_db)
    catalog.initialize()  # fail startup if KB is missing, tampered with or malformed
    app.state.catalog = catalog
    app.state.limiter = RateLimiter(settings.rate_per_minute)
    app.state.global_limiter = RateLimiter(120)
    app.state.semaphore = asyncio.Semaphore(settings.max_concurrent_ai)
    app.state.gateway = MLGateway(settings.ml_base_url, settings.ml_api_key, settings.ai_timeout_seconds, settings.max_concurrent_ai)
    try:
        yield
    finally:
        await app.state.gateway.close()


app = FastAPI(title='Legal AI Gateway', version='1.0.0', lifespan=lifespan, docs_url='/docs' if os.getenv('ENABLE_DOCS', 'true').lower() == 'true' else None, redoc_url=None, openapi_url='/openapi.json' if os.getenv('ENABLE_DOCS', 'true').lower() == 'true' else None)
app.add_middleware(CORSMiddleware, allow_origins=list(settings.allowed_origins), allow_credentials=False, allow_methods=['GET','POST'], allow_headers=['Content-Type','X-Request-ID'], max_age=600)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))
app.add_middleware(BodyLimitMiddleware, max_bytes=settings.max_body_bytes)


@app.middleware('http')
async def security_headers(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.monotonic()
    try:
        if not request.app.state.global_limiter.allow('all'):
            response = error_response(request, 429, "Слишком много запросов", {"Retry-After":"60"})
        else:
            response = await call_next(request)
    except Exception:
        LOG.exception('unhandled request error id=%s', request_id)
        response = error_response(request, 500, 'Внутренняя ошибка')
    response.headers['X-Request-ID'] = request_id
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Cache-Control'] = 'no-store'
    if request.url.path != '/docs':
        response.headers['Content-Security-Policy'] = "default-src 'none'; frame-ancestors 'none'"
    response.headers['X-Frame-Options'] = 'DENY'
    LOG.info('request id=%s method=%s path=%s status=%s elapsed_ms=%d', request_id, request.method, request.url.path, response.status_code, int(1000*(time.monotonic()-start)))
    return response


ERROR_CODES = {400: 'BAD_REQUEST', 404: 'NOT_FOUND', 405: 'METHOD_NOT_ALLOWED',
               413: 'BODY_TOO_LARGE', 422: 'INVALID_REQUEST', 429: 'RATE_LIMITED',
               502: 'INVALID_ML_RESPONSE', 503: 'ML_UNAVAILABLE', 504: 'ML_TIMEOUT',
               500: 'INTERNAL_ERROR'}


def error_response(request, status, message, headers=None):
    return JSONResponse(status_code=status, headers=headers, content={'error': {
        'code': ERROR_CODES.get(status, 'HTTP_ERROR'), 'message': message,
        'requestId': request.state.request_id,
    }})


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    return error_response(request, exc.status_code, exc.detail, exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return error_response(request, 422, 'Некорректный запрос')


def client_ip(request: Request) -> str:
    # Never trust X-Forwarded-For directly; if behind proxy, configure uvicorn
    # --proxy-headers --forwarded-allow-ips with exact trusted gateway addresses.
    return request.client.host if request.client else 'unknown'


@app.get('/health/live')
@app.get('/health')
async def health():
    return {'status':'ok'}


@app.get('/health/ready')
async def ready(request: Request):
    try:
        total, _ = await asyncio.to_thread(request.app.state.catalog.list, 1, 1, '')
        if total < 1:
            raise RuntimeError('no knowledge base')
        if settings.readiness_needs_ml:
            if not await request.app.state.gateway.ready():
                raise RuntimeError('ML offline')
        return {'status':'ready', 'documents':total}
    except Exception:
        raise HTTPException(status_code=503, detail='Service not ready') from None


@app.get('/api/documents', response_model=DocumentPage)
def documents(request: Request, page: int = Query(1, ge=1, le=100000), page_size: int = Query(25, ge=1, le=100), q: str = Query('', max_length=100)):
    total, items = request.app.state.catalog.list(page, page_size, q)
    return {'total':total, 'items':items}


@app.get('/api/documents/{document_id}', response_model=DocumentDetail)
def document(document_id: str, request: Request):
    if len(document_id) > 128 or not document_id.startswith('doc-'):
        raise HTTPException(404, 'Document not found')
    try:
        result = request.app.state.catalog.get(document_id)
    except (OSError, ValueError):
        raise HTTPException(503, 'Document unavailable') from None
    if result is None:
        raise HTTPException(404, 'Document not found')
    return result


@app.get('/api/documents/{document_id}/content')
def document_content(document_id: str, request: Request):
    return document(document_id, request)


@app.get('/api/documents/{document_id}/sections')
def document_sections(document_id: str, request: Request):
    content = document(document_id, request)['content']
    # Only index explicitly labelled headings. Offsets index the original text.
    headings = list(re.finditer(r'(?m)^[ \t]*(?P<label>(?:Статья|Раздел|Глава)[ \t]+[0-9]+(?:\.[0-9]+)*)\b[^\r\n]*', content))
    return {'items': [
        {'section': heading['label'], 'start': heading.start(), 'end': end,
         'content': content[heading.start():end]}
        for heading, end in zip(headings, [h.start() for h in headings[1:]] + [len(content)])
    ]}


async def wait_for_disconnect(request: Request):
    while (await request.receive())['type'] != 'http.disconnect':
        pass


async def request_ml(body: AnswerRequest, request: Request):
    generation = asyncio.create_task(request.app.state.gateway.answer(body))
    disconnect = asyncio.create_task(wait_for_disconnect(request))
    try:
        done, _ = await asyncio.wait(
            {generation, disconnect}, timeout=settings.ai_timeout_seconds,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if generation in done:
            return generation.result()
        if disconnect in done:
            raise HTTPException(499, 'Клиент отключился')
        raise HTTPException(504, 'Истёк тайм-аут сервиса ответов')
    finally:
        for task in (generation, disconnect):
            if not task.done():
                task.cancel()
        await asyncio.gather(generation, disconnect, return_exceptions=True)


@app.post('/api/chat/answer', response_model=VerifiedAnswerResponse)
async def chat_answer(body: AnswerRequest, request: Request):
    if not request.app.state.limiter.allow(client_ip(request)):
        raise HTTPException(status_code=429, detail='Rate limit exceeded', headers={'Retry-After':'60'})
    sem = request.app.state.semaphore
    try:
        await asyncio.wait_for(sem.acquire(), timeout=0.1)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=503, detail='AI service is busy', headers={'Retry-After':'3'}) from None
    try:
        response = await request_ml(body, request)
        documents_by_id = {}
        for source in response.sources:
            try:
                if source.documentId not in documents_by_id:
                    documents_by_id[source.documentId] = await asyncio.to_thread(
                        request.app.state.catalog.get, source.documentId)
                known = documents_by_id[source.documentId]
                correct_quote = known is not None and (
                    ' '.join(source.quote.split()) in ' '.join(known['content'].split()))
            except (OSError, ValueError):
                raise HTTPException(502, 'Unable to verify AI citation') from None
            if known is None or not correct_quote or known['name'] != source.documentName:
                LOG.warning('AI citation failed verification document_id=%s', source.documentId)
                raise HTTPException(502, 'Unable to verify AI citation')
        if response.status in {'answered', 'incorrect_premise'} and not response.sources:
            raise HTTPException(502, 'AI answer has no verified citations')
        return VerifiedAnswerResponse(**response.model_dump(),
                                      sourceVerification='verified' if response.sources else 'no_sources')
    finally:
        sem.release()

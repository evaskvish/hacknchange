"""Explicit integration-test stub, not a RAG/LLM implementation."""
from fastapi import FastAPI
from app.schemas import AnswerRequest, AnswerResponse

app = FastAPI(title='ML stub — not a legal answering engine')

@app.get('/health')
def health():
    return {'status':'ok'}

@app.post('/api/v1/answer', response_model=AnswerResponse)
def answer(body: AnswerRequest):
    return {
        'answer':'Тестовый ML-сервис не выполняет юридический поиск и не может дать подтверждённый ответ.',
        'status':'insufficient_data',
        'sources':[],
    }

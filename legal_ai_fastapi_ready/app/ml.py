"""HTTP integration ONLY. ML team owns RAG and LLM; never fabricate an answer."""
import httpx
from fastapi import HTTPException
from pydantic import ValidationError
from .schemas import AnswerRequest, AnswerResponse


class MLGateway:
    def __init__(self, base_url: str, api_key: str, timeout: int, max_connections: int = 5):
        headers = {'X-Internal-API-Key': api_key} if api_key else {}
        self.client = httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(timeout, connect=5.0), headers=headers, follow_redirects=False, trust_env=False, limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections))

    async def ready(self) -> bool:
        response = await self.client.get('/health', timeout=2)
        return response.status_code == 200

    async def close(self):
        await self.client.aclose()

    async def answer(self, question: AnswerRequest) -> AnswerResponse:
        try:
            async with self.client.stream('POST', '/api/v1/answer', json=question.model_dump(),
                                          headers={'Accept-Encoding': 'identity'}) as response:
                if response.status_code != 200:
                    status = 502
                    if response.status_code in {503, 504}:
                        status = response.status_code
                    elif response.status_code == 429 or response.status_code >= 500 and response.status_code != 502:
                        status = 503
                    raise HTTPException(status, 'Сервис ответов временно недоступен')
                if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                    raise ValueError('Unsupported response encoding')
                content = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=16384):
                    if len(content) + len(chunk) > 512 * 1024:
                        raise ValueError('ML response too large')
                    content.extend(chunk)
            return AnswerResponse.model_validate_json(content)
        except httpx.TimeoutException:
            raise HTTPException(504, 'Истёк тайм-аут сервиса ответов') from None
        except httpx.TransportError:
            raise HTTPException(status_code=503, detail='AI service unavailable') from None
        except (ValueError, ValidationError, TypeError):
            raise HTTPException(status_code=502, detail='Invalid AI service response') from None

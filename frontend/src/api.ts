import type { Answer, Document, Message } from './types'

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, options)
  } catch (error) {
    if (options?.signal?.aborted) throw error
    throw new Error('Не удалось подключиться к серверу.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    const fallback = response.status === 503 ? 'Сервис ответов временно недоступен.' : 'Не удалось выполнить запрос.'
    throw new Error(data?.error?.message || fallback)
  }
  if (!data) throw new Error('Сервер вернул ответ в неизвестном формате.')
  return data
}

export function ask(question: string, messages: Message[], signal: AbortSignal) {
  const history: Pick<Message, 'role' | 'content'>[] = []
  let length = 0
  let characters = 0
  for (const message of messages.slice(-20).reverse()) {
    if (!history.length && message.role === 'user' && message.content === question) continue
    const content = message.content.slice(0, 6000)
    // Keep the encoded JSON comfortably within the API body limit.
    const bytes = new TextEncoder().encode(JSON.stringify({ role: message.role, content })).length
    if (length + bytes > 19000 || characters + content.length > 18000) break
    characters += content.length
    length += bytes
    history.unshift({ role: message.role, content })
  }
  return request<Answer>('/api/chat/answer', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, history }), signal,
  })
}

export function getDocument(id: string, signal: AbortSignal) {
  return request<Document>('/api/documents/' + encodeURIComponent(id) + '/content', { signal })
}


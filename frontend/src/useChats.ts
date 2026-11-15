import { useEffect, useRef, useState } from 'react'
import { ask } from './api'
import { deleteChat, loadChats, saveChat } from './storage'
import type { Chat, Message } from './types'

export function useChats() {
  const [chats, setChats] = useState<Chat[]>([])
  const data = useRef<Chat[]>([])
  const [active, setActive] = useState<string>()
  const [loading, setLoading] = useState(true)
  const [storageError, setStorageError] = useState('')
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [pending, setPending] = useState<string[]>([])
  const requests = useRef(new Map<string, AbortController>())

  useEffect(() => {
    const activeRequests = requests.current
    let mounted = true
    loadChats().then(rows => {
      if (!mounted) return
      data.current = rows.sort((a, b) => b.updatedAt - a.updatedAt)
      setChats(data.current)
      setActive(data.current[0]?.id)
    }).catch(() => {
      if (mounted) setStorageError('Не удалось открыть локальную историю.')
    }).finally(() => {
      if (mounted) setLoading(false)
    })
    return () => {
      mounted = false
      activeRequests.forEach(request => request.abort())
    }
  }, [])

  function persist(chat: Chat) {
    data.current = [chat, ...data.current.filter(item => item.id !== chat.id)]
      .sort((a, b) => b.updatedAt - a.updatedAt)
    setChats(data.current)
    void saveChat(chat).catch(() => setStorageError('Не удалось сохранить изменения в браузере.'))
  }

  function remove(id: string) {
    requests.current.get(id)?.abort()
    data.current = data.current.filter(chat => chat.id !== id)
    setChats(data.current)
    if (active === id) setActive(data.current[0]?.id)
    void deleteChat(id).catch(() => setStorageError('Не удалось удалить чат из локальной истории.'))
  }

  function rename(id: string, title: string) {
    const chat = data.current.find(item => item.id === id)
    if (chat && title.trim()) persist({ ...chat, title: title.trim().slice(0, 80) })
  }

  async function generate(chat: Chat, question: Message) {
    if (requests.current.has(chat.id)) return
    const controller = new AbortController()
    requests.current.set(chat.id, controller)
    setPending(ids => [...ids, chat.id])
    setErrors(current => ({ ...current, [chat.id]: '' }))
    try {
      const result = await ask(question.content, chat.messages.slice(0, -1), controller.signal)
      const latest = data.current.find(item => item.id === chat.id)
      if (latest && !controller.signal.aborted) {
        const createdAt = Date.now()
        persist({ ...latest, updatedAt: createdAt, messages: [...latest.messages, {
          id: crypto.randomUUID(), role: 'assistant', content: result.answer,
          status: result.status, sources: result.sources, createdAt,
        }] })
      }
    } catch (error) {
      if (!controller.signal.aborted) setErrors(current => ({
        ...current, [chat.id]: error instanceof Error ? error.message : 'Запрос завершился ошибкой.',
      }))
    } finally {
      if (requests.current.get(chat.id) === controller) {
        requests.current.delete(chat.id)
        setPending(ids => ids.filter(id => id !== chat.id))
      }
    }
  }

  function send(content: string) {
    if (loading || !content.trim() || (active && requests.current.has(active))) return
    const now = Date.now()
    const existing = data.current.find(chat => chat.id === active)
    const message: Message = { id: crypto.randomUUID(), role: 'user', content: content.trim(), createdAt: now }
    const chat = {
      id: existing?.id ?? crypto.randomUUID(), title: existing?.title ?? content.trim().slice(0, 64),
      messages: [...(existing?.messages ?? []), message], updatedAt: now,
    }
    persist(chat)
    setActive(chat.id)
    void generate(chat, message)
  }

  function stop() {
    if (!active) return
    const controller = requests.current.get(active)
    if (!controller) return
    requests.current.delete(active)
    controller.abort()
    setPending(ids => ids.filter(id => id !== active))
    setErrors(current => ({ ...current, [active]: 'Запрос остановлен.' }))
  }

  function retry() {
    const chat = data.current.find(item => item.id === active)
    const last = chat?.messages.at(-1)
    if (chat && last?.role === 'user') void generate(chat, last)
  }

  return { chats, chat: chats.find(item => item.id === active), select: setActive, send, retry, stop,
    rename, remove, loading, storageError, pending: !!active && pending.includes(active),
    error: active ? errors[active] : undefined }
}


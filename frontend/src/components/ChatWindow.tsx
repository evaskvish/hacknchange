import { useEffect, useRef, useState } from 'react'
import type { Message, Source, Status } from '../types'

const examples = [
  ['Договор аренды', 'Какая арендная плата по договору с ООО «Северный Склад» и до какого числа её нужно вносить?'],
  ['Трудовое право', 'Какой максимальный срок испытания можно установить главному бухгалтеру?'],
  ['Редакция на дату', 'Договор на 12 млн рублей заключали в августе 2024 года. Нужно ли было одобрение генерального директора?'],
]

const labels: Record<Status, string> = {
  answered: 'Ответ по источникам', insufficient_data: 'Недостаточно данных',
  incorrect_premise: 'Уточнение предпосылки', clarification_needed: 'Нужно уточнение',
  out_of_scope: 'Вне области базы знаний',
}

export function AnswerStatus({ status }: { status: Status }) {
  return <span className={'status ' + status}>{labels[status]}</span>
}

export function SourceLink({ source, onOpen }: { source: Source; onOpen: (source: Source) => void }) {
  return <button className="source" onClick={() => onOpen(source)}>
    <span aria-hidden="true">↗</span> {source.documentName}{source.section && ' · ' + source.section}
  </button>
}

function AnswerText({ text, sources, onOpen }: { text: string; sources: Source[]; onOpen: (source: Source) => void }) {
  function inline(line: string) {
    return line.split(/(\[[^\]\n]+\]|\*\*[^*]+\*\*)/g).map((part, index) => {
      const label = part.slice(1, -1).trim()
      const source = part.startsWith('[') && part.endsWith(']') && sources.find(item =>
        label === item.documentName || label.startsWith(item.documentName + ',') || label === item.documentId)
      if (source) return <button key={index} className="inline-source" onClick={() => onOpen(source)}>{part}</button>
      if (part.startsWith('**') && part.endsWith('**')) return <strong key={index}>{part.slice(2, -2)}</strong>
      return part
    })
  }
  return <div className="answer-text">{text.trim().split(/\n\s*\n/).map((paragraph, index) => {
    const lines = paragraph.split('\n')
    if (lines.every(line => /^\s*[-•*] /.test(line))) return <ul key={index}>
      {lines.map((line, i) => <li key={i}>{inline(line.replace(/^\s*[-•*] /, ''))}</li>)}</ul>
    if (lines.every(line => /^\s*\d+[.)] /.test(line))) return <ol key={index}>
      {lines.map((line, i) => <li key={i}>{inline(line.replace(/^\s*\d+[.)] /, ''))}</li>)}</ol>
    return <p key={index}>{inline(paragraph)}</p>
  })}</div>
}

export function ChatMessage({ message, onOpen }: { message: Message; onOpen: (source: Source) => void }) {
  const [copyState, setCopyState] = useState('')
  const sources = message.sources ?? []
  return <article className={'message ' + message.role} aria-label={message.role === 'user' ? 'Ваш вопрос' : 'Ответ ассистента'}>
    {message.role === 'user' ? <p>{message.content}</p> : <>
      <div className="message-meta"><strong>Ассистент</strong>{message.status && <AnswerStatus status={message.status} />}</div>
      <AnswerText text={message.content} sources={sources} onOpen={onOpen} />
      {sources.length > 0 && <div className="sources" aria-label="Источники">{sources.map((source, index) =>
        <SourceLink key={index} source={source} onOpen={onOpen} />)}</div>}
      <button className="copy" onClick={async () => {
        try { await navigator.clipboard.writeText(message.content); setCopyState('Скопировано') }
        catch { setCopyState('Не удалось скопировать') }
      }}>{copyState || 'Копировать ответ'}</button>
    </>}
  </article>
}

export function LoadingIndicator() {
  return <div className="pending" role="status"><span aria-hidden="true" /> Ищем ответ в документах…</div>
}

export function ChatInput({ onSend, onStop, pending, disabled }: { onSend: (text: string) => void; onStop: () => void; pending: boolean; disabled: boolean }) {
  const [draft, setDraft] = useState('')
  function send() {
    if (disabled || pending || !draft.trim()) return
    onSend(draft)
    setDraft('')
  }
  return <form className="composer" onSubmit={event => { event.preventDefault(); send() }}>
    <div className="input-box">
      <textarea aria-label="Юридический вопрос" placeholder="Задайте вопрос по документам…" rows={2} maxLength={4000}
        value={draft} onChange={event => setDraft(event.target.value)}
        onKeyDown={event => {
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault()
            send()
          }
        }} />
      <button className="primary send" type={pending ? 'button' : 'submit'}
        disabled={!pending && (disabled || !draft.trim())}
        onClick={pending ? onStop : undefined}
        title={pending ? 'Остановить ответ' : 'Отправить вопрос'}
        aria-label={pending ? 'Остановить ответ' : 'Отправить вопрос'}>
        {pending ? <span className="stop-symbol" aria-hidden="true" /> : <span aria-hidden="true">↑</span>}
      </button>
    </div>
    <small>Enter — отправить · Shift + Enter — новая строка</small>
  </form>
}

export function ChatWindow({ messages, pending, error, loading, onSend, onRetry, onStop, onOpen }: {
  messages: Message[]; pending: boolean; error?: string; loading: boolean
  onSend: (text: string) => void; onRetry: () => void; onStop: () => void; onOpen: (source: Source) => void
}) {
  const end = useRef<HTMLDivElement>(null)
  const unanswered = !pending && messages.at(-1)?.role === 'user'
  useEffect(() => { end.current?.scrollIntoView({ block: 'end' }) }, [messages, pending, error])
  return <main className="chat-window">
    <div className="chat-scroll">
      {messages.length === 0 ? <div className="welcome">
        <span className="welcome-mark" aria-hidden="true">§</span>
        <h1>Чем могу помочь?</h1>
        <p>Задайте вопрос по документам. Ассистент покажет источники, на которых основан ответ.</p>
        <div className="example-grid" aria-label="Примеры вопросов">
          {examples.map(([title, question]) => <button key={title} type="button"
            disabled={loading || pending} onClick={() => onSend(question)}>
            <strong>{title}<span aria-hidden="true">↗</span></strong>
            <span>{question}</span>
          </button>)}
        </div>
      </div> : <div className="messages">
        {messages.map(message => <ChatMessage key={message.id} message={message} onOpen={onOpen} />)}
        {pending && <LoadingIndicator />}
        {unanswered && <div className="alert" role="status">
          <span>{error || 'Ответ ещё не получен.'}</span><button onClick={onRetry}>Повторить</button>
        </div>}
        <div ref={end} />
      </div>}
    </div>
    <ChatInput onSend={onSend} onStop={onStop} pending={pending} disabled={loading} />
  </main>
}

import { useEffect, useRef, useState } from 'react'
import { getDocument } from '../api'
import type { Document, Source } from '../types'

function locate(content: string, quote: string): [number, number] | undefined {
  const normalized = quote.trim().replace(/\s+/g, ' ')
  if (!normalized) return
  const exact = content.indexOf(quote)
  if (exact !== -1) return [exact, exact + quote.length]
  const words = normalized.split(' ').map(word => word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  const match = new RegExp(words.join('\\s+')).exec(content)
  if (match) return [match.index, match.index + match[0].length]
}

export function DocumentViewer({ source, close, focused, toggleFocus }: { source: Source; close: () => void; focused: boolean; toggleFocus: () => void }) {
  const [document, setDocument] = useState<Document>()
  const [error, setError] = useState('')
  const mark = useRef<HTMLElement>(null)
  const heading = useRef<HTMLHeadingElement>(null)
  const range = document && locate(document.content, source.quote)
  useEffect(() => {
    const controller = new AbortController()
    getDocument(source.documentId, controller.signal).then(value => {
      if (!controller.signal.aborted) setDocument(value)
    }).catch(error => {
      if (!controller.signal.aborted) setError(error instanceof Error ? error.message : 'Не удалось открыть документ.')
    })
    heading.current?.focus()
    return () => controller.abort()
  }, [source.documentId])
  useEffect(() => { mark.current?.scrollIntoView({ block: 'center' }) }, [document])
  return <aside className="document-panel" aria-label="Просмотр документа" onKeyDown={event => {
    if (event.key === 'Escape') { if (focused) toggleFocus(); else close() }
  }}>
    <header className="document-header">
      <div><small>Источник {source.section && '· ' + source.section}</small>
        <h2 ref={heading} tabIndex={-1}>{source.documentName}</h2></div>
      <div className="document-actions">
        <button className="icon-button focus-document" aria-pressed={focused} onClick={toggleFocus}
          title={focused ? 'Вернуть в панель' : 'Развернуть документ'}
          aria-label="Режим фокуса">{focused ? '↙' : '⤢'}</button>
        <button className="icon-button" onClick={close} aria-label="Закрыть документ">×</button>
      </div>
    </header>
    <div className="document-scroll">
      {error && <p className="alert" role="alert">{error}</p>}
      {!document && !error && <p role="status" className="muted">Открываем документ…</p>}
      {document && !range && <p className="alert">Цитата не найдена в тексте документа.</p>}
      {document && <div className="document-text">{range ? <>
        {document.content.slice(0, range[0])}<mark ref={mark}>{document.content.slice(...range)}</mark>
        {document.content.slice(range[1])}
      </> : document.content}</div>}
    </div>
  </aside>
}

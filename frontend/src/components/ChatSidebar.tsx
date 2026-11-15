import { useState } from 'react'
import type { Chat } from '../types'

export function ChatSidebar({ chats, active, open, loading, onSelect, onClose, onRename, onDelete }: {
  chats: Chat[]; active?: string; open: boolean; loading: boolean
  onSelect: (id?: string) => void; onClose: () => void
  onRename: (id: string, title: string) => void; onDelete: (id: string) => void
}) {
  const [editing, setEditing] = useState<string>()
  const [title, setTitle] = useState('')
  const [query, setQuery] = useState('')
  const visibleChats = chats.filter(chat => chat.title.toLocaleLowerCase('ru').includes(query.trim().toLocaleLowerCase('ru')))
  return <>
    {open && <button className="scrim" onClick={onClose} aria-label="Закрыть историю" />}
    <aside className={'sidebar' + (open ? ' is-open' : '')} aria-label="История чатов">
      <button className="primary new-chat" onClick={() => onSelect()} disabled={loading}>＋ Новый чат</button>
      <h2>История</h2>
      {loading && <p className="muted">Загружаем чаты…</p>}
      {!loading && chats.length === 0 && <p className="muted">Здесь появятся ваши чаты.</p>}
      {chats.length > 0 && <input className="chat-search" type="search" aria-label="Поиск чатов"
        placeholder="Поиск по названию" value={query} onChange={event => setQuery(event.target.value)} />}
      {chats.length > 0 && visibleChats.length === 0 && <p className="muted" role="status">Чаты не найдены.</p>}
      <ul className="chat-list">{visibleChats.map(chat => <li key={chat.id} className={active === chat.id ? 'selected' : ''}>
        {editing === chat.id ? <form onSubmit={event => {
          event.preventDefault()
          onRename(chat.id, title)
          setEditing(undefined)
        }}>
          <input autoFocus aria-label="Название чата" maxLength={80} value={title}
            onChange={event => setTitle(event.target.value)} onKeyDown={event => {
              if (event.key === 'Escape') setEditing(undefined)
            }} />
          <button aria-label="Сохранить название">✓</button>
        </form> : <>
          <button className="chat-title" aria-current={active === chat.id ? 'true' : undefined}
            title={chat.title} onClick={() => onSelect(chat.id)}>{chat.title}</button>
          <button className="icon-button" aria-label={'Переименовать ' + chat.title} title="Переименовать"
            onClick={() => { setTitle(chat.title); setEditing(chat.id) }}>✎</button>
          <button className="icon-button" aria-label={'Удалить ' + chat.title} title="Удалить"
            onClick={() => { if (window.confirm('Удалить этот чат?')) onDelete(chat.id) }}>×</button>
        </>}
      </li>)}</ul>
      <p className="sidebar-footer">История хранится в этом браузере</p>
    </aside>
  </>
}

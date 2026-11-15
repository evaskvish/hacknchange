import { useState } from 'react'
import type { CSSProperties, ReactNode } from 'react'
import psbLogo from '../assets/psb-logo.svg'
import psbLogoDark from '../assets/psb-logo-dark.svg'

function readPreference(key: string) {
  try { return localStorage.getItem(key) } catch { return null }
}

function savePreference(key: string, value: string) {
  try { localStorage.setItem(key, value) } catch { /* Storage can be disabled. */ }
}

function ResizeHandle({ label, side, width, setWidth }: {
  label: string; side: 'left' | 'right'; width: number; setWidth: (value: number) => void
}) {
  const minimum = side === 'left' ? 176 : 280
  const maximum = side === 'left' ? 336 : 512
  function resize(value: number) {
    const next = Math.round(Math.max(minimum, Math.min(maximum, value)))
    setWidth(next)
    savePreference('psb-panel-' + side, String(next))
  }
  return <div className={'resize-handle ' + side} role="separator" tabIndex={0}
    aria-label={label} aria-orientation="vertical" aria-valuemin={minimum}
    aria-valuemax={maximum} aria-valuenow={width}
    onPointerDown={event => {
      if (event.button === 0) event.currentTarget.setPointerCapture(event.pointerId)
    }}
    onPointerMove={event => {
      if (!event.currentTarget.hasPointerCapture(event.pointerId)) return
      const bounds = event.currentTarget.parentElement!.getBoundingClientRect()
      resize(side === 'left' ? event.clientX - bounds.left : bounds.right - event.clientX)
    }}
    onDoubleClick={() => resize(side === 'left' ? 272 : 416)}
    onKeyDown={event => {
      const step = side === 'left' ? 16 : -16
      const values: Record<string, number> = {
        ArrowLeft: width - step, ArrowRight: width + step, Home: minimum, End: maximum,
      }
      const next = values[event.key]
      if (typeof next === 'number') { event.preventDefault(); resize(next) }
    }} />
}

export function AppLayout({ header, sidebar, chat, document, focused }: {
  header: ReactNode; sidebar: ReactNode; chat: ReactNode; document: ReactNode; focused: boolean
}) {
  const [left, setLeft] = useState(() => Math.max(176, Math.min(336, Number(readPreference('psb-panel-left')) || 272)))
  const [right, setRight] = useState(() => Math.max(280, Math.min(512, Number(readPreference('psb-panel-right')) || 416)))
  const [dark, setDark] = useState(() => {
    const saved = readPreference('psb-theme')
    return saved ? saved === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches
  })
  return <div className="app" data-theme={dark ? 'dark' : 'light'}>
    <div className="header-row">{header}
      <button type="button" className="theme-toggle" aria-label="Тёмная тема" aria-pressed={dark}
        title={dark ? 'Светлая тема' : 'Тёмная тема'}
        onClick={() => { setDark(!dark); savePreference('psb-theme', dark ? 'light' : 'dark') }}>
        <span aria-hidden="true">{dark ? '☀' : '☾'}</span>
      </button>
    </div>
    <div className={'workspace' + (focused && document ? ' document-focus' : '')}
      style={{ '--history-width': left + 'px', '--document-width': right + 'px' } as CSSProperties}>
      {sidebar}{chat}{document}
      <ResizeHandle label="Ширина истории чатов" side="left" width={left} setWidth={setLeft} />
      {document && <ResizeHandle label="Ширина документа" side="right" width={right} setWidth={setRight} />}
    </div>
  </div>
}

export function Header({ toggleChats }: { toggleChats: () => void }) {
  return <header className="topbar">
    <button className="mobile-menu" onClick={toggleChats} aria-label="История чатов">☰</button>
    <img className="brand brand-light" src={psbLogo} alt="ПСБ" /><img className="brand brand-dark" src={psbLogoDark} alt="ПСБ" /><span className="brand-divider" />
    <span className="product">Юридический AI-ассистент</span>
  </header>
}

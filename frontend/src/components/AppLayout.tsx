import type { ReactNode } from 'react'

export function AppLayout({ header, sidebar, chat, document }: {
  header: ReactNode; sidebar: ReactNode; chat: ReactNode; document: ReactNode
}) {
  return <div className="app">{header}<div className="workspace">{sidebar}{chat}{document}</div></div>
}

export function Header({ toggleChats }: { toggleChats: () => void }) {
  return <header className="topbar">
    <button className="mobile-menu" onClick={toggleChats} aria-label="История чатов">☰</button>
    <span className="brand">ПСБ</span><span className="brand-divider" />
    <span className="product">Юридический AI-ассистент</span>
  </header>
}

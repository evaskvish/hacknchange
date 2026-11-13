import type { ReactNode } from 'react'
import psbLogo from '../assets/psb-logo.svg'

export function AppLayout({ header, sidebar, chat, document }: {
  header: ReactNode; sidebar: ReactNode; chat: ReactNode; document: ReactNode
}) {
  return <div className="app">{header}<div className="workspace">{sidebar}{chat}{document}</div></div>
}

export function Header({ toggleChats }: { toggleChats: () => void }) {
  return <header className="topbar">
    <button className="mobile-menu" onClick={toggleChats} aria-label="История чатов">☰</button>
    <img className="brand" src={psbLogo} alt="ПСБ" /><span className="brand-divider" />
    <span className="product">Юридический AI-ассистент</span>
  </header>
}

import { useRef, useState } from 'react'
import { AppLayout, Header } from './components/AppLayout'
import { ChatSidebar } from './components/ChatSidebar'
import { ChatWindow } from './components/ChatWindow'
import { DocumentViewer } from './components/DocumentViewer'
import { useChats } from './useChats'
import type { Source } from './types'
import './App.css'

export default function App() {
  const state = useChats()
  const [historyOpen, setHistoryOpen] = useState(false)
  const [source, setSource] = useState<Source>()
  const [focused, setFocused] = useState(false)
  const previousFocus = useRef<HTMLElement>(null)
  function select(id?: string) {
    state.select(id)
    setHistoryOpen(false)
    setSource(undefined)
  }
  return <AppLayout focused={focused}
    header={<Header toggleChats={() => setHistoryOpen(open => !open)} />}
    sidebar={<ChatSidebar chats={state.chats} active={state.chat?.id} open={historyOpen}
      loading={state.loading} onSelect={select} onClose={() => setHistoryOpen(false)}
      onRename={state.rename} onDelete={id => {
        state.remove(id)
        if (state.chat?.id === id) setSource(undefined)
      }} />}
    chat={<div className="chat-pane">
      {state.storageError && <div className="alert storage-error" role="alert">{state.storageError}</div>}
      <ChatWindow key={state.chat?.id ?? 'new'} messages={state.chat?.messages ?? []}
        error={state.error} pending={state.pending} loading={state.loading} onSend={state.send}
        onRetry={state.retry} onStop={state.stop} onOpen={item => {
          previousFocus.current = window.document.activeElement as HTMLElement
          setFocused(false)
          setSource(item)
        }} />
    </div>}
    document={source && <DocumentViewer key={JSON.stringify(source)} source={source} focused={focused} toggleFocus={() => setFocused(value => !value)} close={() => {
      setSource(undefined)
      previousFocus.current?.focus()
    }} />}
  />
}

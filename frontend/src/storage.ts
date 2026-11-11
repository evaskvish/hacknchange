import type { Chat } from './types'

let connection: Promise<IDBDatabase> | undefined

function database() {
  connection ??= new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open('psb-legal-assistant', 1)
    request.onupgradeneeded = () => request.result.createObjectStore('chats', { keyPath: 'id' })
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  }).catch(error => {
    connection = undefined
    throw error
  })
  return connection
}

async function transact<T>(mode: IDBTransactionMode, execute: (store: IDBObjectStore) => IDBRequest<T>) {
  const db = await database()
  return new Promise<T>((resolve, reject) => {
    const tx = db.transaction('chats', mode)
    const request = execute(tx.objectStore('chats'))
    tx.oncomplete = () => resolve(request.result)
    tx.onabort = () => reject(tx.error)
    tx.onerror = () => reject(tx.error)
  })
}

export const loadChats = () => transact<Chat[]>('readonly', store => store.getAll())
export const saveChat = (chat: Chat) => transact('readwrite', store => store.put(chat))
export const deleteChat = (id: string) => transact('readwrite', store => store.delete(id))

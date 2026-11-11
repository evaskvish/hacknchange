export type Status = 'answered' | 'insufficient_data' | 'incorrect_premise' | 'clarification_needed' | 'out_of_scope'
export type Source = { documentId: string; documentName: string; section: string | null; quote: string }
export type Answer = { answer: string; status: Status; sources: Source[] }
export type Message = { id: string; role: 'user' | 'assistant'; content: string; createdAt: number; status?: Status; sources?: Source[] }
export type Chat = { id: string; title: string; updatedAt: number; messages: Message[] }
export type Document = { id: string; name: string; content: string }

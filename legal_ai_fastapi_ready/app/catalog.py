"""Fixed, audited read-only knowledge base exposed by opaque document IDs."""
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path


class DocumentCatalog:
    def __init__(self, kb_dir: Path, db_path: Path):
        self.kb_dir = kb_dir
        self.db_path = db_path

    def initialize(self):
        manifest = json.loads((self.kb_dir / 'manifest.json').read_text(encoding='utf-8'))
        if not isinstance(manifest, list) or not manifest:
            raise ValueError('manifest must contain documents')
        doc_rows = []
        seen_ids, seen_files = set(), set()
        base = self.kb_dir.resolve()
        for meta in manifest:
            docid, name, filename, digest = (meta[key] for key in ('id','name','filename','sha256'))
            if not isinstance(docid, str) or not docid.startswith('doc-') or not isinstance(filename, str):
                raise ValueError('invalid manifest entry')
            # Flat, fixed TXT corpus; no traversal, symlinks or arbitrary user paths.
            if filename != Path(filename).name or '/' in filename or '\\' in filename or not filename.endswith('.txt'):
                raise ValueError('unsafe filename in manifest')
            path = base / filename
            if path.is_symlink() or not path.is_file() or path.resolve(strict=True).parent != base:
                raise ValueError('unsafe document location')
            content = path.read_bytes()
            if len(content) > 2_000_000 or hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest() != digest:
                raise ValueError('document checksum mismatch')
            content.decode('utf-8')
            if docid in seen_ids or filename in seen_files:
                raise ValueError('duplicate document')
            seen_ids.add(docid); seen_files.add(filename)
            doc_rows.append((docid, str(name), filename, digest))

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path, timeout=10)) as conn, conn:
            conn.execute('CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, name TEXT NOT NULL, filename TEXT UNIQUE NOT NULL, sha256 TEXT NOT NULL)')
            # Catalog is derived from trusted manifest, never populated by web requests.
            conn.execute('DELETE FROM documents')
            conn.executemany('INSERT INTO documents VALUES (?, ?, ?, ?)', doc_rows)

    def list(self, page: int, page_size: int, query: str):
        with closing(sqlite3.connect(self.db_path)) as conn:
            # Search by title, parameterized queries, not unrestricted full-text search.
            pattern = '%' + query.replace('\\','\\\\').replace('%','\\%').replace('_','\\_') + '%'
            where = 'WHERE name LIKE ? ESCAPE "\\"' if query else ''
            args = (pattern,) if query else ()
            total = conn.execute(f'SELECT COUNT(*) FROM documents {where}', args).fetchone()[0]
            rows = conn.execute(f'SELECT id,name FROM documents {where} ORDER BY name LIMIT ? OFFSET ?', (*args, page_size, (page-1)*page_size)).fetchall()
            return total, [{'id': r[0], 'name': r[1]} for r in rows]

    def get(self, docid: str):
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute('SELECT id,name,filename,sha256 FROM documents WHERE id = ?', (docid,)).fetchone()
        if row is None:
            return None
        path = self.kb_dir / row[2]
        if path.is_symlink() or path.resolve(strict=True).parent != self.kb_dir.resolve():
            raise ValueError('unsafe document file')
        content = path.read_bytes()
        if hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest() != row[3]:
            raise ValueError('knowledge base document changed')
        return {'id': row[0], 'name':row[1], 'content':content.decode('utf-8')}

    def exists_quote(self, docid: str, quote: str):
        doc = self.get(docid)
        if doc is None:
            return False
        # Normalize whitespace only; don't silently change digits, wording or citations.
        return ' '.join(quote.split()) in ' '.join(doc['content'].split())

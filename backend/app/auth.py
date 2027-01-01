import os, json, sqlite3, secrets, time
from pathlib import Path
from fastapi import Request, HTTPException, Response
from .data import MODE
STATE=Path(os.getenv('IDEAS_STATE_DIR',str(Path(__file__).resolve().parents[2]/'.state')))
ORIGIN=os.getenv('IDEAS_PUBLIC_ORIGIN','http://127.0.0.1:5173').rstrip('/')
COOKIE='ideas_session'
def connect():
    STATE.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(STATE/'app.sqlite',timeout=15)
    db.row_factory=sqlite3.Row
    db.execute('PRAGMA busy_timeout=10000')
    db.execute('CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, value TEXT NOT NULL, expires INTEGER NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY CHECK (id=1), value TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY, at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, actor TEXT NOT NULL, action TEXT NOT NULL, detail TEXT NOT NULL)')
    return db
def settings():
    with connect() as db:r=db.execute('SELECT value FROM settings WHERE id=1').fetchone()
    return {'days':15,'top':10,'cards':12,**(json.loads(r['value']) if r else {})}
def save_settings(actor,value):
    with connect() as db:
        db.execute('INSERT INTO settings(id,value) VALUES(1,?) ON CONFLICT(id) DO UPDATE SET value=excluded.value',(json.dumps(value),))
        db.execute('INSERT INTO audit(actor,action,detail) VALUES(?,?,?)',(actor,'Settings updated',json.dumps(value)))
def audit(actor,action,detail=''):
    with connect() as db:db.execute('INSERT INTO audit(actor,action,detail) VALUES(?,?,?)',(actor,action,detail))
def audit_rows():
    with connect() as db:return [dict(r) for r in db.execute('SELECT at,actor,action,detail FROM audit ORDER BY id DESC LIMIT 50')]
def session_put(value,ttl):
    sid=secrets.token_urlsafe(32)
    with connect() as db:
        db.execute('DELETE FROM sessions WHERE expires<=?',(int(time.time()),))
        db.execute('INSERT INTO sessions VALUES(?,?,?)',(sid,json.dumps(value),int(time.time())+ttl))
    return sid
def session_get(sid,consume=False):
    if not sid:return None
    with connect() as db:
        if consume:db.execute('BEGIN IMMEDIATE')
        r=db.execute('SELECT value,expires FROM sessions WHERE id=?',(sid,)).fetchone()
        if consume:db.execute('DELETE FROM sessions WHERE id=?',(sid,))
    return json.loads(r['value']) if r and r['expires']>time.time() else None
def cookie(response,sid,ttl):
    response.set_cookie(COOKIE,sid,max_age=ttl,httponly=True,secure=MODE!='demo',samesite='lax',path='/')
def current(request:Request):
    if MODE in ('demo','local'):
        # Demo is restricted by main middleware to same-machine access. Never uses live DB.
        return {'id':'local-preview','name':'Local DB preview' if MODE=='local' else 'Local preview','role':'Admin','csrf':'preview-only'}
    u=session_get(request.cookies.get(COOKIE))
    if not u or 'role' not in u:raise HTTPException(401,'Sign in with your company Microsoft account.')
    return u
def admin(request:Request):
    u=current(request)
    if u['role']!='Admin':raise HTTPException(403,'Administrator access required.')
    return u
def csrf(request,u):
    if request.headers.get('origin')!=ORIGIN or request.headers.get('x-csrf-token')!=u['csrf']:
        raise HTTPException(403,'Invalid request origin or security token.')
def msal_app():
    import msal
    return msal.ConfidentialClientApplication(os.environ['ENTRA_CLIENT_ID'],authority='https://login.microsoftonline.com/'+os.environ['ENTRA_TENANT_ID'],client_credential=os.environ['ENTRA_CLIENT_SECRET'])

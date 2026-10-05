import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from pathlib import Path
from fastapi import HTTPException, Request

DATA = Path(os.environ.get('AGRISCAN_DATA_DIR', str(Path(__file__).resolve().parent.parent / 'data')))
DATA.mkdir(parents=True, exist_ok=True)
DB = DATA / 'agriscan.sqlite3'
COOKIE = 'agriscan_session'
TTL = 7 * 24 * 3600


def db():
    conn = sqlite3.connect(DB, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA foreign_keys=ON')
    return conn


def initialize():
    with db() as conn:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.executescript('''
        CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password TEXT NOT NULL, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, csrf TEXT NOT NULL, expires REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, created TEXT NOT NULL, report TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS scan_user ON scans(user_id, id);
        ''')


def password_hash(password):
    salt=secrets.token_bytes(16)
    digest=hashlib.scrypt(password.encode(),salt=salt,n=16384,r=8,p=1)
    return salt.hex()+':'+digest.hex()


def verify_password(password, stored):
    salt, expected=stored.split(':')
    actual=hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=16384,r=8,p=1)
    return hmac.compare_digest(actual,bytes.fromhex(expected))


def create_session(user_id):
    token=secrets.token_urlsafe(32)
    csrf=secrets.token_urlsafe(32)
    with db() as conn:
        conn.execute('DELETE FROM sessions WHERE expires < ?', (time.time(),))
        conn.execute('INSERT INTO sessions VALUES (?,?,?,?)', (hashlib.sha256(token.encode()).hexdigest(),user_id,csrf,time.time()+TTL))
    return token,csrf


def current_user(request: Request):
    token=request.cookies.get(COOKIE,'')
    with db() as conn:
        user=conn.execute('SELECT users.id,name,email,csrf FROM users JOIN sessions ON users.id=sessions.user_id WHERE token_hash=? AND expires>?',(hashlib.sha256(token.encode()).hexdigest(),time.time())).fetchone()
    if user is None:raise HTTPException(401,'Please log in to continue.')
    if request.method not in {'GET','HEAD','OPTIONS'} and not hmac.compare_digest(user['csrf'],request.headers.get('x-csrf-token','')):
        raise HTTPException(403,'Your session needs refreshing. Please reload this page.')
    return dict(user)


def public_user(user):
    return {k:user[k] for k in ('id','name','email')}

import hashlib
import io
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
ROOT=Path(__file__).resolve().parent.parent
load_dotenv(ROOT / '.env')
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from . import auth
from .detection import Detector, HEALTHY_CLASSES, MAX_BYTES, decode_image, png_bytes
from .leaf_visuals import circle_regions, screen_leaf_image

app=FastAPI(title='AgriScan API',version='1.0.0',docs_url='/api/docs' if os.environ.get('AGRISCAN_ENABLE_DOCS')=='1' else None,redoc_url=None)
auth.initialize()
CATALOG=json.loads((ROOT/'backend/catalog.json').read_text())
BY_CLASS={d['model_class']:d for d in CATALOG}
MODEL=None
MODEL_LOCK=threading.Lock()
SLOTS=threading.BoundedSemaphore(2)
RATE_LOCK=threading.Lock()
ATTEMPTS=defaultdict(deque)
ORIGINS={s.strip().rstrip('/') for s in os.environ.get('AGRISCAN_ALLOWED_ORIGINS','http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000').split(',')}


@app.middleware('http')
async def protect(request, call_next):
    if request.method not in {'GET','HEAD','OPTIONS'}:
        origin=request.headers.get('origin')
        if (origin and origin.rstrip('/') not in ORIGINS) or request.headers.get('sec-fetch-site')=='cross-site':
            return JSONResponse({'detail':'This request origin is not allowed.'},status_code=403)
        try:
            if int(request.headers.get('content-length','0'))>MAX_BYTES+1024*1024:
                return JSONResponse({'detail':'Please upload an image below 10 MB.'},status_code=413)
        except ValueError:
            return JSONResponse({'detail':'Invalid request size.'},status_code=400)
    response=await call_next(request)
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['X-Frame-Options']='DENY'
    response.headers['Referrer-Policy']='same-origin'
    response.headers['Permissions-Policy']='camera=(self)'
    response.headers['Content-Security-Policy']="default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    if request.url.path.startswith('/api/'):
        response.headers['Cache-Control']='no-store'
    return response


def limit_attempts(request):
    key=request.client.host if request.client else 'unknown'
    now=time.time()
    with RATE_LOCK:
        if len(ATTEMPTS)>2000:
            for k in list(ATTEMPTS):
                if not ATTEMPTS[k] or ATTEMPTS[k][-1]<now-300:ATTEMPTS.pop(k,None)
        times=ATTEMPTS[key]
        while times and times[0]<now-300:times.popleft()
        if len(times)>=20:raise HTTPException(429,'Too many attempts. Please wait five minutes.')
        times.append(now)


class Credentials(BaseModel):
    email: str=Field(min_length=3,max_length=254)
    password: str=Field(min_length=8,max_length=128)


class Registration(Credentials):
    name: str=Field(min_length=1,max_length=80)


def normalize_email(email):
    email=email.strip().lower()
    if not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+',email):raise HTTPException(422,'Please enter a valid email address.')
    return email


def sign_in(response,user):
    token,csrf=auth.create_session(user['id'])
    response.set_cookie(auth.COOKIE,token,max_age=auth.TTL,httponly=True,secure=os.environ.get('AGRISCAN_SECURE_COOKIES','0')=='1',samesite='strict',path='/')
    return {'user':auth.public_user(user),'csrf':csrf}


@app.get('/api/health')
def health():return {'status':'ok','model_file_present':(ROOT/'model/best.pt').is_file()}


@app.get('/api/catalog')
def catalog():return CATALOG


@app.get('/api/catalog/{slug}')
def class_page(slug):
    match=next((d for d in CATALOG if d['slug']==slug),None)
    if not match:raise HTTPException(404,'Class not found.')
    return match


@app.post('/api/auth/register',status_code=201)
def register(data:Registration,request:Request,response:Response):
    limit_attempts(request)
    name=data.name.strip()
    if not name:raise HTTPException(422,'Please enter your name.')
    email=normalize_email(data.email)
    password=auth.password_hash(data.password)
    try:
        with auth.db() as conn:
            cursor=conn.execute('INSERT INTO users(name,email,password,created) VALUES(?,?,?,?)',(name,email,password,time.time()))
            user={'id':cursor.lastrowid,'name':name,'email':email}
    except sqlite3.IntegrityError:raise HTTPException(409,'An account with this email already exists. Please log in.')
    return sign_in(response,user)


@app.post('/api/auth/login')
def login(data:Credentials,request:Request,response:Response):
    limit_attempts(request)
    email=normalize_email(data.email)
    with auth.db() as conn:user=conn.execute('SELECT * FROM users WHERE email=?',(email,)).fetchone()
    stored=user['password'] if user else auth.password_hash('dummy-password')
    verified=auth.verify_password(data.password,stored)
    if not user or not verified:raise HTTPException(401,'Email or password is incorrect.')
    return sign_in(response,dict(user))


@app.get('/api/auth/me')
def me(user=Depends(auth.current_user)):
    return {'user':auth.public_user(user),'csrf':user['csrf']}


@app.post('/api/auth/logout')
def logout(request:Request,response:Response,user=Depends(auth.current_user)):
    with auth.db() as conn:conn.execute('DELETE FROM sessions WHERE token_hash=?',(hashlib.sha256(request.cookies.get(auth.COOKIE,'').encode()).hexdigest(),))
    response.delete_cookie(auth.COOKIE,path='/')
    return {'ok':True}


def get_model():
    global MODEL
    with MODEL_LOCK:
        if MODEL is None:
            import torch
            torch.set_num_threads(2)
            MODEL=Detector()
            names=[MODEL.model.names[i] for i in sorted(MODEL.model.names)]
            if names!=[d['model_class'] for d in CATALOG]:
                MODEL=None
                raise RuntimeError('Model class mapping differs from catalogue.')
    return MODEL


def infer(image,threshold,crop):
    screening=screen_leaf_image(image)
    if screening['passed']:
        _,detections=get_model().predict(image,threshold)
    else:detections=[]
    annotated=circle_regions(image,detections)
    # Summarise model detections by class; this does not invent a plant count.
    grouped={}
    for d in detections:
        cls=d['class'];info=BY_CLASS[cls]
        if cls not in grouped:grouped[cls]={'class_name':cls,'title':info['title'],'slug':info['slug'],'crop':info['crop'],'healthy_class':cls in HEALTHY_CLASSES,'confidence':d['confidence'],'detection_count':0,'description':info['description'],'treatment':info['treatment'],'prevention':info['prevention'],'sources':info['sources']}
        grouped[cls]['detection_count']+=1
        grouped[cls]['confidence']=max(grouped[cls]['confidence'],d['confidence'])
    predictions=sorted(grouped.values(),key=lambda d:d['confidence'],reverse=True)
    mismatch=bool(crop and predictions and predictions[0]['crop']!=crop)
    if not screening['passed']:status='no_leaf'
    elif not predictions:status='uncertain'
    elif mismatch or all(d['confidence']<.5 for d in predictions):status='uncertain'
    elif any(not d['healthy_class'] for d in predictions):status='affected'
    else:status='healthy_prediction'
    import base64
    return {'status':status,'crop_mismatch':mismatch,'selected_crop':crop,'screening':screening,'predictions':predictions,'detections':detections,'image_size':list(image.size),'annotated_image':'data:image/png;base64,'+base64.b64encode(png_bytes(annotated)).decode(),'confidence_threshold':threshold,'timestamp':datetime.now(timezone.utc).isoformat(),'notice':'Model predictions can be wrong, including high-confidence healthy predictions. Circles estimate discoloured spots or the detected leaf region, not verified lesion boundaries.'}


@app.post('/api/scan')
async def scan(image:UploadFile=File(...),threshold:float=Form(.25),crop:str=Form(''),user=Depends(auth.current_user)):
    if not .1<=threshold<=.9:raise HTTPException(422,'Confidence threshold must be between 0.1 and 0.9.')
    if crop and crop not in {d['crop'] for d in CATALOG}:raise HTTPException(422,'Unknown crop selection.')
    if not SLOTS.acquire(blocking=False):raise HTTPException(503,'The scanner is busy. Please try again shortly.')
    try:
        raw=await image.read(MAX_BYTES+1)
        try:photo=decode_image(raw)
        except ValueError as exc:raise HTTPException(422,str(exc))
        result=await run_in_threadpool(infer,photo,threshold,crop)
        report={k:v for k,v in result.items() if k!='annotated_image'}
        report['filename']=Path((image.filename or 'photo').replace('\\','/')).name[:160]
        with auth.db() as conn:
            conn.execute('INSERT INTO scans(user_id,created,report) VALUES(?,?,?)',(user['id'],result['timestamp'],json.dumps(report)))
            conn.execute('DELETE FROM scans WHERE user_id=? AND id NOT IN (SELECT id FROM scans WHERE user_id=? ORDER BY id DESC LIMIT 100)',(user['id'],user['id']))
        return result
    except HTTPException:raise
    except Exception:
        logging.exception('Image inference failed')
        raise HTTPException(503,'The model could not process this photo. Please try again or check server setup.')
    finally:
        await image.close()
        SLOTS.release()


@app.get('/api/history')
def history(user=Depends(auth.current_user)):
    with auth.db() as conn:rows=conn.execute('SELECT id,report FROM scans WHERE user_id=? ORDER BY id DESC',(user['id'],)).fetchall()
    return [{'id':r['id'],**json.loads(r['report'])} for r in rows]


@app.delete('/api/history')
def clear_history(user=Depends(auth.current_user)):
    with auth.db() as conn:conn.execute('DELETE FROM scans WHERE user_id=?',(user['id'],))
    return {'ok':True}

DIST=ROOT/'frontend/dist'
if (DIST/'assets').is_dir():app.mount('/assets',StaticFiles(directory=DIST/'assets'),name='assets')

@app.get('/{path:path}')
def spa(path:str):
    if path.startswith('api/'):raise HTTPException(404,'Endpoint not found.')
    if not (DIST/'index.html').exists():raise HTTPException(503,'Build the frontend first: cd frontend and npm install, then npm run build.')
    return FileResponse(DIST/'index.html')

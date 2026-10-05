import io
import os
import tempfile
from pathlib import Path

os.environ['AGRISCAN_DATA_DIR']=tempfile.mkdtemp(prefix='agriscan-test-')
from fastapi.testclient import TestClient
from PIL import Image,ImageDraw
from backend.main import app,CATALOG,get_model
from backend.detection import HEALTHY_CLASSES


def new_user(client,email='farmer@example.com'):
    response=client.post('/api/auth/register',json={'name':'Farmer','email':email,'password':'strong-test-pass'})
    assert response.status_code==201,response.text
    assert 'HttpOnly' in response.headers['set-cookie']
    return response.json()['csrf']


def photo(blank=False):
    im=Image.new('RGB',(640,480),'white')
    if not blank:
        ImageDraw.Draw(im).ellipse((140,90,470,380),fill=(25,140,50))
    out=io.BytesIO();im.save(out,'PNG');return out.getvalue()


def test_auth_privacy_and_csrf():
    client=TestClient(app)
    assert client.get('/api/history').status_code==401
    csrf=new_user(client)
    assert client.get('/api/auth/me').json()['user']['name']=='Farmer'
    assert client.post('/api/scan',files={'image':('leaf.png',photo(),'image/png')}).status_code==403
    assert client.post('/api/auth/logout',headers={'x-csrf-token':csrf,'origin':'https://malicious.example'}).status_code==403
    assert client.post('/api/auth/login',json={'email':'farmer@example.com','password':'wrong-password'}).status_code==401
    second=TestClient(app);second_csrf=new_user(second,'other@example.com')
    response=client.post('/api/scan',files={'image':('blank.png',photo(True),'image/png')},headers={'x-csrf-token':csrf})
    assert response.status_code==200,response.text
    assert response.json()['status']=='no_leaf'
    assert len(client.get('/api/history').json())==1
    assert second.get('/api/history').json()==[]
    assert second.delete('/api/history',headers={'x-csrf-token':second_csrf}).status_code==200
    assert len(client.get('/api/history').json())==1
    assert client.delete('/api/history',headers={'x-csrf-token':csrf}).status_code==200
    assert client.get('/api/history').json()==[]
    assert client.post('/api/auth/logout',headers={'x-csrf-token':csrf}).status_code==200
    assert client.get('/api/auth/me').status_code==401
    login=client.post('/api/auth/login',json={'email':'farmer@example.com','password':'strong-test-pass'})
    assert login.status_code==200


def test_upload_validation_and_real_model():
    client=TestClient(app);csrf=new_user(client,'scan@example.com');headers={'x-csrf-token':csrf}
    invalid=client.post('/api/scan',files={'image':('fake.png',b'bad image','image/png')},headers=headers)
    assert invalid.status_code==422
    invalid=client.post('/api/scan',files={'image':('leaf.png',photo(),'image/png')},data={'threshold':'2'},headers=headers)
    assert invalid.status_code==422
    model=get_model()
    assert list(model.model.names.values())==[c['model_class'] for c in CATALOG]
    response=client.post('/api/scan',files={'image':('leaf.png',photo(),'image/png')},headers=headers)
    assert response.status_code==200,response.text
    result=response.json()
    assert result['annotated_image'].startswith('data:image/png;base64,')
    assert 'confidence_threshold' in result
    assert len(client.get('/api/history').json())==1


def test_catalogue_and_frontend():
    client=TestClient(app)
    assert len(client.get('/api/catalog').json())==29
    assert sum(c['healthy'] for c in CATALOG)==11
    for item in CATALOG:
        assert client.get('/api/catalog/'+item['slug']).status_code==200
        assert item['treatment'] and item['prevention'] and item['description']
        assert item['healthy'] or item['sources']
    assert client.get('/api/catalog/not-a-class').status_code==404
    assert client.get('/').status_code==200
    assert client.get('/library/apple-scab-leaf').status_code==200
    assert client.get('/api/not-found').status_code==404
    response=client.get('/')
    assert response.headers['x-content-type-options']=='nosniff'
    assert "frame-ancestors 'none'" in response.headers['content-security-policy']


def test_grouped_predictions_and_mismatched_crop(monkeypatch):
    from backend import main
    class StubModel:
        def predict(self,image,threshold):
            return image,[{'class_id':4,'class':'Bell_pepper leaf spot','confidence':.84,'bbox_xyxy':[140,90,470,380]} for _ in range(7)]
    monkeypatch.setattr(main,'get_model',lambda:StubModel())
    client=TestClient(app);csrf=new_user(client,'group@example.com');headers={'x-csrf-token':csrf}
    response=client.post('/api/scan',files={'image':('leaf.png',photo(),'image/png')},headers=headers)
    result=response.json()
    assert result['status']=='affected'
    assert len(result['predictions'])==1
    assert result['predictions'][0]['detection_count']==7
    assert result['predictions'][0]['treatment'] and result['predictions'][0]['prevention']
    assert result['detections'][0]['circles']
    response=client.post('/api/scan',files={'image':('leaf.png',photo(),'image/png')},data={'crop':'Apple'},headers=headers)
    assert response.json()['status']=='uncertain'
    assert response.json()['crop_mismatch']

import io
import pytest
pytest.importorskip('flask')
from app import app
from database import database
from pathlib import Path

@pytest.fixture
def client(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    engine = create_engine('sqlite:///'+str(tmp_path/'test.db'))
    monkeypatch.setattr(database,'engine',engine)
    monkeypatch.setattr(database,'SessionLocal',sessionmaker(bind=engine))
    monkeypatch.setitem(app.config,'UPLOAD_FOLDER',str(tmp_path))
    database.init_db()
    with app.test_client() as c: yield c
    engine.dispose()

def test_upload_and_match(client):
    pdf = Path(__file__).resolve().parents[1]/'sample_resume.pdf'
    response = client.post('/upload-resume',data={'resume':(io.BytesIO(pdf.read_bytes()),'sample.pdf')})
    assert response.status_code == 201
    data=response.get_json()
    result=client.post('/match-job',json={'profile':data['profile'],'job':{'required_skills':['Python']}})
    assert result.status_code==200
    assert 'score' in result.get_json()

def test_invalid_request(client):
    assert client.post('/match-job',json={'profile':{},'job':{'required_skills':'SQL'}}).status_code==400
    assert client.post('/match-job',data='bad').status_code==415

def test_invalid_pdf(client):
    assert client.post('/upload-resume',data={'resume':(io.BytesIO(b'bad'),'bad.pdf')}).status_code==400

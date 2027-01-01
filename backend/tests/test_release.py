from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient
from app import auth, main
import os

class Release(TestCase):
 def test_live_guards(self):
    uid='abc10000-1111-2222-3333-000000000001'
    env=dict(ENTRA_CLIENT_ID=uid,ENTRA_TENANT_ID=uid,ENTRA_CLIENT_SECRET='test',DB_HOST='test',DB_PORT='5432',DB_USER='test',DB_NAME='test',DB_PASSWORD='test',DB_SSLMODE='verify-full')
    with TemporaryDirectory() as folder, patch.dict(os.environ,env),patch.object(auth,'STATE',Path(folder)),patch.object(main,'MODE','live'),patch.object(auth,'MODE','live'),patch.object(auth,'ORIGIN','https://test.invalid'):
        with TestClient(main.app) as client:
            self.assertEqual(client.get('/api/auth/me').json(),{'mode':'live','authenticated':False})
            for route in ('overview','admin','store-leaders','catalogue','rankings','editions','analysis','meta'):
                self.assertEqual(client.get('/api/'+route).status_code,401)
        for key,bad in [('DB_SSLMODE','prefer'),('ENTRA_CLIENT_ID','invalid'),('ENTRA_CLIENT_SECRET','')]:
            with patch.dict(os.environ,{key:bad}),self.assertRaises((ValueError,RuntimeError)):
                with TestClient(main.app):pass
        with patch.object(auth,'ORIGIN','http://test.invalid'),self.assertRaises(RuntimeError):
            with TestClient(main.app):pass

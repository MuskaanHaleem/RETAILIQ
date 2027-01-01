"""Private snapshot API smoke test. Run with IDEAS_MODE=demo and PYTHONPATH=backend."""
from fastapi.testclient import TestClient
from app.main import app, MODE
if MODE!='demo':raise RuntimeError('Only run against private snapshot')
with TestClient(app) as c:
    for family in ('Shoes','Bags'):
        for page in ['meta','overview','store-leaders','analysis?view=mix','catalogue','rankings?group=store','asp','asp/detail','prediction-cards?by=design','prediction-cards?by=item','analysis?view=stores','analysis?view=demand','editions','editions?year=true','admin','analysis?view=ist']:
            r=c.get('/api/'+page+('&' if '?' in page else '?')+'family='+family+'&start=2026-12-01&end=2026-12-15')
            if page=='analysis?view=ist':
                assert r.status_code==503 and 'No saved transfer run' in r.text
                print(family,page,'expected missing run handled',flush=True)
            else:
                assert r.status_code==200 and r.json(),(page,r.status_code,r.text[:100])
                print(family,page,r.status_code,flush=True)

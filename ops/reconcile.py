"""Compare API output with standalone Streamlit functions from a trusted local V94 file."""
import ast,sys,math,os
from pathlib import Path
import pandas as pd,numpy as np
from fastapi.testclient import TestClient
from app.main import app
from app import v94_metrics as legacy
source=ast.parse(Path(sys.argv[1]).read_text(encoding='utf-8-sig'))
env=vars(legacy).copy()
names=['calculate','totals','prepare','resolved_family','family']
for name in names:
 f=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name==name)
 exec(compile(ast.Module(body=[f],type_ignores=[]),'V94','exec'),env)
raw=pd.read_csv('demo/retail_snapshot.csv.gz',dtype={k:str for k in legacy.KEY})
r,m=env['prepare'](raw)
with TestClient(app) as client:
 for family in ['All','Shoes','Bags','Other / review']:
  d,_=env['calculate'](m if family=='All' else m[m.family==family],r,'2026-12-01','2026-12-15')
  expected=env['totals'](d)
  got=client.get('/api/overview',params={'start':'2026-12-01','end':'2026-12-15','family':family}).json()['kpis']
  for k in ['sold','sales_value','on_hand','receiving','sell_through','asp']:
   assert (pd.isna(expected[k]) and got[k] is None) or math.isclose(expected[k],got[k],abs_tol=1e-7),(family,k,expected[k],got[k])
  print('PASS',family,got)

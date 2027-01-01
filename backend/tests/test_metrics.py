import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from app.v94_metrics import prepare, calculate, totals, resolve_workspace_gender, COLS
from app.data import asp_group
from app.main import app
from app import auth

def source():
    base={'location_id':'IDS001','store_name':'Branch','item_id':'101','invent_color':'Beige','invent_size':'38','product_name':'IDS Ladies Slipper','product_search_name':'IFS-1','level_1':'Footwear','level_2':'Ladies','level_3':'Shoes','level_4':'FA-Ladies Slippers','retail_price':3990}
    sales=dict(base,sales_date='2026-12-01',qty=4,sales=12000,onhand_quantity=None,available_onhand_quantity=None)
    returns=dict(base,sales_date='2026-12-02',qty=-1,sales=-3000,onhand_quantity=None,available_onhand_quantity=None)
    stock=dict(base,sales_date=None,qty=None,sales=None,onhand_quantity=17,available_onhand_quantity=16)
    return pd.DataFrame([sales,returns,stock],columns=COLS)

class MetricsTest(unittest.TestCase):
    def test_returns_and_weighted_asp(self):
        r,m=prepare(source());d,tx=calculate(m,r,'2026-12-01','2026-12-02');t=totals(d)
        self.assertEqual(t['sold'],3);self.assertEqual(t['on_hand'],17);self.assertAlmostEqual(t['sell_through'],.15);self.assertEqual(t['asp'],3000)
        self.assertEqual(asp_group(tx,['store_name']).iloc[0].asp,3000)
    def test_duplicate_stock_guard(self):
        r=source()
        with self.assertRaises(ValueError):prepare(pd.concat([r,r.iloc[[-1]]]))
    def test_gender_conflict(self):
        r,m=prepare(source())
        self.assertEqual(resolve_workspace_gender(m,{'101':'Gents'}).workspace_gender.iloc[0],'Other / review')
        self.assertEqual(resolve_workspace_gender(m,{'101':'Ladies'}).workspace_gender.iloc[0],'Ladies')
    def test_zero_unit_no_asp(self):
        z=pd.DataFrame({'store_name':['B'],'qty':[0.0],'sales':[70.0]})
        self.assertTrue(np.isnan(asp_group(z,['store_name']).iloc[0].asp))
    def test_session_and_admin_guard(self):
        with tempfile.TemporaryDirectory() as d,patch.object(auth,'STATE',Path(d)),patch.object(auth,'MODE','live'):
            user={'id':'viewer1','name':'Viewer','role':'Viewer','csrf':'test'}
            sid=auth.session_put(user,3600)
            with TestClient(app) as client:
                self.assertEqual(client.get('/api/admin').status_code,401)
                client.cookies.set(auth.COOKIE,sid)
                self.assertEqual(client.get('/api/admin').status_code,403)
                self.assertEqual(client.put('/api/admin/settings',json={'days':15,'top':10,'cards':12}).status_code,403)
                admin_sid=auth.session_put(dict(user,role='Admin'),3600)
                client.cookies.set(auth.COOKIE,admin_sid)
                self.assertEqual(client.put('/api/admin/settings',json={'days':10,'top':20,'cards':12}).status_code,403)
                resp=client.put('/api/admin/settings',json={'days':10,'top':20,'cards':12},headers={'Origin':auth.ORIGIN,'X-CSRF-Token':'test'})
                self.assertEqual(resp.status_code,200);self.assertEqual(auth.settings()['top'],20)
                self.assertEqual(len(auth.audit_rows()),1)
if __name__=='__main__':unittest.main()

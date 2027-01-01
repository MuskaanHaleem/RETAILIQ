from unittest import TestCase
import pandas as pd
from app.movement import movers
from app.planning import check_snapshot_sales,store_evidence
from pathlib import Path
import tempfile,hashlib,json
class Checks(TestCase):
    def test_classification(self):
        x=pd.DataFrame(dict(item_id=list('abcdefgh'),family='Shoes',design=list('abcdefgh'),sold=[0,1,2,3,4,5,None,0],on_hand=[2,1,0,2,1,0,2,0]))
        for by in ['design','item']:
            self.assertEqual(list(movers(x,by,'Fast movers').item_id),['e','f'])
            self.assertEqual(list(movers(x,by,'Slow movers').item_id),['a','b'])
            y=x.rename(columns={'sold':'actual_units','on_hand':'onhand','design':'design_key'})
            self.assertEqual(list(movers(y,by,'Fast movers',True).item_id),['e','f'])
    def test_proof(self):
        d=pd.DataFrame(dict(item_id='478955',location_id=['A','B','C'],sold=0,on_hand=2,branch=True,store_name=['a','b','c']))
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            file=run/'december_sales_staged.csv'
            file.write_text('location_id,item_id,sales_date,net_units\nA,478955,2026-12-09,0\nB,478955,2026-12-01,2\n')
            (run/'manifest.json').write_text(json.dumps({'files':{file.name:2},'sha256':{file.name:hashlib.sha256(file.read_bytes()).hexdigest()}}))
            x,_=check_snapshot_sales(d,run)
            rows={r['location_id']:r for r in store_evidence(x)}
            self.assertEqual(rows['A']['st'],0)
            self.assertEqual(rows['B']['reason'],'Sales mismatch')
            self.assertIsNone(rows['C']['st'])

    def test_complete_export_and_inventory(self):
        d=pd.DataFrame(dict(item_id='123',location_id=['A','B'],sold=[0,1],on_hand=[2,1]))
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            meta=dict(status='complete',run_id=run.name,assume_complete_sales_export=True,
                      sales_through='2026-12-15',inventory_through='2026-12-15',
                      refresh_kind='dec15_adaptive',files={},sha256={})
            def write(kind,frame):
                file=run/f'december_{kind}_staged.csv'
                frame.to_csv(file,index=False)
                meta['files'][file.name]=len(frame)
                meta['sha256'][file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
                (run/'manifest.json').write_text(json.dumps(meta))
            tx=pd.DataFrame(dict(location_id='B',item_id='123',sales_date=pd.date_range('2026-12-01',periods=15),net_units=[1,-1]*7+[1]))
            write('sales',tx)
            write('inventory',d.rename(columns={'on_hand':'onhand'}).assign(inventory_date='2026-12-15'))
            x,_=check_snapshot_sales(d,run)
            self.assertFalse(x.missing_sale_row.any() or x.sales_issue.any())
            x,_=check_snapshot_sales(d.assign(on_hand=2),run)
            self.assertTrue(pd.isna(x.on_hand.iloc[1]))
            write('sales',tx.iloc[1:])
            x,_=check_snapshot_sales(d,run)
            self.assertTrue(x.missing_sale_row.iloc[0] and x.sales_issue.iloc[1])
            (run/'december_sales_staged.csv').write_text('modified')
            x,_=check_snapshot_sales(d,run)
            self.assertTrue(x.missing_sale_row.all())

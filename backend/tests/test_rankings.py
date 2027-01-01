import unittest
from pathlib import Path
from unittest import TestCase
from app.main import Filters,rankings
class RankingTests(TestCase):
 @unittest.skipUnless((Path(__file__).resolve().parents[2]/'demo/retail_snapshot.csv.gz').is_file(),'Private snapshot absent')
 def test_path(self):
    for family in ('Shoes','Bags'):
        f=dict(start='2026-12-01',end='2026-12-15',family=family)
        def fetch(group,**scope):
            return rankings(Filters(**f,**scope),group,'All',None)
        designs=fetch('design')
        stores=fetch('store')
        self.assertEqual(sum((r['sold'] or 0) for r in designs),sum((r['sold'] or 0) for r in stores))
        self.assertTrue(all(r['performance']=='Review data' for r in stores if r['invalid']))
        top=max(designs,key=lambda r:r['sold'] or 0)
        subset={'design':top['id']}
        variants=fetch('size' if family=='Shoes' else 'colour',**subset)
        self.assertEqual(top['sold'],sum((r['sold'] or 0) for r in variants))
        best=max(variants,key=lambda r:r['sold'] or 0)
        subset['size' if family=='Shoes' else 'colour']=best['id']
        branches=fetch('store',**subset)
        self.assertEqual(best['sold'],sum((r['sold'] or 0) for r in branches))
        print(family,len(designs),len(stores),top['id'],top['sold'],best['id'],best['sold'])
 @unittest.skipUnless((Path(__file__).resolve().parents[2]/'demo/retail_snapshot.csv.gz').is_file(),'Private snapshot absent')
 def test_black_dmc(self):
    rows=rankings(Filters('2026-11-17','2026-12-01','Bags',colour='Black'),'store','All',None)
    row=next(r for r in rows if r['id']=='IDS040')
    self.assertEqual((row['sold'],row['on_hand'],row['missing_stock']),(12,103,4))
    self.assertAlmostEqual(row['st'],12/115)
    self.assertEqual(row['performance'],'Review data')
 def test_saved_transfer_reserve(self):
    import pandas as pd
    from app.v94_metrics import sw22_ist
    m=pd.DataFrame(dict(item_id=['A','A'],location_id=['IDS001','IDS002'],actual_units=[1,4],onhand=[10,1],actual_st=[1/11,0.8],expected_st=[.2,.3],gap_pp=[-10,50]))
    u=m[['item_id','location_id']].assign(current_stock=[10,1],remaining_predicted_units=[4.,9.],original_available=True)
    routes,_=sw22_ist(m,u)
    self.assertEqual(routes.units.tolist(),[5])
    self.assertEqual(routes.from_stock_after.tolist(),[5])
    self.assertEqual(routes.uncovered_need_after.tolist(),[3])

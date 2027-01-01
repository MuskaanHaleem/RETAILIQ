import ast
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from app import v94_predictions as vp
from app.leaders import inputs,leaderboard
from app.main import Filters,scoped,store_leaders

class TestLeaders(unittest.TestCase):
 def test_source(self):
    def defs(p):
        return {n.name:ast.dump(n) for n in ast.parse(Path(p).read_text(encoding='utf8')).body if isinstance(n,ast.FunctionDef)}
    source=defs(Path(__file__).resolve().parents[2]/'reference94.py')
    current=defs(vp.__file__)
    for name in ['sw22_group','sw22_metrics','sw28_store_leaders','sw28_rank_data','dec81_rows','dec81_values','dec64_summaries','sw22_load','_sw22_load_uncached']:
        self.assertEqual(source[name],current[name],name)
 def test_live_adapter(self):
    x=pd.DataFrame({'location_id':['IDS001','IDS001','IDS002','IDS003','IDS004','IDS005','IDS006'],'store_name':['One','One','Two','Three','Four','Closed branch','Six'],'item_id':list('abcdefg'),'sold':[10,10,0,1,4,150,1],'on_hand':[90,np.nan,100,98,196,100,99]})
    r=leaderboard(*inputs(Filters('2026-11-17','2026-12-01'),lambda:(x,)))
    self.assertEqual(r['eligible'],4)
    self.assertEqual([i['location_id'] for i in r['top']],['IDS001','IDS004'])
    self.assertEqual(r['top'][0]['ranking_st'],.1)
    self.assertEqual(r['top'][0]['ranking_pairs'],1)
    self.assertEqual([i['location_id'] for i in r['bottom']],['IDS002','IDS006'])
 def test_saved(self):
    x=pd.DataFrame(dict(location_id=['IDS001','IDS001','OTHER'],store=['One','One','Other'],item_id=['1','2','3'],actual_units=[5,10,50],predicted_units=[np.nan,1,5],onhand=[95,np.nan,50]))
    r=leaderboard(vp.dec81_rows(x),vp.SW22_MODES[0],None,'test')
    self.assertEqual(r['eligible'],1)
    self.assertAlmostEqual(r['top'][0]['ranking_st'],15/110)
    self.assertFalse(r['bottom'])
 @unittest.skipUnless((Path(__file__).resolve().parents[2]/'demo/retail_snapshot.csv.gz').is_file(),'Private snapshot absent')
 def test_demo(self):
    for family in ['Shoes','Bags']:
        f=Filters('2026-11-17','2026-12-01',family)
        r=store_leaders(f,None)
        self.assertEqual(r['eligible'],{'Shoes':27,'Bags':53}[family])
        self.assertEqual(r['total'],r['eligible']+sum(r['excluded'].values()))
        self.assertEqual((len(r['top']),len(r['bottom'])),(5,5))
        if family=='Shoes':
            self.assertEqual(r['top'][0]['ranking_supply'],781)
            self.assertAlmostEqual(r['top'][0]['ranking_st'],39/781)
        self.assertTrue(all(0<=x['ranking_st']<=1 and x['ranking_supply']>=100 for x in r['top']+r['bottom']))
        self.assertFalse({i['location_id'] for i in r['top']}&{i['location_id'] for i in r['bottom']})
        print(family,r['eligible'],r['total'],[(i['store'],round(i['ranking_st']*100,2)) for i in r['top']+r['bottom']])

 def test_unsold_stock(self):
    from app.v94_metrics import KEY
    from fastapi import HTTPException
    d=pd.DataFrame(dict(location_id=['A','A','B','B','C','D'],store_name=['A','A','B','B','C','D'],item_id=list('abcdef'),invent_color='Black',invent_size='38',sold=[10,np.nan,1,np.nan,np.nan,5],on_hand=[5,85,1,98,125,np.nan]))
    tx=d.loc[d.sold.notna(),KEY].copy()
    tx.attrs['missing_days']=0
    f=Filters('2026-11-17','2026-12-01')
    r=leaderboard(*inputs(f,lambda:(d,tx)))
    self.assertEqual(r['eligible'],3)
    self.assertEqual(r['top'][0]['ranking_st'],.1)
    self.assertEqual([x['ranking_st'] for x in r['bottom']],[0,.01])
    tx.attrs['missing_days']=1
    with self.assertRaises(HTTPException):inputs(f,lambda:(d,tx))

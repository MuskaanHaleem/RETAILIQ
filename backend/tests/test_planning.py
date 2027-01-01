from unittest import TestCase
import pandas as pd
from app.planning import routes,register,frozen_frame

def sample():
    return pd.DataFrame([dict(family='Shoes',location_id=k,store_name=k,branch=True,
        sold=s,on_hand=h,item_id='01',design='D',invent_color='Tan',invent_size='38')
        for k,s,h in [('IDS1',1,10),('IDS2',8,1),('IDS3',7,0)]])

class Planning(TestCase):
    def test_allocations(self):
        r=routes(sample())
        self.assertEqual(len(r),2)
        self.assertLessEqual(sum(a['units'] for a in r),8)
        self.assertEqual(r[0]['from_after'],r[1]['from_before'])
        for a in r:
            self.assertLess(a['from_actual_st'],a['to_actual_st'])
            self.assertGreater(a['from_before'],a['to_before'])
            self.assertGreaterEqual(a['from_after'],2)
            self.assertEqual(a['from_before']-a['from_after'],a['to_after']-a['to_before'])
        self.assertEqual(routes(sample(),{'IDS2'}),[r[1]])
    def test_invalid(self):
        for k,v in [('invent_size','37'),('family','Bags'),('invent_color','Red'),('item_id','02'),
                    ('branch',False),('on_hand',None),('on_hand',-1),('sold',-1),('on_hand',1)]:
            x=sample()
            x.loc[0,k]=v
            self.assertFalse(routes(x))
    def test_demand(self):
        x=sample().iloc[:1].copy()
        x['on_hand']=72
        x['sold']=25
        raw=pd.DataFrame(columns=['sales_date','location_id','item_id','qty'])
        raw['sales_date']=pd.to_datetime(raw.sales_date)
        raw['qty']=raw.qty.astype(float)
        for g in ['item','design','store']:
            r=register(x,raw,'2026-12-15',16,g,True)[0]
            self.assertEqual((r['gross_demand'],r['stock_days_display'],r['rounded_avg_sale']),(27,43,2))

    def test_saved_variants(self):
        from unittest.mock import patch
        from app.main import Filters
        from app.prediction_view import detail
        x=pd.DataFrame(dict(item_id=[str(i) for i in range(485872,485878)],location_id='IDS040',
            store='DMC',family='Shoes',design_key='IFS-CFS26-020',invent_color='Tan',
            invent_size=range(36,42),actual_units=[1,0,2,3,1,0],onhand=[0,0,1,4,0,1],
            predicted_units=[.2201,.27,.2598,.3171,.1444,.1758],remaining_predicted_units=0,stock_imputed=False))
        with patch('app.prediction_view.scoped_run',return_value=(x,'fixture')):
            t=detail(Filters(),'IFS-CFS26-020','design')['variants']
        self.assertEqual(sum(r['gap'] is None for r in t),1)
        self.assertEqual(sum(r['gap'] is not None and r['gap']>5 for r in t),4)
        self.assertEqual(sum(r['gap'] is not None and r['sold']==0 for r in t),1)
        x.loc[0,'stock_imputed']=True
        self.assertTrue(pd.isna(frozen_frame(x).on_hand.iloc[0]))

    def test_single_unit_difference(self):
        x=sample().iloc[:2].copy()
        x['sold']=[0,1]
        x['on_hand']=[2,1]
        r=routes(x)[0]
        self.assertEqual((r['units'],r['from_actual_st'],r['to_actual_st'],r['from_after'],r['to_after']),(1,0,.5,1,2))
        x['missing_sale_row']=[True,False]
        self.assertFalse(routes(x))
        x['on_hand']=[1,0]
        self.assertFalse(routes(x))

    def test_actual_ratio_does_not_change_with_draft(self):
        x=sample()
        r=routes(x)
        for a in r:
            self.assertAlmostEqual(a['from_actual_st'],1/11)
            self.assertEqual(a['from_stock'],10)

    def test_filtered_plan_preserves_full_sender_totals(self):
        from app.planning import decision_context
        d=sample().assign(sold=[0,1,1],on_hand=[4,1,1])
        rows=routes(d,{'IDS2'})
        self.assertEqual(len(rows),1)
        raw=pd.DataFrame(dict(sales_date=pd.date_range('2026-11-16',periods=30),
                              item_id='01',location_id='IDS2',qty=[0]*29+[1]))
        decision_context(rows,d,raw,'2026-12-01','2026-12-15',False)
        r=rows[0]
        self.assertEqual((r['units'],r['total_out'],r['sender_final']),(1,2,2))
        self.assertEqual((r['to_cover'],r['to_final_cover']),(15,30))
        self.assertEqual(r['decision'],'Review low volume')
        self.assertEqual(r['to_30d'],1)
        self.assertIsNone(r['to_60d'])
        self.assertIsNone(r['from_cover'])

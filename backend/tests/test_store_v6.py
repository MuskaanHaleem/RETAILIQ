import unittest
from unittest.mock import patch
from pathlib import Path
import pandas as pd
from app import prediction_view as pv
from app.main import Filters

class StoreCheck(unittest.TestCase):
    def test_saved(self):
        d=pd.DataFrame(dict(location_id=['A','A','B','C','D'],store=['East','East','West','North','South'],family=['Shoes']*4+['Bags'],actual_units=[5,3,1,0,1],onhand=[5,7,9,4,1],predicted_units=[4,None,0,None,1],profile='Flagship'))
        with patch.object(pv,'MODE','local'),patch.object(pv,'latest_dec15_run',return_value=(Path('.'),{})),patch.object(pv,'load_run',return_value=d):
            with patch.object(Path,'glob',return_value=[]),patch.object(Path,'stat') as stat:
                stat.return_value.st_mtime_ns=1
                rows=pv.store_rows(Filters('2026-12-01','2026-12-15','Shoes'),d)
                self.assertEqual(len(rows),3)
                self.assertEqual([r['expected_st'] for r in rows],[.2,0,None])
                self.assertEqual(rows[0]['sell_through'],.4)
                self.assertEqual(rows[0]['forecast_pairs'],1)
                self.assertIsNone(pv.store_rows(Filters('2026-12-01','2026-12-01','Shoes'),d))

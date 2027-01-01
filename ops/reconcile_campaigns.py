"""Compare archived campaign outputs with the actual trusted Streamlit V94 functions."""
import ast, sys, os
from pathlib import Path
import pandas as pd,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
os.environ.setdefault('IDEAS_MODE','demo')
from app.campaign_view import rows,run_path,read_run
v94=Path(sys.argv[1]);tree=ast.parse(v94.read_text());names={'campaign71_totals','campaign76_prior','campaign82_rate','year84_plan'}
env={'pd':pd,'np':np,'C72_GROUP':['location_id','season','family','gender','subcategory','detail_subcategory','color','size']}
for n in tree.body:
 if isinstance(n,ast.FunctionDef) and n.name in names:exec(compile(ast.Module(body=[n],type_ignores=[]),str(v94),'exec'),env)
p=run_path();cat=pd.read_csv(p/'catalog.csv');e=pd.read_csv(p/'events.csv');a=pd.read_csv(p/'event_coverage.csv')
for fam,camp,year,level,sub,colour,keys in [
 ('Shoes','Year-End Sale',True,'detail_subcategory','','',['family','detail_subcategory']),
 ('Bags','Year-End Sale',True,'detail_subcategory','','',['family','detail_subcategory']),
 ('Shoes','Year-End Sale',True,'color','Slippers','',['color']),
 ('Shoes','Year-End Sale',True,'size','Slippers','Beige',['size']),
 ('Shoes','Blessed Friday Sale',False,'color','Slippers','',['color']),
 ('Bags','Summer / Season Clearance',False,'detail_subcategory','','',['family','detail_subcategory'])]:
    c=cat[(cat.phase=='Main')&(cat.campaign_family==camp)].iloc[0];ed=e[e.campaign_key.eq(c.campaign_key)].sort_values('start',ascending=False);r=ed.iloc[0];q=p/c.code
    h,f,d=read_run(p,c.code,tuple((q/n).stat().st_mtime_ns for n in ['historical.csv.gz','forecast.csv.gz','daily_actual.csv.gz']))
    horizon=18 if year else 15
    if year:f=env['year84_plan'](h[h.event_id.eq(r.event_id)],f,int(r.days))
    def scoped(x):
        x=x[x.family.eq(fam)]
        if sub:x=x[x.detail_subcategory.eq(sub)]
        if colour:x=x[x.color.eq(colour)]
        return x.copy()
    h,f,d=map(scoped,(h,f,d));h['_no_snapshot']=~h.event_id.isin(a.loc[a.close_stock_rows.gt(0),'event_id'])
    t=env['campaign71_totals'](h[h.event_id.eq(r.event_id)],f,keys,horizon)
    t=t.merge(env['campaign76_prior'](h,d,ed,a,r.event_id,keys),on=keys,how='left')
    if year:
        older=env['campaign71_totals'](h[h.event_id.eq(ed.iloc[1].event_id)],f.iloc[:0],keys,horizon)
        t=t.merge(older[keys+['actual_units','actual_st']].rename(columns={'actual_units':'older','actual_st':'older_st'}),on=keys,how='outer')
        t['expected_units']=t.expected_units.fillna(0);t['older_st']/=100
    t['future']=env['campaign82_rate'](t.actual_st,int(r.days),horizon)/100
    if not year:
        t['future']=t.future.where(t.recorded_physical_stock.gt(0)&bool(r.event_id in a.loc[a.close_stock_rows.gt(0)&a.source_days.eq(a.calendar_days),'event_id'].values));t['expected_units']=t.future*t.recorded_physical_stock
    t['actual_st']/=100;t['prior_st']/=100
    api=pd.DataFrame(rows(fam,level,camp,sub,colour,'','','',15,'latest','All seasons',year,{})['rows'])
    fields=['actual_units','actual_st','expected_units','future','prior_st']+(['older','older_st'] if year else [])
    # V94 attaches prior ST after outer merge, including older-only groups.
    if year:fields.remove('prior_st')
    actual=api[keys+fields].sort_values(keys).set_index(keys)
    reference=t[keys+fields].sort_values(keys).set_index(keys)
    assert actual.index.equals(reference.index),(fam,camp,level,'group identity mismatch')
    np.testing.assert_allclose(actual.astype(float),reference.astype(float),rtol=1e-8,atol=1e-8,equal_nan=True)
    print(f'PASS {fam} | {camp} | {level} | {len(api)} groups: {", ".join(fields)}',flush=True)

from pathlib import Path
from contextlib import asynccontextmanager
import os, secrets, logging, hashlib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, Depends, HTTPException, Query
from fastapi.responses import RedirectResponse, JSONResponse, FileResponse
from pydantic import BaseModel, Field
from .data import MODE,db,selection,bounds,enrich_detail,get_kpis,rank,get_options,json_records,asp_group,clean
from . import auth
from .v94_metrics import KEY
from .movement import movers
from .data import ROOT
log=logging.getLogger('ideas')
@asynccontextmanager
async def lifespan(app):
    if MODE not in ('demo','local','live'):raise RuntimeError('IDEAS_MODE must be live, local or demo.')
    if MODE=='live':
        from .preflight import validate
        validate()
    if MODE=='local':
        if auth.ORIGIN not in ('http://127.0.0.1:5173','http://localhost:5173'):raise RuntimeError('Local database preview requires a loopback origin.')
        if any(not os.getenv(x) for x in ['DB_HOST','DB_PORT','DB_NAME','DB_USER','DB_PASSWORD']):raise RuntimeError('Original project .env is missing database settings.')
    yield
app=FastAPI(title='IDEAS Retail Intelligence API',version='0.1.0',lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
@app.middleware('http')
async def security(request,call_next):
    if MODE in ('demo','local') and (not request.client or request.client.host not in ('127.0.0.1','::1','localhost','testclient')):
        return JSONResponse({'detail':'Demo is local only.'},403)
    if MODE=='local' and request.headers.get('host','').split(':')[0] not in ('127.0.0.1','localhost','testclient'):return JSONResponse({'detail':'Local preview is loopback only.'},403)
    response=await call_next(request)
    if MODE=='live' and response.status_code>=500:
        response=JSONResponse({'detail':'Reporting service unavailable. Contact your administrator.'},response.status_code)
    response.headers['Cache-Control']='no-store'
    response.headers['X-Content-Type-Options']='nosniff'
    return response
@app.get('/api/health')
def health():return {'status':'ok'}
@app.get('/api/auth/me')
def me(request:Request):
    try:u=auth.current(request)
    except HTTPException:return {'authenticated':False,'mode':MODE}
    return {'authenticated':True,'mode':MODE,**u}
@app.get('/api/auth/login')
def login(request:Request):
    if MODE in ('demo','local'):return RedirectResponse('/')
    auth.session_get(request.cookies.get(auth.COOKIE),consume=True)
    flow=auth.msal_app().initiate_auth_code_flow(scopes=[],redirect_uri=auth.ORIGIN+'/api/auth/callback')
    response=RedirectResponse(flow['auth_uri']);auth.cookie(response,auth.session_put({'flow':flow},600),600);return response
@app.get('/api/auth/callback')
def callback(request:Request):
    if MODE!='live':raise HTTPException(404)
    pending=auth.session_get(request.cookies.get(auth.COOKIE),consume=True)
    if not pending or 'flow' not in pending:raise HTTPException(400,'Sign-in expired. Please start again.')
    try:result=auth.msal_app().acquire_token_by_auth_code_flow(pending['flow'],dict(request.query_params))
    except ValueError:raise HTTPException(400,'Sign-in could not be verified.')
    claims=result.get('id_token_claims',{})
    roles=set(claims.get('roles',[]))
    if claims.get('tid')!=os.environ['ENTRA_TENANT_ID'] or not claims.get('oid') or not roles.intersection({'Retail.Admin','Retail.Viewer'}):
        raise HTTPException(403,'Your company account has not been assigned application access.')
    user={'id':claims['oid'],'name':claims.get('name','Company user'),'role':'Admin' if 'Retail.Admin' in roles else 'Viewer','csrf':secrets.token_urlsafe(32)}
    auth.audit(user['id'],'Sign in')
    r=RedirectResponse('/');auth.cookie(r,auth.session_put(user,3600),3600);return r
@app.post('/api/auth/logout')
def logout(request:Request,u=Depends(auth.current)):
    auth.csrf(request,u);auth.session_get(request.cookies.get(auth.COOKIE),consume=True)
    r=JSONResponse({'signed_out':True});r.delete_cookie(auth.COOKIE,path='/');return r
def load(force=False):
    try:return db.get(force=force)
    except Exception:
        log.exception('Reporting source not available')
        raise HTTPException(503,'Reporting data is unavailable or failed validation. Contact your administrator.')
class Filters:
    def __init__(self,start:str='',end:str='',family:str='All',gender:str='All',subcategory:str='All',season:str='All',store:str='All',profile:str='All',colour:str='All',size:str='All',design:str='All'):
        self.start=start;self.end=end
        self.filters=dict(family=family,gender=gender,subcategory=subcategory,season=season,location_id=store,profile=profile,invent_color=colour,invent_size=size,design=design)
def scoped(f,*,check_dates=False):
    raw,master,images,source,meta=load()
    try:a,b=bounds(meta,f.start,f.end,auth.settings()['days'])
    except (ValueError,TypeError) as e:raise HTTPException(422,str(e))
    m=selection(master,f.filters)
    d,tx=enrich_detail(raw,m,a,b)
    if check_dates:
        days=pd.date_range(a,b)
        tx.attrs['missing_days']=len(days.difference(raw.sales_date.dropna().unique()))
    return d,tx,images,source,meta,a,b,m
@app.get('/api/meta')
def meta(family:str='All',u=Depends(auth.current)):
    _,m,_,_,meta=load()
    from .prediction_view import latest_dec15_run,ROOT
    run=latest_dec15_run(ROOT)[0] if MODE!='demo' else None
    return {**meta,'saved_run':run.name if run else None,'options':get_options(selection(m,{'family':family})),'settings':auth.settings()}
@app.get('/api/overview')
def overview(f:Filters=Depends(),u=Depends(auth.current)):
    d,tx,_,_,meta,a,b,_=scoped(f)
    series=tx.groupby(tx.sales_date.dt.strftime('%Y-%m-%d'))[['sales','qty']].sum(min_count=1).reset_index().rename(columns={'sales_date':'date','sales':'sales_value','qty':'sold'}) if not tx.empty else pd.DataFrame(columns=['date','sales_value','sold'])
    return {'meta':meta,'start':a,'end':b,'kpis':get_kpis(d),'trend':json_records(series),'categories':rank(d,['family','subcategory'],12),'stores':rank(d,['location_id','store_name'],auth.settings()['top']),'families':rank(d,['family'],10),'sizes':rank(d,['invent_size'],12,sort='sold')}
@app.get('/api/demo-photo/{item_id}')
def demo_photo(item_id:str,u=Depends(auth.current)):
    if MODE!='demo':raise HTTPException(404)
    _,_,images,_,_=load()
    url=images.get(item_id)
    if not url:raise HTTPException(404)
    path=ROOT/'demo/photos'/(hashlib.sha256(url.encode()).hexdigest()+'.jpg')
    if not path.is_file():raise HTTPException(404)
    return FileResponse(path,media_type='image/jpeg')

def product_cards(d,images,source,by):
    keys=['design','family'] if by=='design' else ['item_id']
    if d.empty:return []
    results=[]
    for key,g in d.groupby(keys,dropna=False,sort=False):
        kp=get_kpis(g)
        variants=[]
        for item,v in g.groupby('item_id'):
            item=str(item)
            if item in images:
                variants.append({'item_id':item,'source_item_id':str(source.get(item,item)),'url':('/api/demo-photo/'+item) if MODE=='demo' and (ROOT/'demo/photos'/(hashlib.sha256(images[item].encode()).hexdigest()+'.jpg')).is_file() else images[item],'image_key':images[item],'colour':str(v.invent_color.iloc[0]),'size':str(v.invent_size.iloc[0])})
        # deduplicate physical URLs, prefer exact matches; never invent a variant photograph.
        variants.sort(key=lambda v:v['source_item_id']!=v['item_id'])
        unique={};[unique.setdefault(v['image_key'],v) for v in variants]
        prices=g.retail_price.dropna().unique()
        result={'key':str(g.design.iloc[0]) if by=='design' else str(g.item_id.iloc[0]),'design':str(g.design.iloc[0]),'name':str(g.product_name.iloc[0]),'family':str(g.family.iloc[0]),'gender':str(g.gender.iloc[0]),'subcategory':str(g.subcategory.iloc[0]),'season':str(g.season.iloc[0]),'item_id':str(g.item_id.iloc[0]),'variant_count':int(g.item_id.nunique()),'colour':str(g.invent_color.iloc[0]),'size':str(g.invent_size.iloc[0]),'retail_price':float(prices[0]) if len(prices)==1 else None,'images':list(unique.values()),**kp}
        results.append(result)
    return results
@app.get('/api/catalogue')
def catalogue(f:Filters=Depends(),by:str=Query('design',pattern='^(design|item)$'),page:int=Query(1,ge=1),limit:int=Query(12,ge=1,le=48),search:str=Query('',max_length=100),sort:str=Query('sales_value',pattern='^(sales_value|sold|on_hand|sell_through)$'),u=Depends(auth.current),pace:str='All movers'):
    d,_,images,source,_,a,b,_=scoped(f)
    d=movers(d,by,pace)
    if search:
        hit=pd.Series(False,index=d.index)
        for col in ['product_name','item_id','design','invent_color']:hit|=d[col].astype(str).str.contains(search,case=False,regex=False)
        if by=='design':hit=d.design.isin(d.loc[hit,'design'])
        d=d.loc[hit]
    if d.empty:return {'rows':[],'total':0,'start':a,'end':b}
    keys=['design','family'] if by=='design' else ['item_id']
    order=d.groupby(keys,dropna=False)[['sold','sales_value','on_hand']].sum(min_count=1).reset_index()
    supply=order.sold+order.on_hand
    order['sell_through']=order.sold/supply.where(supply.ne(0))
    order=order.sort_values(sort,ascending=False,na_position='last',kind='stable')
    chosen=order.iloc[(page-1)*limit:page*limit][keys]
    page_data=d.merge(chosen,on=keys,how='inner',validate='many_to_one')
    rows=product_cards(page_data,images,source,by)
    order_map={(str(r['design']),str(r['family'])) if by=='design' else str(r['item_id']):i for i,r in enumerate(chosen.to_dict('records'))}
    rows.sort(key=lambda r:order_map.get((r['design'],r['family']) if by=='design' else r['item_id'],0))
    return {'rows':rows,'total':len(order),'start':a,'end':b}
@app.get('/api/prediction-cards')
def prediction_cards(f:Filters=Depends(),by:str=Query('design',pattern='^(design|item)$'),page:int=Query(1,ge=1),limit:int=Query(6,ge=1,le=24),search:str='',sort:str='sold',status:str='All products',mode:str='actual',u=Depends(auth.current),pace:str='All movers'):
    from .prediction_view import cards
    from .campaign_view import photo_url
    _,master,images,source,_=load()
    try:
        result=cards(f,by,master,images,source,photo_url,search,sort,status,page,limit,mode,pace)
    except (ValueError,OSError,KeyError,TypeError) as e:
        log.exception('Saved V94 forecast could not be verified')
        raise HTTPException(503,'Saved V94 prediction run failed validation: '+str(e))
    if result is not None:return result
    # Actual-only fallback for other reporting windows or missing frozen runs. Preserve NULL predictions.
    if status not in ('All products','Data review','No net sales'):return {'rows':[],'total':0,'forecast_available':False}
    if status=='No net sales':
        d,_,images,source,_,a,b,_=scoped(f)
        d=movers(d,by,pace)
        keys=['design','family'] if by=='design' else ['item_id']
        if search:
            hit=d[['product_name','item_id','design']].astype(str).apply(lambda x:x.str.contains(search,case=False,regex=False)).any(axis=1)
            if by=='design':hit=d.design.isin(d.loc[hit,'design'])
            d=d[hit]
        group=d.groupby(keys,dropna=False).sold.sum(min_count=1).reset_index()
        chosen=group[group.sold.eq(0)].iloc[(page-1)*limit:page*limit][keys]
        rows=product_cards(d.merge(chosen,on=keys,how='inner'),images,source,by)
        result={'rows':rows,'total':int(group.sold.eq(0).sum())}
    else:
        result=catalogue(f,by,page,limit,search,sort if sort in ('sold','sales_value','on_hand','sell_through') else 'sold',u,pace)
    for r in result['rows']:
        r.update(expected_st=None,expected_units=None,gap=None,remaining_st=None,remaining_units=None,status='Data review')
    return {**result,'forecast_available':False}
    
@app.get('/api/prediction-detail')
def prediction_detail(key:str,by:str=Query('design',pattern='^(design|item)$'),f:Filters=Depends(),u=Depends(auth.current)):
    from .prediction_view import detail
    try:
        r=detail(f,key,by)
        if r is not None:return r
    except (ValueError,OSError,KeyError,TypeError) as e:raise HTTPException(503,'Frozen prediction detail could not be verified: '+str(e))
    return product(key,by,f,u)

@app.get('/api/product')
def product(key:str,by:str=Query('design',pattern='^(design|item)$'),f:Filters=Depends(),u=Depends(auth.current)):
    d,_,images,source,_,a,b,_=scoped(f)
    d=d[d['design' if by=='design' else 'item_id'].astype(str).eq(key)]
    if d.empty:raise HTTPException(404,'Product not recorded under current filters.')
    cards=product_cards(d,images,source,by)
    return {'product':cards[0],'variants':rank(d,['item_id','invent_color','invent_size'],500),'stores':rank(d,['location_id','store_name'],500)}
@app.get('/api/asp')
def asp(f:Filters=Depends(),scope:str=Query('retail',pattern='^(retail|all)$'),top:int=Query(10,ge=0,le=100),minimum:int=Query(1,ge=1),u=Depends(auth.current)):
    d,tx,_,_,meta,a,b,m=scoped(f)
    attrs=m[KEY+['profile','subcategory','design','branch','gender']]
    tx=tx.merge(attrs,on=KEY,how='left',validate='many_to_one')
    if scope=='retail':tx=tx.loc[tx.branch.eq(True)]
    r=asp_group(tx,['location_id','store_name','profile'])
    eligible=r.loc[r.status.eq('Eligible')&r.sold.ge(minimum)].sort_values(['sales_value','sold','location_id'],ascending=[False,False,True]).reset_index(drop=True)
    eligible.insert(0,'rank',eligible.index+1)
    return {'rows':json_records(eligible.head(top) if top else eligible),'eligible':len(eligible),'excluded':len(r)-len(eligible),'weighted_asp':float(eligible.sales_value.sum()/eligible.sold.sum()) if len(eligible) else None,'start':a,'end':b,'stores':json_records(eligible[['location_id','store_name']])}
@app.get('/api/asp/detail')
def asp_detail(f:Filters=Depends(),breakdown:str=Query('subcategory',pattern='^(subcategory|design)$'),scope:str=Query('retail',pattern='^(retail|all)$'),u=Depends(auth.current)):
    _,tx,_,_,_,_,_,m=scoped(f)
    tx=tx.merge(m[KEY+['subcategory','design','branch']],on=KEY,how='left',validate='many_to_one')
    if scope=='retail':tx=tx.loc[tx.branch.eq(True)]
    keys=['family','subcategory']+(['design'] if breakdown=='design' else [])
    return {'rows':json_records(asp_group(tx,keys).sort_values('sales_value',ascending=False))}
class Settings(BaseModel):
    days:int=Field(ge=1,le=90)
    top:int=Field(ge=10,le=30)
    cards:int=Field(ge=6,le=24)
@app.get('/api/admin')
def admin(u=Depends(auth.admin)):
    return {'settings':auth.settings(),'audit':auth.audit_rows(),'source':MODE}
@app.put('/api/admin/settings')
def save(value:Settings,request:Request,u=Depends(auth.admin)):
    auth.csrf(request,u);auth.save_settings(u['id'],value.model_dump());return {'settings':auth.settings()}
@app.post('/api/admin/refresh')
def refresh(request:Request,u=Depends(auth.admin)):
    auth.csrf(request,u)
    data=load(force=True);auth.audit(u['id'],'Reporting source refreshed',data[-1]['loaded_at']);return {'meta':data[-1]}

@app.get('/api/editions')
def editions(family:str,level:str='family',campaign:str='',sub:str='',colour:str='',size:str='',store:str='',edition:str='',horizon:int=Query(15,ge=15,le=30),method:str='latest',season:str='All seasons',year:bool=False,u=Depends(auth.current)):
    from .campaign_view import rows
    if family not in ('Shoes','Bags') or level not in ('family','detail_subcategory','color','size','store_name') or horizon not in (15,30) or method not in ('latest','trained'):raise HTTPException(422,'Invalid campaign selection.')
    try:return rows(family,level,campaign,sub,colour,size,store,edition,horizon,method,season,year,load()[2])
    except (ValueError,FileNotFoundError,KeyError) as e:
        log.exception('Campaign source unavailable')
        raise HTTPException(503,'Campaign report unavailable: '+str(e))

@app.get('/api/analysis')
def analysis(view:str,f:Filters=Depends(),horizon:int=Query(15,ge=1,le=30),u=Depends(auth.current)):
    if view=='ist':
        from .transfers import saved_plan
        try:return saved_plan(f)
        except (ValueError,KeyError,TypeError,OSError) as e:
            raise HTTPException(503,'IST planning unavailable: '+str(e))
    if view=='stores':
        from .prediction_view import store_rows
        try:
            saved=store_rows(f,load()[1])
            if saved is not None:return saved
        except (ValueError,OSError,KeyError,TypeError) as e:
            raise HTTPException(503,'Store forecast validation failed: '+str(e))
    d,tx,_,_,meta,a,b,m=scoped(f)
    if view in ['designs','items','stores']:
        dims={'designs':['design','product_name','subcategory'],'items':['item_id','design','invent_color','invent_size'],'stores':['store_name','location_id','profile']}[view]
        return rank(d,dims,len(d),'sold' if view=='stores' else 'sales_value')
    if view=='mix':
        return dict(colors=rank(d,['invent_color'],6,'sold'),matrix=rank(d,['store_name','invent_size'],len(d),'sold'),stores=rank(d,['store_name'],len(d)),designs=int(d.design.nunique()),locations=int(d.location_id.nunique()),stock=[int(z.sum()) for z in [d.on_hand.gt(0),d.on_hand.eq(0),d.on_hand.lt(0),d.on_hand.isna()]])
    if view not in ['ist','demand']:raise HTTPException(404)
    if d.empty:return []
    # Use complete sales windows only, always ending at the selected cutoff.
    raw=load()[0]
    q=d[KEY+['design','store_name','on_hand']].copy()
    q['daily']=np.nan;q['basis']=np.nan
    for days in [15,30,60]:
        start=pd.Timestamp(b)-pd.Timedelta(days-1,'d')
        col='L'+str(days)
        if start<pd.Timestamp(meta['first_date']):
            q[col]=np.nan;continue
        sold=raw[raw.sales_date.between(start,pd.Timestamp(b))].groupby(KEY,dropna=False).qty.sum(min_count=1)
        if view=='demand' and raw.loc[raw.sales_date.between(start,pd.Timestamp(b)),'sales_date'].nunique()!=days:
            q[col]=np.nan
            continue
        q=q.join(sold.rename(col),on=KEY)
        q[col]=q[col].fillna(0)
    if view=='demand':
        from .campaign_view import photo_url
        from .demand7 import demand_register
        q=demand_register(q,horizon)
        images=load()[2]
        q['image']=q.item_id.map(lambda i:photo_url(str(i),images))
        return json_records(q)

@app.get('/api/rankings')
def rankings(f:Filters=Depends(),group:str=Query('design',pattern='^(design|item|store|size|colour|subcategory)$'),item:str='All',u=Depends(auth.current)):
    from .campaign_view import photo_url
    if group=='size' and f.filters['family']=='Bags':
        raise HTTPException(422,'Size analysis is for shoes.')
    d,_,images,_,_,a,b,_=scoped(f)
    if item!='All': d=d[d.item_id.eq(item)]
    key={'store':'location_id','size':'invent_size','colour':'invent_color','item':'item_id'}.get(group,group)
    d=d[d[key].notna() & d[key].str.strip().ne('')].copy()
    if group=='size':d=d[~d[key].str.lower().isin(['none','nan','n/a','-'])]
    if d.empty:return []
    from .v94_metrics import summary,classify
    t=classify(summary(d,[key])).set_index(key)
    t=t.rename(columns={'receiving':'supply','sell_through':'st'})
    t['invalid']=t.missing_stock+t.negative_stock
    t['asp']=t.sales_value/t.sold.where(t.sold.gt(0)&t.sales_value.ge(0))
    t['id']=t.index
    d['image']=d.item_id.map(lambda i:photo_url(str(i),images))
    g=d.sort_values('sold',ascending=False,kind='stable').groupby(key,sort=False)
    t['label']=g.store_name.first() if group=='store' else g.product_name.first() if group in ('design','item') else t.index
    if group in ('design','item','colour'): t['image']=g.image.first()
    if group=='item':
        t['colour']=g.invent_color.first()
        t['size']=g.invent_size.first()
    return json_records(t)

@app.get('/api/store-leaders')
def store_leaders(f:Filters=Depends(),u=Depends(auth.current)):
    from .leaders import inputs,leaderboard
    try:return leaderboard(*inputs(f,lambda:scoped(f,check_dates=True)))
    except (ValueError,OSError,KeyError,TypeError):
        log.exception('Store ranking validation failed')
        raise HTTPException(503,'Store ranking unavailable. Check the saved run and reporting period.')

@app.get('/api/planning')
def planning(view:str=Query(pattern='^(ist|demand)$'),grain:str=Query('item',pattern='^(item|design|store|detail)$'),
             item:str='',horizon:int=Query(15,ge=1,le=30),f:Filters=Depends(),u=Depends(auth.current)):
    from copy import copy
    from .planning import register,routes,frozen_frame
    from .prediction_view import scoped_run
    from .campaign_view import photo_url
    raw,master,images,_,meta=load()
    scope=copy(f)
    scope.filters=f.filters.copy()
    visible=None
    if view=='ist':
        store=scope.filters.pop('location_id')
        profile=scope.filters.pop('profile')
        if profile!='All':
            visible=set(selection(master,dict(profile=profile,location_id=store)).location_id)
        elif store!='All':visible={store}
    try:
        saved,run=scoped_run(scope)
        if run is not None:
            d=frozen_frame(saved)
            source='Saved V94 · 1–15 Dec 2026 · '+run.name
            start,end=f.start,f.end
        else:
            d,tx,_,_,_,start,end,_=scoped(scope,check_dates=True)
            source=f'Sales {start} – {end} · Stock {meta.get("inventory_date") or "latest import"}'
            if view=='ist':
                if tx.attrs['missing_days']:
                    raise HTTPException(422,'Incomplete sales dates. Select a fully recorded period for IST.')
                d['missing_sale_row']=d.sold.isna()
                if MODE=='demo' and str(start)[:10]=='2026-12-01' and str(end)[:10]=='2026-12-15':
                    from .data import ROOT
                    # Only the bundled extract reconciled against the Dec 15 refresh.
                    digest=hashlib.sha256((ROOT/'demo'/'retail_snapshot.csv.gz').read_bytes()).hexdigest()
                    if digest=='405d7c974aa92f9fd5975113f84bc94bc645cab31059622f5171c0186d51bd4a':
                        d['sold']=d.sold.fillna(0)
                        d['missing_sale_row']=False
        related=[]
        if item and view=='ist':
            designs=d.loc[d.item_id.astype(str).eq(item),'design'].unique()
            siblings=d[d.design.isin(designs)&d.branch]
            related=json_records(siblings[['item_id','invent_color','invent_size']].drop_duplicates('item_id').sort_values('item_id'))
        if item:d=d[d.item_id.astype(str).eq(item)]
        if view=='ist':
            from .planning import check_snapshot_sales,store_evidence
            note='Only recorded sales are used. Missing sales are excluded.' if d.get('missing_sale_row',pd.Series(dtype=bool)).any() else 'Sales checked for the selected period. Zero means no net units sold.'
            if run is not None:d,note=check_snapshot_sales(d,run)
            audit={}
            rows=routes(d,visible,audit)
            from .planning import decision_context
            decision_context(rows,d,raw,start,end,run is not None)
            for row in rows:row['image']=photo_url(str(row['item_id']),images)
            return dict(rows=rows,source=source,branches=int(d.loc[d.branch,'location_id'].nunique()),audit=audit,related=related,note=note,evidence=store_evidence(d) if item else [])
        else:
            rows=register(d,raw,end,horizon,grain,run is not None)
            for r in rows:
                ident=r.pop('photo_id')
                if grain!='store':r['image']=photo_url(str(ident),images)
        return dict(rows=rows,source=source,branches=int(d.loc[d.branch,'location_id'].nunique()))
    except (KeyError,ValueError,OSError,TypeError) as e:
        log.exception('Planning data could not be validated')
        raise HTTPException(503,'Planning data failed validation. Check the snapshot and product mapping.') from e

"""Release checks run inside the candidate API container."""
import os
from urllib.parse import urlsplit
from uuid import UUID
from . import auth

def validate():
    required='ENTRA_TENANT_ID ENTRA_CLIENT_ID ENTRA_CLIENT_SECRET DB_HOST DB_PORT DB_NAME DB_USER DB_PASSWORD'.split()
    missing=[x for x in required if not os.getenv(x,'').strip()]
    if missing:raise RuntimeError('Missing live configuration: '+', '.join(missing))
    u=urlsplit(auth.ORIGIN)
    if u.scheme!='https' or not u.hostname or u.hostname.endswith('.example.com') or u.username is not None or u.path or u.query or u.fragment or u.port not in (None,443) or any(c.isspace() for c in auth.ORIGIN):
        raise RuntimeError('Set an HTTPS production origin without a path')
    for key in ['ENTRA_TENANT_ID','ENTRA_CLIENT_ID']:
        if str(UUID(os.environ[key]))!=os.environ[key]:raise RuntimeError(key+' must be a lowercase UUID')
    if os.getenv('DB_SSLMODE','verify-full')!='verify-full':raise RuntimeError('Database TLS verification required')
    if not 1<=int(os.environ['DB_PORT'])<=65535:raise RuntimeError('Invalid database port')
    auth.connect().close()

def run():
    from . import main, prediction_view,transfers
    if main.MODE!='live':raise RuntimeError('Requires live environment')
    validate()
    token=auth.session_put({'probe':True},60)
    if not auth.session_get(token,consume=True):raise RuntimeError('Session check failed')
    auth.msal_app()
    _,master,images,_,meta=main.load()
    if not images:raise RuntimeError('Missing product image catalogue')
    print('PostgreSQL rows',meta['row_count'],'sales through',meta['last_date'],flush=True)
    for family in ('Shoes','Bags'):
        f=main.Filters('2026-12-01','2026-12-15',family)
        d,path=prediction_view.scoped_run(f)
        if path is None or d.empty or not d.predicted_units.notna().any():raise RuntimeError(family+' saved forecasts unavailable')
        if not master.loc[master.family.eq(family),'item_id'].isin(images).any():raise RuntimeError(family+' image mapping unavailable')
        for end in ('07','15','30'):
            r=main.store_leaders(main.Filters('2026-11-01','2026-11-'+end,family),None)
            if not r['source'].startswith('November') or not r['total']:raise RuntimeError('November report missing')
        for year in (False,True):
            if not main.editions(family,horizon=15,year=year,u=None)['rows']:raise RuntimeError('Campaign archive missing for '+family)
        print(family,path.name,'IST routes',len(transfers.saved_plan(f)),flush=True)
    print('Source checks passed. Test sign-in and user roles before release.')
if __name__=='__main__':run()

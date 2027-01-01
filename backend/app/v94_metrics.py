# Pure calculation functions extracted unchanged from IDEAS V94. UI code excluded.
from urllib.parse import urlparse
import numpy as np
import pandas as pd
KEY = ['location_id','item_id','invent_color','invent_size']
FKEY = ['location_id','store_name','level_4','product_search_name']
ATTR = ['store_name','product_name','product_search_name','level_1','level_2','level_3','level_4','retail_price']
TEXT = list(dict.fromkeys(KEY+FKEY+ATTR[:-1]))
NUM = ['qty','sales','onhand_quantity','available_onhand_quantity','retail_price']
COLS = list(dict.fromkeys(['sales_date']+TEXT+NUM))
def family(s):
    s = s.astype('string').fillna('').str.lower()
    bag = s.str.contains(r'bag|wallet|clutch|card holder|pouch',regex=True)
    shoe = s.str.contains(r'footwear|shoe|flat|khussa|kolah?puri|kolhapuri|kohlapuri|peshawari|sandal|slipper|heel|mule|slingback|mocass|loafer|pump',regex=True)
    return np.select([bag,shoe],['Bags','Shoes'],default='Other / review')

def resolved_family(level4, product_name):
    """Prefer explicit product names; retain source categories for joins.
    Unknown names fall back to the category. Packaging stays outside both families.
    """
    source=pd.Series(family(level4),index=level4.index)
    name=product_name.astype('string').fillna('').str.lower()
    # Normalise observed spelling variations and additional footwear terms.
    name=name.str.replace(r'\bsandles?\b','sandal',regex=True)
    name=name.str.replace(r'\bslides?\b','slipper',regex=True)
    inferred=pd.Series(family(name),index=level4.index)
    out=inferred.where(inferred.ne('Other / review'),source)
    packaging=(level4.astype('string').str.contains(r'empty\s+box',case=False,regex=True,na=False)
               | name.str.contains(r'\bempty\b.*\bbox\b',regex=True,na=False))
    return out.mask(packaging,'Other / review')

def prepare(raw):
    missing=set(COLS)-set(raw.columns)
    if missing: raise ValueError(f'Missing database columns: {sorted(missing)}')
    d=raw[COLS].copy()
    d['sales_date']=pd.to_datetime(d.sales_date,errors='raise').dt.normalize()
    for c in TEXT: d[c]=d[c].astype('string')
    for c in NUM: d[c]=pd.to_numeric(d[c],errors='raise')
    if d[KEY].isna().any().any() or d[KEY].eq('').any().any(): raise ValueError('Missing inventory identity. Review Notebook 01 before aggregating.')
    if d.loc[d.sales_date.isna(),'qty'].notna().any() or d.loc[d.sales_date.notna(),'qty'].isna().any(): raise ValueError('Unexpected missing or undated sales quantity. Review source data.')
    g=d.groupby(KEY,dropna=False,sort=False)
    if g.onhand_quantity.count().gt(1).any() or g.available_onhand_quantity.count().gt(1).any(): raise ValueError('Repeated inventory records detected. Cannot safely sum stock; review the inventory grain first.')
    conflicts=[c for c in ATTR if g[c].nunique().gt(1).any()]
    if conflicts: raise ValueError(f'Conflicting product/store attributes: {conflicts}. Resolve before aggregation.')
    master=g[ATTR].first().join(g[['onhand_quantity','available_onhand_quantity']].sum(min_count=1)).reset_index().rename(columns={'onhand_quantity':'on_hand','available_onhand_quantity':'available_onhand'})
    master['family']=resolved_family(master.level_4,master.product_name)
    # If future imports disagree about one item, keep it out of both families.
    ambiguous=master.groupby('item_id')['family'].transform('nunique').gt(1)
    master.loc[ambiguous,'family']='Other / review'
    return d,master

def calculate(master, raw, start, end):
    # Filter dates on sales only; inventory remains the latest imported snapshot.
    tx=raw.loc[raw.sales_date.between(pd.Timestamp(start),pd.Timestamp(end))].merge(master[KEY+['family']],on=KEY,how='inner',validate='many_to_one')
    sold=tx.groupby(KEY,dropna=False)[['qty','sales']].sum(min_count=1).rename(columns={'qty':'sold','sales':'sales_value'}).reset_index()
    detail=master.merge(sold,on=KEY,how='left',validate='one_to_one')
    detail['receiving']=detail[['sold','on_hand']].sum(axis=1,min_count=1)
    detail['sell_through']=detail.sold/detail.receiving.where(detail.receiving.ne(0))
    detail['missing_stock']=detail.on_hand.isna()
    detail['negative_stock']=detail.on_hand.lt(0)
    return detail,tx

def summary(detail, dims):
    g=detail.groupby(dims,dropna=False,sort=False)
    s=g[['sold','on_hand','available_onhand','sales_value']].sum(min_count=1).reset_index()
    s['missing_stock']=g.missing_stock.sum().to_numpy()
    s['negative_stock']=g.negative_stock.sum().to_numpy()
    s['negative_sales']=g.sold.agg(lambda x: x.lt(0).sum()).to_numpy()
    s['receiving']=s[['sold','on_hand']].sum(axis=1,min_count=1)
    s['sell_through']=s.sold/s.receiving.where(s.receiving.ne(0))
    return s

def totals(d):
    sold,stock,available,revenue=d[['sold','on_hand','available_onhand','sales_value']].sum(min_count=1)
    receiving=pd.Series([sold,stock]).sum(min_count=1)
    return dict(sold=sold,on_hand=stock,available_onhand=available,sales_value=revenue,receiving=receiving,sell_through=sold/receiving if pd.notna(receiving) and receiving!=0 else np.nan,asp=revenue/sold if pd.notna(sold) and sold>0 else np.nan)

def valid_image_url(value):
    if not isinstance(value,str): return False
    try:
        u=urlparse(value)
        return u.scheme=='https' and u.hostname=='cdn.shopify.com' and not u.username and not u.password and u.port in (None,443)
    except ValueError:
        return False

def workspace_gender_label(value):
    """Recognize whole gender words, including source aliases such as FA-Ladies."""
    import re
    if pd.isna(value):return None
    text=str(value).strip().casefold()
    if re.search(r"\bunisex\b",text):return 'Unisex'
    ladies=bool(re.search(r"\b(?:ladies|lady|women|woman|female|girls?)\b",text))
    gents=bool(re.search(r"\b(?:gents|gent|men|man|male|boys?)\b",text))
    return 'Ladies' if ladies and not gents else 'Gents' if gents and not ladies else None

def resolve_workspace_gender(frame,mapping):
    """Filter at the original sales/stock grain using Item ID gender.
    Explicit product names protect against mislabeled sales categories if a
    master record is unavailable. Conflicting verified attributes are reviewed,
    not assigned to Ladies/Gents by a potentially stale source label.
    """
    x=frame.copy()
    known=x.item_id.astype(str).str.strip().map(mapping)
    name=x.product_name.map(workspace_gender_label)
    detail=x.level_4.map(workspace_gender_label)
    source=x.level_2.map(workspace_gender_label)
    chosen=known.fillna(name).fillna(detail).fillna(source).fillna('Other / review')
    # A master/name contradiction merits review unless the name is ambiguous.
    master_conflict=known.notna() & known.ne('Other / review') & name.notna() & known.ne(name)
    fallback_conflict=known.isna() & name.notna() & detail.notna() & name.ne(detail)
    chosen=chosen.mask(master_conflict | fallback_conflict,'Other / review')
    # A single Item ID cannot belong to two genders because different stores
    # have inconsistent metadata. Keep every row for review without changing data.
    inconsistent=chosen.groupby(x.item_id.astype(str).str.strip()).transform('nunique').gt(1)
    x['workspace_gender']=chosen.mask(inconsistent,'Other / review')
    return x

def sw25_location_role(name):
    t=str(name).casefold()
    if 'closed' in t: return 'Closed / review'
    if any(k in t for k in ('corporate sales','warehouse','agency ','online store','e-commerce')): return 'Non-retail / review'
    return 'Branch / unverified'

def classify(s, low=.30, high=.70, min_receiving=10):
    if not 0 <= low < high <= 1: raise ValueError('Risk threshold must be below winning threshold.')
    s=s.copy()
    invalid=(s.missing_stock.gt(0)|s.negative_stock.gt(0)|s.negative_sales.gt(0)|s.receiving.isna()|s.receiving.le(0)|s.sell_through.lt(0)|s.sell_through.gt(1))
    # NULL sales = no recorded sales in the selected extract, not a verified zero.
    # Keep these rows visible separately and do not assign a fabricated ratio.
    blank=s.sold.isna()
    s['performance']=np.select([invalid,blank & s.on_hand.gt(0),blank,s.receiving.lt(min_receiving),s.sell_through.ge(high),s.sell_through.lt(low)&s.on_hand.gt(0)],['Review data','No recorded sales / stock remains','No recorded sales','Low volume','Winning','At risk'],default='Average')
    return s

SW22_KEYS=["location_id","item_id"]
def sw22_ist(mtd,updated,buffer=.25):
    """Conservative, integer-unit transfer candidates; never execute a transfer.
    Same SKU only. Both branches must have a valid MTD comparison, observed stock,
    and a saved original forecast. Protect donor remaining forecast + safety buffer.
    No planned net receipts, transit, reservations or costs are available.
    """
    if not 0<=buffer<=1: raise ValueError('Invalid safety buffer')
    a=mtd[SW22_KEYS+['actual_units','onhand','actual_st','expected_st','gap_pp']].copy()
    if 'location_role' in mtd: a=a.loc[mtd.location_role.eq('Branch / unverified')].copy()
    b=updated[SW22_KEYS+['current_stock','remaining_predicted_units','original_available']].copy()
    if 'location_role' in updated: b=b.loc[updated.location_role.eq('Branch / unverified')].copy()
    if a.duplicated(SW22_KEYS).any() or b.duplicated(SW22_KEYS).any(): raise ValueError('Duplicate transfer keys')
    z=a.merge(b,on=SW22_KEYS,how='inner',validate='one_to_one')
    original=z.original_available.astype(str).str.strip().str.lower().isin(['true','1','1.0'])
    valid=(z.location_id.ne('__UNALLOCATED__') & original & z.actual_units.ge(0) & z.onhand.ge(0) & z.current_stock.ge(0) & z.remaining_predicted_units.ge(0) & z.actual_st.between(0,1) & z.expected_st.notna() & np.isclose(z.onhand,z.current_stock,equal_nan=False))
    z=z.loc[valid & np.isfinite(z.current_stock) & np.isfinite(z.remaining_predicted_units) & np.isfinite(z.expected_st)].copy()
    z['reserve']=np.maximum(1,np.ceil(z.remaining_predicted_units*(1+buffer)))
    z['surplus']=(np.floor(z.current_stock)-z.reserve).clip(lower=0).astype(int)
    z['need']=(np.floor(z.remaining_predicted_units)-np.ceil(z.current_stock)).clip(lower=0).astype(int)
    cols=['item_id','from_store','to_store','units','from_stock','to_stock','from_actual_st','from_expected_st','to_actual_st','to_expected_st','from_remaining_demand','to_remaining_demand','from_reserve','from_stock_after','to_stock_after','uncovered_need_after']
    rows=[]
    for sku,g in z.groupby('item_id',sort=True):
        donors=g.loc[g.surplus.gt(0)].sort_values(['actual_st','surplus','location_id'],ascending=[True,False,True])
        receivers=g.loc[g.need.gt(0)&g.actual_units.gt(0)].sort_values(['need','actual_st','location_id'],ascending=[False,False,True])
        avail=donors.set_index('location_id').surplus.to_dict()
        balances=g.set_index('location_id').current_stock.to_dict()
        for r in receivers.itertuples(index=False):
            need=int(r.need)
            for s in donors.itertuples(index=False):
                if need<=0: break
                if s.location_id==r.location_id or r.actual_st<=s.actual_st or avail[s.location_id]<=0: continue
                n=min(need,avail[s.location_id]); before_s=balances[s.location_id]; before_r=balances[r.location_id]
                avail[s.location_id]-=n; need-=n; balances[s.location_id]-=n; balances[r.location_id]+=n
                rows.append(dict(item_id=sku,from_store=s.location_id,to_store=r.location_id,units=n,from_stock=before_s,to_stock=before_r,from_actual_st=s.actual_st,from_expected_st=s.expected_st,to_actual_st=r.actual_st,to_expected_st=r.expected_st,from_remaining_demand=s.remaining_predicted_units,to_remaining_demand=r.remaining_predicted_units,from_reserve=s.reserve,from_stock_after=balances[s.location_id],to_stock_after=balances[r.location_id],uncovered_need_after=need))
    return pd.DataFrame(rows,columns=cols),z

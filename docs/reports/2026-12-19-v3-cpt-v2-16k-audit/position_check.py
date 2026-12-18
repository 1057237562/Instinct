import polars as pl
from pathlib import Path
import json
d=Path('eval/v3_cpt_v2_16k_20261219_audit')
s=16383
totals={}
for k in ['wsd_decay_16k_v2','cpt_algo_3b','cpt_v2_clean','cpt_v2_16k_clean']:
 ds=pl.scan_parquet('dataset/pretrain_v3_'+k+'.parquet').select(pl.col('component_id').alias('src'),pl.col('token_count').alias('n')).collect(engine='streaming')
 n=pl.col('n')
 end=n.cum_sum()
 start=end-n
 windows=(ds['n'].sum()-1)//s
 lim=windows*s+1
 boundary=start-start%s+s
 a=(pl.min_horizontal(end,pl.lit(lim),boundary+1)-start).clip(lower_bound=0)
 b=(pl.min_horizontal(end,pl.lit(lim))-boundary).clip(lower_bound=0)
 cutoffs=[4096,8192,12288,14336,15360,16000]
 assert ds['n'].max()<=s+1
 table=ds.select('src',n,a.alias('first'),b.alias('second')).group_by('src').agg(pl.len(),pl.col('n').sum(),((pl.col('second')>1)&(n>4096)).sum().alias('long_cuts'),(n>4096).sum().alias('long_docs'),*[(sum((pl.col(m)-c).clip(lower_bound=0) for m in ['first','second'])).sum().alias('p'+str(c)) for c in cutoffs],*[((pl.max_horizontal('first','second'))>c).sum().alias('rows'+str(c)) for c in cutoffs]).sort('src')
 totals[k]={'all':table.drop('src').sum().to_dicts()[0],'lanes':table.to_dicts()}
 print(k,totals[k]['all'])
 if k=='cpt_v2_16k_clean':print(table.filter(pl.col("long_docs")>0).write_csv())
(d/'position_counts.json').write_text(json.dumps(totals,indent=2))
import polars as pl,json
from pathlib import Path
d=Path('dataset/v3_wsd_50b/cpt_v2_inventory/final_bal16k')
p=d/'local_v2_bal16k_clean'
x=pl.read_csv(p/'selection.tsv',separator='\t',schema_overrides={'text_id':pl.String,'problem':pl.String})
idf=pl.DataFrame({'file':range(len(json.load(open(d/'pool.json'))['paths'])),'src':json.load(open(d/'pool.json'))['paths']})
x=x.join(idf,on='file')
z=x.filter(pl.col('tokens')>4096)
print(z.group_by('lane').agg(pl.len(),pl.col('tokens').sum(),*[(pl.col('tokens')-c).clip(lower_bound=0).sum().alias('nominal_'+str(c)) for c in (4096,8192,12288,15360)]).sort('lane').write_csv())
cap=pl.scan_csv(d/'capacity.tsv',separator='\t',schema_overrides={'text_id':pl.String,'parent':pl.String,'problem':pl.String}).filter(pl.col('old')==1).select('text_id').collect(engine='streaming')
print('matches_old',x.join(cap,on='text_id',how='semi').group_by('lane').agg(pl.len(),pl.col('tokens').sum()).rows())
y=pl.read_csv(d.parent/'final/local_v2_16k_clean/selection.tsv',separator='\t',schema_overrides={'text_id':pl.String,'problem':pl.String})
print('same rows and tokens as live',x.join(y,on='text_id',how='semi').select(pl.len(),pl.col('tokens').sum()).rows())
result={}
for k,v in [('all',z),('python',z.filter(pl.col('lane').is_in(['python_long','source_long'])))]:
 result[k]=[]
 for c in (4096,8192,12288,15360):
  u=(v['tokens']-c).clip(lower_bound=0).sum()
  result[k].append(dict(context=c,nominal=u,expected=u*(16384-c)/16383))
print(result)
Path('eval/v3_cpt_v2_16k_20261219_audit/balanced_iter2.json').write_text(json.dumps(result,indent=2))

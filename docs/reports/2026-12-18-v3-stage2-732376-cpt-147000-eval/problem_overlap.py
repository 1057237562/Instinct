"""Recompute exact problem overlap from Instinct V3 training text. Run from the repository root."""
import json
import os
from pathlib import Path
from time import perf_counter
os.environ.setdefault('POLARS_MAX_THREADS','5')
import polars as pl
import numpy as np
import hashlib

start = perf_counter()
root = Path('dataset')
out = Path(__file__).resolve().parent
paths = {
    'cpt': root/'pretrain_v3_cpt_algo_3b.parquet',
    's2': root/'pretrain_v3_wsd_decay_16k_v2.parquet',
}
components = {
    'cpt': ['cpt:algo:ocr1_concise_py','cpt:algo:ocr2_concise_py','cpt:algo:kodcode_typed_py'],
    's2': ['s2:comp:ocr1','s2:comp:ocr2'],
}
def checkpoint(stem, directory):
    with np.load(Path('out')/(stem+'_1536.npz'), allow_pickle=False) as f:
        prog = json.loads(f['__metadata__'].item())['progress']
    data = json.loads((root/directory/'manifest.json').read_text(encoding='utf8'))
    identity = {k:data[k] for k in ['format','vocab_size','eos_id','total_tokens']}
    identity['shards'] = [{k:s[k] for k in ['index','num_tokens','raw_sha256']} for s in data['shards']]
    identity.update(seq_len=prog['data_options']['sequence_buckets'][0],batch_size=prog['batch_size'],
                    packed_attention=prog['data_options']['packed_attention'])
    value = hashlib.sha256(json.dumps(identity,sort_keys=True).encode('utf8')).hexdigest()
    assert value == prog['data_options']['xz_fingerprint']
    i,j = prog['xz_cursor']
    offset = sum(s['num_tokens'] for s in identity['shards'][:i]) + j
    return dict(steps=prog['steps'],windows=prog['dataset_size'],epoch=prog['epoch'],processed=prog['processed_tokens'],
                cursor_offset=offset,manifest_tokens=data['total_tokens'],matched_fingerprint=value)

def problem_scan(stage, limit):
    # Keep problem text byte for byte, ignoring the analysis and final answer.
    t = pl.col('text')
    pre = t.str.split_exact('\n\n### Analysis\n', 1).struct.field('field_0')
    q = pre.str.split_exact('\n\n### Solution\n', 1).struct.field('field_0')
    solution = t.str.split_exact('\n\n### Solution\n', 1).struct.field('field_1').str.strip_chars()
    ticks = chr(96) * 3
    code = solution.str.strip_prefix(ticks + 'python\n').str.strip_suffix('\n' + ticks).str.strip_chars()
    selected = (pl.scan_parquet(paths[stage]).with_row_index('idx')
        .filter(pl.col('component_id').is_in(components[stage]))
        .select((pl.col('idx') < limit).alias('prefix'), pl.col('token_count').alias('tokens'),
                pl.col('component_id').str.contains(':ocr').alias('ocr'),
                pl.concat_str([q, pl.lit('\n')]).alias('prompt'),
                ((q != t) & q.str.starts_with('### Problem\n') & (q.str.len_bytes() > 13)).alias('valid'),
                code.hash(seed=731).alias('solution_hash'), code.str.len_bytes().alias('bytes'),
                t.str.contains('### Analysis\n', literal=True).alias('analysis'),
                q.str.contains('<image>', literal=True).alias('image'),
                t.str.contains('### Unit Tests\n', literal=True).alias('unit_tests'),
                t.str.contains('from solution import ', literal=True).alias('import_solution'),
                q.str.contains(r'(?m)^[ \t]*(?:pass|\.\.\.)[ \t]*(?:\n|$)').alias('stub_in_prompt'))
        .collect(engine='streaming'))
    assert selected['valid'].all()
    print(stage, len(selected), round(perf_counter()-start, 1), flush=True)
    return selected

def totals(d):
    return dict(rows=len(d), tokens=d['tokens'].sum(), unique=d['prompt'].n_unique())

def stats(d):
    g = d.group_by('prompt').agg(pl.len().alias('copies'),pl.col('tokens').sum())
    return dict(**totals(d), median_copies=g['copies'].median(), max_copies=g['copies'].max(),
                tokens_at_least_10=g.filter(pl.col('copies')>=10)['tokens'].sum(),
                analysis_rows=d['analysis'].sum(), analysis_row_tokens=d.filter(pl.col('analysis'))['tokens'].sum(),
                image_rows=d['image'].sum(), unit_test_rows=d['unit_tests'].sum(),
                import_solution_rows=d['import_solution'].sum(), stub_prompt_rows=d['stub_in_prompt'].sum())

def trace_signals(limit):
    # Mirror the literal gates in has_py_exec_or_test_signal without executing code.
    asrt = ['assert ', 'assert(']
    rest = ['def test_', 'unittest', 'pytest', '>>> ', 'assertEqual(', 'assertTrue(', 'assertRaises(',
            '# Output:', '# Expected:', 'Traceback (most recent']
    t = pl.col('text')
    f = (pl.scan_parquet(paths['cpt']).with_row_index('idx')
         .filter(pl.col('component_id').is_in(['cpt:exec:py_trace_and_unittest','cpt:anchor:ultradata_l3_py']))
         .select('component_id', 'token_count', (pl.col('idx') < limit).alias('prefix'),
                 t.str.contains_any(asrt).alias('has_assert'), t.str.contains_any(rest).alias('has_other'),
                 t.str.contains('The core algorithm',literal=True).alias('core_algorithm'))
         .collect(engine='streaming'))
    def aggregate(d):
        return d.group_by('component_id').agg(
            pl.len().alias('rows'), pl.col('token_count').sum().alias('tokens'),
            pl.col('has_assert').sum(), pl.col('has_other').sum(),
            (pl.col('has_assert') & ~pl.col('has_other')).sum().alias('only_assert_signal'),
            pl.col('token_count').filter(pl.col('has_assert') & ~pl.col('has_other')).sum().alias('only_assert_tokens'),
            pl.col('core_algorithm').sum()).sort('component_id').to_dicts()
    return dict(full=aggregate(f), prefix=aggregate(f.filter('prefix')))

def main():
    cp = checkpoint('pretrain_v3_cpt_algo_3b_step147000','cpt_v3_algo_3.0b_xz')
    s2 = checkpoint('pretrain_v3_wsd_decay_16k_v2_step732376','pretrain_v3_wsd_decay_16k_v2_xz')
    cumulative = pl.scan_parquet(paths['cpt']).select('token_count').collect(engine='streaming')['token_count'].cum_sum()
    assert cumulative[-1] == cp['manifest_tokens']
    # Sequential XZ stream uses one token of overlap between successive windows.
    limit = cumulative.search_sorted(cp['cursor_offset']+1, side='right')
    result = dict(cpt=cp, stage2=s2, complete_rows_to_cursor=limit, complete_tokens_to_cursor=cumulative[limit-1])
    cpt = problem_scan('cpt',limit)
    stage2 = problem_scan('s2',0)
    result['stage2_ocr'] = stats(stage2)
    result['ocr'] = {}
    result['kodcode'] = {}
    prompts = stage2.select('prompt').unique()
    keys = ['prompt','solution_hash','bytes']
    solutions = stage2.select(keys).drop_nulls().unique()
    for name, part in [('full',cpt), ('prefix',cpt.filter('prefix'))]:
        x = part.filter('ocr')
        result['kodcode'][name] = stats(part.filter(~pl.col('ocr')))
        result['ocr'][name] = dict(**stats(x),
            match_s2=totals(x.join(prompts,on='prompt',how='semi')),
            unseen_in_s2_ocr=totals(x.join(prompts,on='prompt',how='anti')),
            same_solution_hash_and_prompt=totals(x.join(solutions,on=keys,how='semi')))
    result['trace_signals'] = trace_signals(limit)
    (out/'problem_overlap.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('elapsed',round(perf_counter()-start,1),flush=True)

if __name__ == '__main__':
    main()

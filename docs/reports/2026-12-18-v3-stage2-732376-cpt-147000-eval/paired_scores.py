"""Compare saved deterministic V3 evaluation results by task ID, without running models or generated code."""
import json
from pathlib import Path
import re
from math import comb

EVAL = Path(__file__).resolve().parent.parent
NAMES = ['v3_stage2_step732376', 'v3_cpt_algo_3b_step147000']

def tasks(path, size):
    rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
    by_id = {r['task_id']: r for r in rows}
    assert len(by_id) == len(rows) == size
    return by_id

def paired(left, right):
    assert left.keys() == right.keys()
    gained = sum(right[k] and not left[k] for k in left)
    lost = sum(left[k] and not right[k] for k in left)
    n = gained + lost
    # Two-sided exact sign test on discordant pairs, exploratory.
    p = min(1, 2 * sum(comb(n, i) for i in range(min(gained,lost)+1)) / 2**n)
    return dict(n=len(left), first=sum(left.values()), second=sum(right.values()),
                gained=gained, lost=lost, exact_p=round(p, 7))

def stub(text):
    body = re.split(r'\r?\n(?=[^\s])', text)[0]
    return all(s.strip() in ('pass','...') for s in body.splitlines()
               if s.strip() and not s.strip().startswith('#'))

def benchmark(name, suffix):
    base = EVAL / (name + '_mbpp' + suffix)
    raw = tasks(base/'mbpp_base_samples.jsonl', 378)
    grades = tasks(base/'mbpp_base_results.jsonl', 378)
    human = tasks(EVAL/(name+'_humaneval_base'+suffix+'.jsonl_results.jsonl'), 164)
    info = json.loads((EVAL/(name+'_benchmark_summary'+suffix+'.json')).read_text(encoding='utf8'))
    b = info['benchmarks']
    scores = {'HumanEval': {k:r['passed'] for k,r in human.items()}}
    for metric in ['base','plus']:
        scores['MBPP_'+metric] = {k:r[metric]=='passed' for k,r in grades.items()}
        assert sum(scores['MBPP_'+metric].values()) == b['mbpp_plus_base_greedy']['mbpp_'+metric+'_passed']
    assert sum(scores['HumanEval'].values()) == round(b['humaneval_base_greedy']['metrics']['pass@1']*164)
    gsm = b['gsm8k_4shot_300']
    return dict(scores=scores, human=human, mbpp=raw, sha=info['checkpoint_pth_sha256'],
                gsm=dict(correct=gsm['correct'], formatted=round(gsm['format_rate']*gsm['n']), n=gsm['n']))

def main():
    data = {n:[benchmark(n,s) for s in ['', '_fixed']] for n in NAMES}
    result = {}
    for i, label in enumerate(['original','revised']):
        a, b = [data[n][i] for n in NAMES]
        result[label] = {key:paired(a['scores'][key],b['scores'][key]) for key in a['scores']}
        result[label]['gsm8k'] = [a['gsm'],b['gsm']]
    for name, (a,b) in data.items():
        assert a['sha']==b['sha']
        for key in ['human','mbpp']:
            assert {k:r['raw_response'] for k,r in a[key].items()} == {k:r['raw_response'] for k,r in b[key].items()}
        rows = list(b['human'].values())
        result[name] = dict(identical_raw_across_graders=True,
            human_regrade=paired(a['scores']['HumanEval'],b['scores']['HumanEval']),
            human_stub=sum(stub(r['raw_response']) for r in rows),
            human_stub_passed_revised=sum(stub(r['raw_response']) and r['passed'] for r in rows),
            human_unit_tests=sum('### Unit Tests' in r['raw_response'] for r in rows),
            human_imports=sum('from solution import' in r['raw_response'] for r in rows),
            human_limit=sum(r['reached_token_limit'] for r in rows),
            mbpp_core_algorithm=sum('The core algorithm' in r['raw_response'] for r in b['mbpp'].values()))
    g = tasks(EVAL/(NAMES[1]+'_gsm8k_4shot_300_dump.jsonl'),300)
    assert sum(r['ok'] for r in g.values())==result['original']['gsm8k'][1]['correct']
    result['cpt_gsm8k_hash'] = dict(
        pred_1_or_10=sum(r['pred'] in ('1','10') for r in g.values()),
        gold_1_or_10=sum(r['gold'] in ('1','10') for r in g.values()),
        wrong_with_gold_before_marker=sum(not r['ok'] and r['right_before_hash'] for r in g.values()))
    print(json.dumps(result,indent=2))
    Path(__file__).with_name('paired_scores.json').write_text(json.dumps(result,indent=2)+'\n', encoding='utf8')

if __name__ == '__main__':
    main()

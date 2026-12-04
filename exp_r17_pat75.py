"""Post hoc (plan r17, item 1): deterministic runs with the published learning-rate patience of 75."""
import inspect, json, os, sys
import experiment as E
src = inspect.getsource(E.train).replace('since_lr >= 250', 'since_lr >= 75')
assert 'since_lr >= 75' in src
ns = dict(E.__dict__); exec(src, ns); train = ns['train']
part, nparts = int(sys.argv[1]), int(sys.argv[2])
os.makedirs('runs_pat75', exist_ok=True)
Y = E.deterministic()
jobs = [(k, m, s) for k in ('EXT', 'INT') for m in ('Q', 'Q0', 'TR', 'D') for s in range(10)]
for i, (k, m, s) in enumerate(jobs):
    if i % nparts != part: continue
    fn = f'runs_pat75/det_0_{k}_{m}_{s}.json'
    if os.path.exists(fn): continue
    r = train(m, Y, k, s); r.update(dataset='det', path=0)
    json.dump(r, open(fn, 'w')); print(fn, round(r['test_macro_nrmse'], 4), flush=True)

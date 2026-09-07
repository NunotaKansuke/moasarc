"""Reconcile every recorded tree step against saved NUTS transitions."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('--reference',type=Path)
a=p.parse_args()
rows=[json.loads(s) for s in (a.trace/'leapfrog.jsonl').read_text().splitlines()]
samples=np.load(a.trace/'samples.npz')
groups=[list(g) for _,g in itertools.groupby(rows,key=lambda r:r['initial_energy'])]
assert len(groups)==384,len(groups)
result=dict(steps=len(rows),transitions=len(groups),production=[],warmup=[],all_production_steps_finite=True)
for c in range(2):
    production=groups[c*192+96:(c+1)*192]
    np.testing.assert_array_equal([len(g) for g in production],samples['num_steps'][c])
    np.testing.assert_array_equal([any(r['divergent'] for r in g) for g in production],samples['diverging'][c])
for i,g in enumerate(groups):
    bad=[r for r in g if r['divergent']]
    warmup=i%192<96
    finite=all(np.isfinite(r['after'][2]) and np.isfinite(r['after'][3]).all() and np.isfinite(r['energy']) for r in g)
    if not warmup:result['all_production_steps_finite'] &= bool(finite)
    if bad:
        result['warmup' if warmup else 'production'].append(dict(chain=i//192,
            transition=i%192,sample=None if warmup else i%192-96,
            steps=[r['index'] for r in bad],z=[r['after'][0] for r in bad],finite=bool(finite)))
if a.reference:
    reference=np.load(a.reference)
    assert set(reference.files)==set(samples.files)
    result['bitwise_reference']={k:bool(np.array_equal(samples[k],reference[k],equal_nan=True)) for k in samples.files}
    assert all(result['bitwise_reference'].values())
print(json.dumps(result,indent=2))

"""Benchmark for ShardMind's fragment assembly ("Zusammensetzen").

Runs the real code from py/analysis.py outside the browser (the browser-only
modules js and pyodide are replaced by small stubs) on synthetic broken
vessels whose solution is known.

    pip install numpy opencv-python-headless scipy scikit-learn pillow
    python tests/assembly/benchmark.py          # 16 held-out cases (~2 min)
    python tests/assembly/benchmark.py --e2e    # also photo -> detection -> assembly

A fragment counts as correctly placed if its pose relative to the rest of its
group is within (6 + 2 * edge wear) px RMS of the true pose.
"""
import sys, types, json, time, argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth as S  # noqa: E402


def load_app_python():
    class _Any:
        def __getattr__(self, k): return _Any()
        def __call__(self, *a, **k): return None
        def __bool__(self): return False
    js = types.ModuleType('js'); js.document = _Any(); js.window = _Any(); js.Object = _Any()
    ffi = types.ModuleType('pyodide.ffi'); ffi.to_js = lambda x, **k: x; ffi.create_proxy = lambda f: f
    pyodide = types.ModuleType('pyodide'); pyodide.ffi = ffi
    sys.modules.update({'js': js, 'pyodide': pyodide, 'pyodide.ffi': ffi})
    ns = {}
    src = (HERE.parent.parent / 'py' / 'analysis.py').read_text()
    exec(compile(src, 'analysis.py', 'exec'), ns)
    return ns


def held_out_cases():
    # Seeds 200-215; the score weights were fitted on seeds 100-109.
    rng = np.random.default_rng(7)
    cfgs = []
    for k in range(16):
        n = int(rng.choice([6, 8, 10, 12]))
        deco = bool(k % 2)
        wear = int(rng.choice([0, 1, 2, 3]))
        rough = float(rng.choice([6.0, 10.0, 14.0]))
        objs = 2 if k in (5, 11) else 1
        if objs == 2:
            n = 6
        cfgs.append(dict(seed=200 + k, n_frag=n, decorated=deco, erosion=wear, n_objects=objs, roughness=rough))
    return cfgs


def evaluate_case(ns, cfg):
    apply = ns['_apply']
    case = S.make_case(**cfg)
    frs, scale = ns['prepare_all']([(f['img'], f['mask'], f['origin']) for f in case['frags']])
    gt = [np.diag([scale, scale, 1.0]) @ g for g in case['gt_pose']]
    tol = (6.0 + 2.0 * cfg['erosion']) * scale

    def err(T_est, a, b):
        T_gt = gt[a] @ np.linalg.inv(gt[b])
        d = apply(T_est, frs[b]['pts']) - apply(T_gt, frs[b]['pts'])
        return float(np.sqrt((d ** 2).sum(1).mean()))

    t0 = time.time()
    res = ns['assemble'](frs)
    seconds = time.time() - t0
    joins_ok = sum(err(np.linalg.inv(res['poses'][i]) @ res['poses'][j], i, j) < tol for i, j, _ in res['joins'])
    placed_ok = 0
    for g in res['groups']:
        if len(g) < 2:
            continue
        placed_ok += max(1 + sum(err(np.linalg.inv(res['poses'][a]) @ res['poses'][m], a, m) < tol for m in g if m != a) for a in g)
    return dict(cfg, fragments=len(frs), placed_correct=placed_ok, joins=len(res['joins']), joins_correct=joins_ok,
                seconds=round(seconds, 1))


def end_to_end(ns, cfg):
    """Photo -> ShardMind's segmentation -> assembly; checks joins against true neighbours."""
    case = S.make_case(**cfg)
    pieces = ns['segment_fragments'](case['photo'].copy(), 150, 'Test', 'light_bg', 0.5)
    gt_of = {}
    for p in pieces:
        cx, cy = p['centroid']
        for k, f in enumerate(case['frags']):
            ox, oy = f['origin']; h, w = f['mask'].shape
            if 0 <= cx - ox < w and 0 <= cy - oy < h and f['mask'][int(cy - oy), int(cx - ox)] > 0:
                gt_of[p['id']] = k
    res = ns['assemble_pieces'](pieces)
    joins = [j for g in res['groups'] for j in g['joins']]
    true_nb = sum(1 for j in joins if gt_of.get(j['a']) is not None and gt_of.get(j['b']) is not None
                  and (min(gt_of[j['a']], gt_of[j['b']]), max(gt_of[j['a']], gt_of[j['b']])) in case['adjacency'])
    return dict(seed=cfg['seed'], fragments=len(case['frags']), detected=len(pieces),
                groups=[len(g['members']) for g in res['groups']], joins=len(joins), joins_true_neighbours=true_nb,
                seconds=res['seconds'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--e2e', action='store_true', help='also run photo -> detection -> assembly')
    args = ap.parse_args()
    ns = load_app_python()
    rows = []
    for cfg in held_out_cases():
        r = evaluate_case(ns, cfg)
        rows.append(r)
        print(json.dumps(r), flush=True)
    N = sum(r['fragments'] for r in rows); P = sum(r['placed_correct'] for r in rows)
    J = sum(r['joins'] for r in rows); Jc = sum(r['joins_correct'] for r in rows)
    print(f'\n{len(rows)} cases, {N} fragments: {P} placed correctly ({P / N:.0%}), '
          f'{Jc} of {J} joins correct ({Jc / max(J, 1):.0%}), mean {np.mean([r["seconds"] for r in rows]):.1f} s per case')
    if args.e2e:
        print('\nEnd to end (photo -> detection -> assembly):')
        for cfg in [dict(seed=300, n_frag=8, decorated=True, erosion=1, roughness=10.0),
                    dict(seed=301, n_frag=10, decorated=False, erosion=2, roughness=8.0),
                    dict(seed=302, n_frag=6, decorated=True, erosion=1, n_objects=2, roughness=10.0),
                    dict(seed=303, n_frag=12, decorated=True, erosion=2, roughness=12.0)]:
            print(json.dumps(end_to_end(ns, cfg)), flush=True)

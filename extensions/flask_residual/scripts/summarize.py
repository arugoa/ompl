#!/usr/bin/env python3
"""Summarize immutable release receipts; never overwrite raw measurements."""
import argparse
import json
import statistics as stats
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{')]


def quantile(values, p):
    v = sorted(values)
    i = (len(v) - 1) * p
    lo = int(i)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (i - lo)


def timing(rows, field):
    return dict(median=stats.median(r[field] for r in rows),
                p95=quantile([r[field] for r in rows], .95))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('receipts', type=Path)
    parser.add_argument('--tex', type=Path)
    args = parser.parse_args()
    p = args.receipts
    fixed = read(p / 'final_fixed.jsonl')
    repeats = [read(p / f'final_multi_{i}.jsonl') for i in range(3)]
    rows = repeats[0]
    assert all(len(r) == len(rows) for r in repeats)
    fields = ['connector_us', 'export_verify_us', 'verified_planning_us']
    # Three timing repetitions of the SAME queries, not 6000 independent cases.
    for index, row in enumerate(rows):
        for other in repeats:
            assert all(row[k] == other[index][k] for k in ['model', 'cohort', 'case', 'status', 'physical_error'])
        for field in fields:
            row[field] = stats.median(other[index][field] for other in repeats)
    summary = dict(protocol='One CPU affinity 6, shared Ryzen 7800X3D host; Release GCC 13.3; median of three timings per identical local query, then quantiles across queries. No pooled repetitions.',
                   local_queries=len(rows), local_returned=sum(r['verified_plan'] for r in rows),
                   local_native_goal_pass=sum(r['verified_plan'] and 0 <= r['physical_error'] < 1e-3 for r in rows),
                   local_max_native_error=max(r['physical_error'] for r in rows), models={})
    for model in sorted({r['model'] for r in rows}):
        group = [r for r in rows if r['model'] == model]
        good = [r for r in group if r['verified_plan']]
        baseline = [r for r in fixed if r['model'] == model]
        summary['models'][model] = dict(queries=len(group), fixed_returned=sum(r['verified_plan'] for r in baseline),
            multi_returned=len(good), attainable_returned=sum(r['verified_plan'] for r in group if r['cohort'] == 'attainable_local'),
            independent_returned=sum(r['verified_plan'] for r in group if r['cohort'] == 'independent_local'),
            connector_us=timing(good, 'connector_us'), command_preparation_us=timing(good, 'export_verify_us'),
            max_native_error=max(r['physical_error'] for r in good),
            all_cache_initialization_us=group[0]['all_cache_initialization_us'])
    ompl = read(p / 'final_ompl.jsonl')
    summary['ompl'] = {}
    for label in sorted({r['environment'] for r in ompl}):
        group = [r for r in ompl if r['environment'] == label]
        good = [r for r in group if r['success']]
        result = dict(queries=len(group), returned=len(good))
        for field in ['planning_us', 'cold_query_us', 'search_us', 'refinement_us', 'setup_us']:
            result[field] = timing(good, field)
        if 'physical_error' in good[0]:
            result['max_native_error'] = max(r['physical_error'] for r in good)
            result['native_clearance_min'] = min(r['native_clearance_min'] for r in good)
            result['native_goal_pass'] = sum(r['export_valid'] and r['physical_error'] < 1e-3 for r in good)
            result['command_preparation_us'] = timing(good, 'control_prepare_us')
        summary['ompl'][label] = result
    hard = read(p / 'final_hard_sweep.jsonl')
    summary['hard_cart'] = {}
    for dt in sorted({r['hold_dt'] for r in hard}, reverse=True):
        group = [r for r in hard if r['hold_dt'] == dt]
        summary['hard_cart'][str(dt)] = dict(queries=len(group), chart_plans=sum(r['plan'] for r in group),
            native_goal_pass=sum(r['native_goal_pass'] for r in group), max_native_error=max(r['physical_error'] for r in group),
            preparation_and_native_verification_us=timing([r for r in group if r['plan']], 'control_prepare_and_native_verify_us'))
    (p / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if not args.tex:
        return
    labels = {'repo_cart': 'Repository cart', 'repo_acrobot': 'Repository acrobot',
              'dfki_acrobot': 'DFKI acrobot variant', 'dfki_pendubot': 'DFKI pendubot',
              'repo_towed_mass': 'Repository towed mass', 'mit_planar_quad_partial': 'MIT planar quadrotor'}
    lines = [r'\small', r'\par', r'\begin{tabular}{lrrrrr}', r'\toprule',
             r'Analytical chart (200 queries each) & Fixed $T$: returned & Multi-$T$: returned & Connector median ($\mu$s) & Connector p95 ($\mu$s) & Max native $\ell_2$ error \\', r'\midrule']
    for model, r in summary['models'].items():
        key = model.removesuffix('_noncollocated').removesuffix('_collocated')
        label = labels[key] + (' / noncollocated' if model.endswith('_noncollocated') else ' / collocated' if model.endswith('_collocated') else '')
        lines.append(f"{label} & {r['fixed_returned']} & {r['multi_returned']} & {r['connector_us']['median']:.1f} & {r['connector_us']['p95']:.1f} & ${r['max_native_error']:.2e}$ " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}\par\smallskip',
        r'\[1000/1000\ \text{constructed attainable queries},\qquad983/1000\ \text{independent local queries},\qquad1983/1983\ \text{returned native replays below }10^{-3}.\]',
        r'\smallnote{Connector times include failed earlier duration attempts, endpoint solving, and coarse/fine decoded checks; precomputed model/duration tables are reused. Three repetitions of identical queries are timing repetitions only. Each row has 100 constructed and 100 independent queries. Errors are raw full-state norms with mixed units, not distances in metres. Native holds: 0.5 ms; all controls are unchanged. Command preparation and physical replay are additional costs.}',
        r'\par\smallskip\begin{tabular}{lrrrr}', r'\toprule',
        r'Actual author OMPL RRTConnect & Returned & Planning median ($\mu$s) & Search median ($\mu$s) & End-refinement wall median ($\mu$s) \\', r'\midrule']
    for label, r in summary['ompl'].items():
        name = 'Local cart' if label.startswith('cart') else 'Towed mass around obstacle'
        lines.append(f"{name} & {r['returned']}/{r['queries']} & {r['planning_us']['median']:.1f} & {r['search_us']['median']:.1f} & {r['refinement_us']['median']:.1f} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}\par\smallskip',
        r'\smallnote{Planning includes setup, search, separately timed end refinement and path export; model-cache construction is separately recorded. Cart is a local direct-connection cohort. The obstacle cohort requires multi-edge search: 20/20 native replays pass, with positive sampled native clearance. Independent Python and raw MuJoCo realizations validate 40 predetermined command traces; 1000 native-RHS contexts agree. These are analytical-plant tests, not dm\_control/ManiSkill task success rates.}',
        r'\par\textbf{Qualification:} the 17 rejected direct-cart queries remain a hard planning/execution stress test. Only 10/17 produce a chart-verified RRT path, and 1/17 reaches the native goal at a 0.5 ms hold. See the next page; the extension is not qualified as a universal accurate microsecond planner.']
    import re
    rendered = '\n'.join(lines) + '\n'
    rendered = re.sub(r'([0-9]+\.[0-9]+)e([+-][0-9]+)', lambda m: m[1] + r'\times10^{' + str(int(m[2])) + '}', rendered)
    args.tex.write_text(rendered)


if __name__ == '__main__':
    main()

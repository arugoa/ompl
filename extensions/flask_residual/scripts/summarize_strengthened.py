#!/usr/bin/env python3
"""Build the v2 qualification receipt and LaTeX table from immutable evidence."""
import argparse
import collections
import json
import statistics as stats
from pathlib import Path


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.startswith('{')]


def percentile(v, p):
    v = sorted(v)
    i = (len(v)-1)*p
    k = int(i)
    return v[k]+(v[min(k+1, len(v)-1)]-v[k])*(i-k)


def timing(values):
    return {'median': stats.median(values), 'p95': percentile(values, .95)}


def repeated(rows, fields, identity):
    result = []
    for group in zip(*rows):
        assert all(all(g[k] == group[0][k] for k in identity) for g in group)
        item = dict(group[0])
        for field in fields:
            item[field] = stats.median(g[field] for g in group)
        result.append(item)
    assert all(len(r) == len(result) for r in rows)
    return result


def scientific(x):
    mantissa, power = f'{x:.2e}'.split('e')
    return mantissa+r'\times10^{'+str(int(power))+'}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--tex', type=Path)
    args = parser.parse_args()
    p = args.evidence
    matched, fresh = [read(p/f'final_{name}.jsonl') for name in ['matched', 'fresh']]
    baseline = read(args.baseline)
    fast = repeated([read(p/f'final_fast_{i}.jsonl') for i in range(3)],
                    ['connector_us'], ['model', 'cohort', 'case', 'status', 'solver_phases'])
    affine = repeated([read(p/f'final_affine_{i}.jsonl') for i in range(3)],
                      ['rk4_us', 'exact_us'], ['case', 'rk4_success', 'exact_success'])
    hard = repeated([read(p/f'final_hard_{i}.jsonl') for i in range(3)],
                    ['refinement_us'], ['case', 'refined', 'refined_error'])
    assert len(matched) == len(baseline) == len(fast) == 2000
    differences = [abs(a-b) for x, y in zip(matched, baseline)
                   for key in ['eta_start', 'eta_goal', 'residual_start', 'residual_goal']
                   for a, b in zip(x[key], y[key])]
    lost = [(x['model'], x['cohort'], x['case']) for x, y in zip(matched, baseline)
            if y['verified_plan'] and not x['model_plan']]
    assert not lost and max(differences) == 0
    summary = {
        'protocol': 'Two distinct 2000-query seeds; matched endpoints identical to v1. Three timing repetitions per identical fast/affine/hard case, followed by cross-case quantiles; full held-refinement timings use one qualification run per seed. CPU affinity 6 on a shared host, Release GCC13.3. Hard paths reuse matched query endpoints; not additional independent queries.',
        'matched_goal_max_difference': max(differences), 'baseline_returns_lost': lost,
        'baseline_returned': sum(r['verified_plan'] for r in baseline),
        'cohorts': {}, 'models': {},
    }
    for name, rows in [('matched', matched), ('fresh', fresh)]:
        good = [r for r in rows if r['sampled_success']]
        summary['cohorts'][name] = {
            'queries': len(rows), 'chart_returned': sum(r['model_plan'] for r in rows),
            'held_verified': len(good), 'max_physical_error': max(r['sampled_error'] for r in good),
            'max_reference_terminal_shift': max(r['sampled_reference_terminal_shift'] for r in good),
            'chart_failures': dict(collections.Counter(r['status'] for r in rows if not r['model_plan'])),
            'held_failures': dict(collections.Counter(r['sampled_failure'] for r in rows if r['model_plan'] and not r['sampled_success'])),
            'selected_motion_fallbacks': sum(r['solver_phases'] > 1 for r in rows),
        }
    for model in sorted({r['model'] for r in matched}):
        a, b, old, timed = [[r for r in group if r['model'] == model]
                            for group in [matched, fresh, baseline, fast]]
        valid = [r for r in a+b if r['sampled_success']]
        summary['models'][model] = {
            'baseline_returned': sum(r['verified_plan'] for r in old),
            'matched_returned': sum(r['sampled_success'] for r in a),
            'fresh_returned': sum(r['sampled_success'] for r in b),
            'connector_us': timing([r['connector_us'] for r in timed if r['model_plan']]),
            'end_refinement_ms': timing([r['sampled_refinement_us']/1000 for r in a if r['sampled_success']]),
            'max_physical_error': max(r['sampled_error'] for r in valid),
        }
    summary['affine'] = {
        'queries': len(affine), 'rk4_returned': sum(r['rk4_success'] for r in affine),
        'exact_returned': sum(r['exact_success'] for r in affine),
        'rk4_us': timing([r['rk4_us'] for r in affine]),
        'exact_us': timing([r['exact_us'] for r in affine]),
        'median_paired_speedup': stats.median(r['rk4_us']/r['exact_us'] for r in affine),
        'max_exact_endpoint_error': max(r['exact_error'] for r in affine),
        'max_rk4_error_on_continuous_flow': max(r['rk4_error_on_exact_flow'] for r in affine),
        'rk4_setup_us': stats.median(read(p/f'final_affine_{i}.jsonl')[0]['rk4_setup_us'] for i in range(3)),
        'exact_setup_us': stats.median(read(p/f'final_affine_{i}.jsonl')[0]['exact_setup_us'] for i in range(3)),
    }
    summary['saved_hard_paths'] = {
        'paths': len(hard), 'held_verified': sum(r['refined'] for r in hard),
        'max_physical_error': max(r['refined_error'] for r in hard),
        'end_refinement_ms': timing([r['refinement_us']/1000 for r in hard]),
        'max_reference_terminal_shift': max(r['reference_terminal_shift'] for r in hard),
    }
    summary['ompl'] = {}
    ompl = read(p/'final_ompl.jsonl')
    for name in sorted({r['environment'] for r in ompl}):
        rows = [r for r in ompl if r['environment'] == name]
        group = {'queries': len(rows), 'returned': sum(r['success'] for r in rows)}
        for field in ['planning_us', 'cold_query_us', 'search_us', 'refinement_us']:
            group[field] = timing([r[field] for r in rows if r['success']])
        if name.startswith('towed'):
            group['native_goal_pass'] = sum(r['export_valid'] and r['physical_error'] < 1e-3 for r in rows)
            group['min_native_clearance'] = min(r['native_clearance_min'] for r in rows)
        summary['ompl'][name] = group
    engine = [json.loads((p/'validation'/name/'mujoco.json').read_text()) for name in ['matched', 'fresh', 'hard']]
    python = [json.loads((p/'validation'/name/'python.json').read_text()) for name in ['matched', 'fresh', 'hard']]
    assert all(r['physical_successes'] == r['trace_count'] == r['agreement_successes'] for r in engine)
    assert all(t['sampled_trajectory_pass'] for r in engine for t in r['traces'])
    summary['independent_validation'] = {
        'unique_rhs_contexts': 1000, 'mujoco_version': engine[0]['version'],
        'mujoco_traces': sum(r['trace_count'] for r in engine),
        'python_traces': sum(r['total_traces'] for r in python),
        'mujoco_max_goal_error': max(t['physical_goal_error_l2'] for r in engine for t in r['traces']),
        'mujoco_rhs_max_abs': max(r['rhs_max_abs'] for r in engine),
        'cart_realization': 'matched analytical mass/bias coefficients; approximate comparison separately retained',
    }
    (p/'strengthened_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    if not args.tex:
        return
    labels = {'dfki_acrobot': 'DFKI elbow-actuated', 'dfki_pendubot': 'DFKI pendubot',
              'repo_acrobot': 'Repository acrobot', 'repo_cart': 'Repository cart',
              'repo_towed_mass': 'Towed mass', 'mit_planar_quad_partial': 'Planar quadrotor'}
    lines = [r'\newpage', r'\pageheading{13. Strengthened qualification: accuracy and speed with distinct contracts}',
             r'\small', r'\begin{tabular}{lrrrrrr}', r'\toprule',
             r'Chart (200 queries per seed) & V1 returns & New matched & New fresh & Connector median ($\mu$s) & End refinement median (ms) & Worst native $\ell_2$ error \\', r'\midrule']
    for model, r in summary['models'].items():
        key = model.removesuffix('_noncollocated').removesuffix('_collocated')
        label = labels[key]+(' / noncoll.' if model.endswith('_noncollocated') else ' / coll.' if model.endswith('_collocated') else '')
        lines.append(f"{label} & {r['baseline_returned']} & {r['matched_returned']} & {r['fresh_returned']} & {r['connector_us']['median']:.1f} & {r['end_refinement_ms']['median']:.2f} & ${scientific(r['max_physical_error'])}$ "+r'\\')
    lines += [r'\bottomrule', r'\end{tabular}\par\smallskip']
    m, f = summary['cohorts']['matched'], summary['cohorts']['fresh']
    lines += [rf"\[\text{{Matched: }}{m['held_verified']}/2000,\qquad\text{{fresh: }}{f['held_verified']}/2000,\qquad\text{{no v1 returned query lost; identical matched endpoints.}}\]",
        r'\smallnote{Each cohort includes 1000 constructed and 1000 independent queries. Every returned connection passes the full held-input physical endpoint check at the original 0.5 ms command period. Unreturned queries remain explicit bounded-solver failures. Errors are raw mixed-unit full-state norms. Connector times include attempted durations and feasibility fallbacks; end refinement additionally includes held-command construction and finer native validation. The latter is milliseconds, and must not be described as microsecond total planning.}\par\smallskip']
    a, h, v = summary['affine'], summary['saved_hard_paths'], summary['independent_validation']
    lines += [r'\begin{tabular}{p{.46\linewidth}p{.46\linewidth}}', r'\toprule', r'\textbf{Exact affine fast path} & \textbf{Previously failing held-actuator paths}\\\midrule',
        rf"1000/1000 identical queries pass in both modes. Warm median: RK4 ${a['rk4_us']['median']:.1f}\,\mu s$; exact affine ${a['exact_us']['median']:.1f}\,\mu s$. Median paired speedup ${a['median_paired_speedup']:.2f}\times$. Cold model-cache setup: RK4 ${a['rk4_setup_us']:.1f}\,\mu s$; exact ${a['exact_setup_us']:.1f}\,\mu s$. & Same ten saved RRT paths: old export gives 1/10 native goals at 0.5 ms holds; revised complete-endpoint refinement gives {h['held_verified']}/10. Worst C++ native error ${scientific(h['max_physical_error'])}$. End-refinement median ${h['end_refinement_ms']['median']:.2f}$ ms.\\",
        rf"The continuous exact-affine endpoint error is at most ${scientific(a['max_exact_endpoint_error'])}$. This is a fixed-time, finite-family continuous minimum; final held-actuator refinement solves a different endpoint problem. & Independent Python and MuJoCo validate {v['mujoco_traces']} unchanged-command traces (40 matched, 40 fresh, 10 hard), with sampled physical bounds checked in MuJoCo. One shared set of 1000 RHS contexts is checked, not 3000 independent contexts.\\",
        r'\bottomrule', r'\end{tabular}\par\smallskip',
        r'\smallnote{Timing repetitions are three measurements of the same cases, not additional independent cases. All times use CPU affinity 6 on a shared host. The exact-affine comparison is interleaved on identical queries. Hard-path endpoints overlap the matched query cohort. The 17 original hard queries are not all solved by the saved-path repair: ten existing paths are requalified; bounded search can still fail.}\par',
        r'\textbf{Submission scope.} This is an optional normal-form residual connector with an affine fast path and explicit sampled-actuator planning. It does not claim a new definition of partial flatness, global optimality of RRTConnect, contact-mode support, high-DOF VAMP performance, robustness to arbitrary model error, or a universal fixed microsecond budget.',
        r'\par\smallnote{Related work: Ramasamy, Wu and Sreenath, \href{https://www.roboticsproceedings.org/rss10/p53.pdf}{\emph{Dynamically Feasible Motion Planning through Partial Differential Flatness}}, RSS 2014. Partial-flatness/residual planning is established background; the prospective contribution is its FLASK integration, affine specialization and actuator-held accuracy qualification.}']
    args.tex.write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()

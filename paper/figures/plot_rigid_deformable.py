#!/usr/bin/env python3
"""Rebuild the rigid-body recall figure from the recorded raw counts.

Run from any directory: python paper/figures/plot_rigid_deformable.py
Requires matplotlib. No benchmark, oracle, or backend is rerun or modified.
"""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'bench/rigid_deformable/results'
OUT = Path(__file__).resolve().parent
METRICS = ('global_vt_crit', 'cross_vt_crit', 'global_ee_crit', 'cross_ee_crit')


def load_verified_counts():
    summary_path = RESULTS / 'rtx3080ti-laptop.json'
    raw_path = RESULTS / 'rtx3080ti-laptop-quality.csv.gz'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    with gzip.open(raw_path, 'rt', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != summary['provenance']['quality_rows']:
        raise ValueError('Quality row count disagrees with provenance')
    keys = [(r['scene'], r['n'], r['reversed'], r['backend'], r['repeat'], r['frame']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate quality observation')
    if any(int(r['invalid']) or int(r['nonoracle']) for r in rows):
        raise ValueError('Invalid or non-oracle pairs in recorded observations')
    groups = []
    selected = []
    for order in (0, 1):
        group = next(g for g in summary['qualification']
                     if g['metadata']['subdivisions'] == 24 and g['metadata']['reverse_bodies'] == order)
        meta = group['metadata']
        if meta['score_k'] != 4 or meta['capacity_per_query'] != 64:
            raise ValueError('Unexpected score target or output capacity')
        expected = next(q for q in group['quality'] if q['scene'] == 'rolling_sphere' and q['backend'] == 'bvh8_exact')
        observed = [r for r in rows if r['n'] == '24' and r['reversed'] == str(order)
                    and r['scene'] == 'rolling_sphere' and r['backend'] == 'bvh8_exact']
        expected_keys = {(rep, frame) for rep in range(meta['quality_repeats']) for frame in range(meta['frames'])}
        if {(int(r['repeat']), int(r['frame'])) for r in observed} != expected_keys:
            raise ValueError('Missing selected trajectory observations')
        if len(observed) != expected['rows'] or any(int(r['vertices']) != 6916 for r in observed):
            raise ValueError('Unexpected scene size or row count')
        values = {}
        for metric in METRICS:
            hits = sum(int(r[metric + '_hit']) for r in observed)
            slots = sum(int(r[metric + '_slots']) for r in observed)
            if not 0 <= hits <= slots or slots == 0:
                raise ValueError('Invalid recall counts')
            recall = 100 * hits / slots
            target = expected['scores'][metric]
            if hits != target['hit'] or slots != target['slots'] or abs(recall - target['recall_pct']) > 1e-9:
                raise ValueError('Raw count and published summary disagreement: ' + metric)
            values[metric] = dict(hit=hits, slots=slots, recall_pct=recall)
        selected.append({(int(r['repeat']), int(r['frame'])): r for r in observed})
        groups.append(dict(reverse_bodies=order, rows=len(observed), scores=values))
    for key, normal in selected[0].items():
        reverse = selected[1][key]
        for field in ('cross_all_vt', 'cross_all_ee', 'cross_all_crit_vt_slots', 'cross_all_crit_ee_slots'):
            if int(normal[field]) != int(reverse[field]):
                raise ValueError('Exhaustive cross-body contact count changes with body ordering')
    audit = {
        'source_files': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (summary_path, raw_path)},
        'backend_revision': summary['provenance']['backend_revision'],
        'benchmark_revision': summary['provenance']['benchmark_source_revision'],
        'gpu': summary['provenance']['gpu'],
        'plot_library': 'matplotlib ' + matplotlib.__version__,
        'scope': 'BVH8 K=4, rolling sphere n=24; 48 frames x 3 repeats per body order. Slot-weighted, single-frame recall, including frame zero. Targets are ranked separately and have different denominators. Not CCD or a solver-stability measurement.',
        'groups': groups,
    }
    return groups, audit


def main():
    groups, audit = load_verified_counts()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.24, top=0.77, wspace=0.18)
    styles = (('global', 'Global Top-4 target', '#526F91', ''),
              ('cross', 'Cross-body Top-4 target', '#CB7B42', '///'))
    for ax, kind, title in zip(axes, ('vt', 'ee'), ('(a) Vertex-triangle', '(b) Edge-edge')):
        for i, (prefix, label, color, hatch) in enumerate(styles):
            heights = [g['scores'][prefix + '_' + kind + '_crit']['recall_pct'] for g in groups]
            bars = ax.bar([x + (i - 0.5) * 0.32 for x in (0, 1)], heights,
                          width=0.29, color=color, edgecolor='white', linewidth=0.5,
                          label=label, hatch=hatch, zorder=3)
            for bar, value in zip(bars, heights):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 2,
                        '100' if abs(value - 100) < 1e-9 else f'{value:.1f}',
                        ha='center', va='bottom', fontsize=8)
        ax.set_title(title, loc='left', fontsize=9, pad=9)
        ax.set_xticks([0, 1], ['Normal body\norder', 'Reversed body\norder'])
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(-0.55, 1.55)
        ax.grid(axis='y', color='#E2E5E8', linewidth=0.6, zorder=0)
        ax.tick_params(axis='both', length=0, pad=5)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#9AA2AA')
    axes[0].set_ylabel('Critical-slot recall (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc='upper center', bbox_to_anchor=(0.52, 1.01),
               frameon=False, fontsize=8.5, handlelength=1.6, columnspacing=2)
    fig.text(0.08, 0.025, 'BVH8, K=4  |  Rolling sphere, 6,916 vertices  |  Same geometry in both body orders',
             fontsize=7.4, color='#454D55')
    stem = OUT / 'rigid_deformable_recall'
    fig.savefig(stem.with_suffix('.pdf'), metadata={'Title': 'Global and cross-body recall on rigid-deformable boundaries',
                'Author': 'FastCollision contributors', 'CreationDate': None, 'ModDate': None})
    fig.savefig(stem.with_suffix('.png'), dpi=260)
    plt.close(fig)
    stem.with_suffix('.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print('Verified 288 raw observations; wrote vector PDF, PNG preview and count audit.')


if __name__ == '__main__':
    main()

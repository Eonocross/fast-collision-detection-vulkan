"""Summarize raw rigid-deformable CSVs without averaging empty-frame recalls as 100%."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

METRICS = [f'{scope}_{metric}' for scope in ('global', 'cross')
           for metric in ('vt_crit', 'ee_crit', 'vt_top4', 'ee_top4')]
METRICS += ['cross_all_crit_vt', 'cross_all_crit_ee']


def summarize(prefix, scene=None):
    prefix = Path(prefix)
    meta = json.loads(Path(str(prefix) + '-metadata.json').read_text())
    result = {'metadata': meta, 'quality': [], 'timing': []}
    expected_scenes = {scene} if scene else {'sliding_platen', 'rolling_sphere', 'squeezing_jaws'}
    expected_backends = {'bvh8_exact', 'st_knn_s2', 'st_knn_fast_s6', 'meshlet_fast', 'meshlet_high'}
    expected_groups = {(s, b) for s in expected_scenes for b in expected_backends}
    quality = Path(str(prefix) + '-quality.csv')
    if quality.exists():
        rows = list(csv.DictReader(quality.open(newline='')))
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['scene'], row['backend']].append(row)
        if set(grouped) != expected_groups:
            raise ValueError('Missing or unexpected scene/backend groups; use --scene for a filtered run')
        for (scene, backend), group in grouped.items():
            expected = meta['frames'] * meta['quality_repeats']
            keys = {(int(r['repeat']), int(r['frame'])) for r in group}
            if len(group) != expected or len(keys) != expected:
                raise ValueError(f'Incomplete or duplicate quality rows: {scene}, {backend}')
            entry = {'scene': scene, 'backend': backend, 'rows': len(group),
                     'vertices': int(group[0]['vertices']),
                     'invalid': sum(int(r['invalid']) for r in group),
                     'nonoracle': sum(int(r['nonoracle']) for r in group),
                     'max_excess_m': max(float(r['max_excess_m']) for r in group),
                     'contact_free_frames_per_repeat': sum(int(r['cross_all_vt']) + int(r['cross_all_ee']) == 0 for r in group) / meta['quality_repeats'],
                     'scores': {}}
            for metric in METRICS:
                hit = sum(int(r[metric + '_hit']) for r in group)
                slots = sum(int(r[metric + '_slots']) for r in group)
                active = [r for r in group if int(r[metric + '_slots'])]
                worst = min(active, key=lambda r: int(r[metric + '_hit']) / int(r[metric + '_slots'])) if active else None
                entry['scores'][metric] = {'hit': hit, 'slots': slots,
                    'recall_pct': 100 * hit / slots if slots else None,
                    'worst_frame_pct': 100 * int(worst[metric + '_hit']) / int(worst[metric + '_slots']) if worst else None,
                    'worst_frame': int(worst['frame']) if worst else None,
                    'missing_slots': slots - hit}
            result['quality'].append(entry)
    timing = Path(str(prefix) + '-timing.csv')
    if timing.exists():
        rows = list(csv.DictReader(timing.open(newline='')))
        grouped = defaultdict(list)
        baseline = {}
        for row in rows:
            grouped[row['scene'], row['backend']].append(row)
            if row['backend'] == 'bvh8_exact':
                baseline[row['scene'], int(row['repeat'])] = float(row['gpu_ms'])
        if set(grouped) != expected_groups:
            raise ValueError('Missing or unexpected scene/backend groups; use --scene for a filtered run')
        for (scene, backend), group in grouped.items():
            if len(group) != meta['timing_repeats'] or len({r['repeat'] for r in group}) != len(group):
                raise ValueError('Incomplete or duplicate timing rows')
            times = [float(r['gpu_ms']) for r in group]
            ratios = [baseline[scene, int(r['repeat'])] / float(r['gpu_ms']) for r in group]
            result['timing'].append({'scene': scene, 'backend': backend,
                'median_gpu_ms': statistics.median(times), 'min_gpu_ms': min(times), 'max_gpu_ms': max(times),
                'median_paired_speedup_vs_bvh8': statistics.median(ratios),
                'min_paired_speedup_vs_bvh8': min(ratios), 'max_paired_speedup_vs_bvh8': max(ratios)})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', nargs='+')
    parser.add_argument('--output', required=True)
    parser.add_argument('--scene', choices=['sliding_platen', 'rolling_sphere', 'squeezing_jaws'])
    args = parser.parse_args()
    reports = [summarize(p, args.scene) for p in args.prefix]
    Path(args.output).write_text(json.dumps(reports, indent=2) + '\n')
    for report in reports:
        m = report['metadata']
        print(f"n={m['subdivisions']} reversed={m['reverse_bodies']}")
        times = {(r['scene'], r['backend']): r for r in report['timing']}
        for r in report['quality']:
            recall = [r['scores'][k]['recall_pct'] for k in ('cross_vt_crit', 'cross_ee_crit', 'cross_vt_top4', 'cross_ee_top4')]
            speed = times.get((r['scene'], r['backend']), {}).get('median_paired_speedup_vs_bvh8')
            print(r['scene'], r['backend'], 'cross recall:', ', '.join('n/a' if x is None else f'{x:.3f}%' for x in recall),
                  'speedup:', 'n/a' if speed is None else f'{speed:.3f}x', 'invalid:', r['invalid'], 'nonoracle:', r['nonoracle'])

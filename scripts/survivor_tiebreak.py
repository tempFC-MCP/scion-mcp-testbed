"""Compare survivor targets on the shared-transit inputs of an expanded SCION run."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from scheduler import adopt_schedule, local_search, metrics, weighted_score


# This is the outage injected by the shared-transit replay.
OUTAGE = ['AS:1-ff00:0:110']


def exact_candidate(model, local):
    """Solve the small testbed cases by counting uses of each eligible triple."""
    n, N, T = (model[k] for k in ('n', 'N', 'T'))
    regions = model['regions']
    groups = np.array(list(combinations(range(n), N)), dtype=int)
    if local:
        groups = groups[(regions[groups] == regions[groups[:, :1]]).all(axis=1)]
    cost = model['cost']
    delays = cost[groups[:, :, None], groups[:, None, :]]
    groups = groups[(delays <= model['tau']).all(axis=(1, 2))]
    # There are no rolling windows in these workloads, so scores add over groups.
    if model.get('h') is not None or len(groups) == 0:
        raise ValueError('Expected a window-free instance with eligible groups')
    geo_deficit = np.array([max(0, model['g'] - len(set(regions[g]))) for g in groups])
    exposures = model['F'][:, groups].sum(axis=2)
    excess = np.maximum(0, exposures - model['budget'][:, None]).sum(axis=0)
    primary = weighted_score(dict(geo_deficit=geo_deficit, excess=excess, window_misses=0))
    target = model['survivor_target']
    survivors = N - exposures[target['scenario_index']]
    missed = survivors < target['min_survivors']
    # Missing the target in all T rounds must cost less than one primary-score point.
    objective = (T + 1) * primary + missed
    incidence = csc_matrix((np.ones(groups.size),
                            (groups.ravel(), np.repeat(np.arange(len(groups)), N))),
                           shape=(n, len(groups)))
    result = milp(objective, integrality=np.ones(len(groups)), bounds=Bounds(0, T),
                  constraints=LinearConstraint(incidence, model['q'], model['q']),
                  options={'mip_rel_gap': 0})
    if not result.success:
        raise RuntimeError(f'Could not certify the group-allocation optimum: {result.message}')
    counts = np.rint(result.x).astype(int)
    if not np.allclose(counts, result.x, atol=1e-5, rtol=0):
        raise ValueError('Nonintegral group counts')
    schedule = np.repeat(groups, counts, axis=0)
    if local:
        # Quotas fix the number of local groups at each hub. Assign those groups
        # back to their hub's original rounds before checking the full schedule.
        hubs = regions[model['initial'][:, 0]]
        ordered = np.empty_like(schedule)
        for hub in np.unique(hubs):
            ordered[hubs == hub] = schedule[regions[schedule[:, 0]] == hub]
        schedule = ordered
    stats = metrics(schedule, model)
    value = (T + 1) * weighted_score(stats) + stats['survivor_target_missed_rounds']
    if not np.allclose(value, [result.fun, result.mip_dual_bound], atol=1e-5, rtol=0):
        raise ValueError('Reconstructed objective disagrees with the solver optimum')
    certificate = dict(eligible_groups=len(groups), scalarized_objective=value,
                       scalarized_lower_bound=float(result.mip_dual_bound))
    return schedule, certificate


def describe(schedule, model):
    stats = metrics(schedule, model)
    target = model['survivor_target']
    survivors = model['N'] - model['F'][target['scenario_index']][schedule].sum(axis=1)
    return dict(primary_score=weighted_score(stats),
                qualifying_rounds=stats['survivor_target_qualifying_rounds'],
                rounds_by_surviving_proposers=np.bincount(survivors, minlength=model['N'] + 1).tolist(),
                schedule=schedule.tolist())


def compare(case, local):
    data = json.loads((case / 'instance.json').read_text())
    for key in ('regions', 'F', 'budget', 'provider_F', 'provider_budget', 'cost', 'initial', 'q'):
        data[key] = np.asarray(data[key])
    if local:
        regions = data['regions']
        data['eligible'] = regions[None, :] == regions[data['initial'][:, :1]]
    scenario = data['scenarios'].index(OUTAGE)
    if data['budget'][scenario] != 1:
        raise ValueError(f'{case.name}: the shared-transit comparison requires the original budget of one')
    saved = json.loads((case / 'schedules.json').read_text())
    previous = np.array(next(record['schedule'] for record in saved if record['method'] == 'infra'))
    seed = data['measurement']['seed']
    rows = []
    for minimum in (1, 2):
        target = dict(scenario_index=scenario, min_survivors=minimum)
        model = dict(data, survivor_target=target)
        before = describe(previous, model)
        swapped, _ = local_search(dict(model, initial=previous), iterations=4000, seed=seed + 100)
        exact, certificate = exact_candidate(model, local)
        candidates = dict(saved=previous, swaps=swapped, exact=exact)
        source, chosen, _ = adopt_schedule(model, candidates)
        after = describe(chosen, model)
        optimum = describe(exact, model)
        if (after['primary_score'], after['qualifying_rounds']) != (
                optimum['primary_score'], optimum['qualifying_rounds']):
            raise ValueError('Adoption disagrees with the certified optimum')
        rows.append(dict(case=case.name, seed=seed, local=local, rtt_limit_ms=data['tau'],
                         transit_budget=int(data['budget'][scenario]), min_survivors=minimum,
                         saved=before, swaps=describe(swapped, model), selected=source,
                         optimum=after, certificate=certificate))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True, help='Expanded SCION batch directory')
    args = parser.parse_args()
    rows = []
    for local, limit in ((True, 20), (False, 260)):
        for seed in range(3):
            case = args.batch / 'cases' / f'p3-shared-s{seed}-rtt{limit}'
            rows.extend(compare(case, local))
        for minimum in (1, 2):
            subset = [row for row in rows if row['local'] == local and row['min_survivors'] == minimum]
            print('Local' if local else 'Geographic', f'≥{minimum} modeled routes:',
                  sum(row['saved']['qualifying_rounds'] for row in subset), '->',
                  sum(row['optimum']['qualifying_rounds'] for row in subset), 'rounds')
    report = args.batch / 'report' / 'survivor-tiebreak.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(outage=OUTAGE, measure='modeled route availability', cases=rows), indent=2) + '\n')
    print(report)


if __name__ == '__main__':
    main()

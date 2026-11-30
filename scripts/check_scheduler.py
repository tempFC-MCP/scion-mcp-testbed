"""Compare the implementation with exhaustive schedules and path-cut semantics."""
from itertools import combinations, product
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.optimize import OptimizeResult
from scheduler import NoVerifiedSchedule, verify_recorded_metrics, adopt_schedule, catalogue, InvalidSchedule, minimal_cuts, metrics, solve_direct, quotas, local_search, normalize_scion_path, weighted_score, window_misses
from run_experiments import make_instance


def check_adoption():
    base = np.array([[0, 1], [2, 3]])
    better = np.array([[0, 2], [1, 3]])
    ins = dict(n=4, N=2, T=2, nr=1, regions=np.zeros(4, dtype=int), g=1, h=None,
               F=np.array([[1,1,0,0], [1,1,1,1]]), budget=np.array([1,1]),
               initial=base, q=np.ones(4, dtype=int), cost=np.zeros((4,4)), tau=1)
    ins['scenarios'] = [['host:A'], ['observer']]
    before = metrics(base, ins)
    after = metrics(better, ins)
    assert before['exposure_max'] == after['exposure_max'] == 2
    assert before['exposure_max_by_scenario'] == [2, 2]
    assert after['exposure_max_by_scenario'] == [1, 2]
    verify_recorded_metrics(json.loads(json.dumps(after)), after)
    legacy = after.copy()
    legacy.pop('exposure_max_by_scenario')
    verify_recorded_metrics(legacy, after)
    try:
        verify_recorded_metrics(before | {'excess': after['excess']}, after)
    except ValueError as error:
        assert 'exposure_max_by_scenario' in str(error)
    else:
        raise AssertionError('Reporting the same global maximum hides a changed host maximum')
    empty = dict(ins, F=[], scenarios=[], budget=np.array([], dtype=int))
    assert metrics(base, empty)['exposure_max_by_scenario'] == []
    assert metrics(base, empty)['exposure_max'] == 0
    # A new delay snapshot rules out the original. The valid alternatives may tie.
    changed = dict(ins, cost=ins['cost'].copy())
    changed['cost'][0, 1] = 2
    assert adopt_schedule(changed, {'late': None, 'stale': base, 'first': better,
                                    'tied': better[::-1]})[0] == 'first'
    compare = dict(changed, F=changed['F'].copy())
    compare['F'][0] = [1, 0, 1, 0]
    alternative = np.array([[0, 3], [1, 2]])
    assert adopt_schedule(compare, {'higher': better, 'lower': alternative})[0] == 'lower'
    try:
        adopt_schedule(changed, {'late': None, 'stale': base})
    except NoVerifiedSchedule:
        pass
    else:
        raise AssertionError('No verified schedule must be reported when every option fails')
    for candidate in [None, base[::-1], [[0,0],[2,3]], [[0,1],[1,3]], [[0,-1],[2,3]],
                      [[0,4],[2,3]], [[0,1]], [[0,1],[2]], [[0.,1.],[2.,3.]]]:
        assert adopt_schedule(ins, {'candidate':candidate})[0]=='original'
    # Partial gains count, including when two candidates tie for the best score.
    name, _, stats = adopt_schedule(ins, {'first':better, 'second':better[::-1]})
    assert name=='first' and stats['excess']==2 and not stats['compliant']
    assert adopt_schedule(dict(ins, initial=better), {'worse':base})[0]=='original'
    assert adopt_schedule(dict(ins, budget=np.array([1,2])), {'better':better})[2]['compliant']
    eligible = np.ones((2,4), dtype=bool)
    eligible[0,2]=False
    assert adopt_schedule(dict(ins, eligible=eligible), {'better':better})[0]=='original'
    ins['cost'][2,0]=2
    assert adopt_schedule(ins, {'better':better})[0]=='original'
    print('Verified schedule selection with valid and invalid starting schedules.')


def check_survivor_target():
    # Appendix D.5: six affected turns. Spreading the last two surviving turns
    # keeps one proposer in both rounds; concentrating them keeps two in one.
    concentrated = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    spread = np.array([[0, 1, 2, 6], [3, 4, 5, 7]])
    failed = np.arange(8) < 6
    model = dict(n=8, N=4, T=2, nr=1, regions=np.zeros(8, dtype=int), g=1,
                 F=np.array([np.ones(8, dtype=bool), failed]), budget=np.array([4, 2]),
                 initial=concentrated, q=np.ones(8, dtype=int), cost=np.zeros((8,8)), tau=1)
    assert weighted_score(metrics(concentrated, model)) == weighted_score(metrics(spread, model)) == 2
    assert adopt_schedule(model, {'spread': spread})[0] == 'original'
    before = metrics(concentrated, model)
    assert 'survivor_target_missed_rounds' not in before
    target = dict(model, survivor_target={'scenario_index': 1, 'min_survivors': 1})
    stats = metrics(concentrated, target)
    assert stats['survivor_target_missed_rounds'] == stats['survivor_target_qualifying_rounds'] == 1
    assert all(stats[key] == value for key, value in before.items())
    try:
        verify_recorded_metrics(before, stats)
    except ValueError as error:
        assert 'survivor_target_missed_rounds' in str(error)
    else:
        raise AssertionError('Configured runs must record survivor-target counts')
    assert adopt_schedule(target, {'spread': spread, 'later': spread[::-1]})[0] == 'spread'
    swapped, _ = local_search(target, iterations=100)
    assert metrics(swapped, target)['survivor_target_missed_rounds'] == 0

    two = dict(target, initial=spread, survivor_target={'scenario_index': 1, 'min_survivors': 2})
    assert metrics(spread, two)['survivor_target_missed_rounds'] == 2
    assert adopt_schedule(two, {'concentrated': concentrated})[0] == 'concentrated'
    swapped, _ = local_search(two, iterations=100)
    assert metrics(swapped, two)['survivor_target_missed_rounds'] == 1

    # Dispersing surviving turns now incurs geographic deficits. Primary wins.
    with_regions = dict(target, nr=2, g=2, regions=np.array([0,0,0,1,0,0,0,1]))
    assert weighted_score(metrics(spread, with_regions)) > weighted_score(metrics(concentrated, with_regions))
    assert adopt_schedule(with_regions, {'spread': spread})[0] == 'original'
    # Strict mode can still return a compliant schedule when some target misses are unavoidable.
    strict_model = dict(two, budget=np.array([4,4]))
    strict, info = solve_direct(strict_model, strict=True)
    assert info['status'] == 0 and metrics(strict, strict_model)['compliant']
    assert (info['verified_objective'], info['verified_survivor_target_missed_rounds']) == (0,1)
    assert info['scalarized_objective'] == 1 and info['dual_bound'] == 0

    # Interrupted solves may have no incumbent. Convert only finite dual
    # bounds to primary units; both objective fields are then unavailable.
    for bound, expected in [(5.25, 2), (None, None), (-np.inf, None), (np.inf, None)]:
        timeout = OptimizeResult(status=1, message='Time limit', x=None, fun=np.inf,
                                 mip_dual_bound=bound, mip_gap=np.inf)
        with patch('scipy.optimize.milp', return_value=timeout):
            missing, info = solve_direct(two)
        assert missing is None and info['status'] == 1
        assert info['objective'] is None and info['gap'] is None and info['dual_bound'] == expected
        json.dumps(info, allow_nan=False)

    for bad_target in ({'scenario_index': -1, 'min_survivors': 1},
                       {'scenario_index': 2, 'min_survivors': 1},
                       {'scenario_index': 1, 'min_survivors': 0},
                       {'scenario_index': 1, 'min_survivors': 5},
                       {'scenario_index': 1, 'min_survivors': True},
                       {'scenario_index': 1, 'min_survivors': 1.5},
                       {'min_survivors': 1}):
        try:
            metrics(concentrated, dict(model, survivor_target=bad_target))
        except ValueError:
            pass
        else:
            raise AssertionError(f'Invalid survivor target accepted: {bad_target}')


def main():
    check_adoption()
    check_survivor_target()
    presence = np.zeros((300, 2), dtype=np.int8)
    presence[:, 0] = 1
    assert window_misses(presence, 256) == 300
    # Only the reverse direction of this pair exceeds the limit.
    directed = make_instance(n=2, N=2, seed=0)
    directed['cost'] = np.array([[0, 1], [4, 0]])
    directed['tau'] = 2
    for group in ([0, 1], [1, 0]):
        try:
            metrics(np.tile(group, (directed['T'], 1)), directed)
        except InvalidSchedule:
            pass
        else:
            raise AssertionError('Both directions of every pair must satisfy the limit')
    singleton = make_instance(n=2, N=1, seed=0)
    assert metrics(singleton['initial'], singleton)['mean_pair_ms'] == 0
    one_round = make_instance(n=3, N=2, seed=0)
    original = one_round['initial'][:1]
    one_round.update(T=1, initial=original, q=quotas(original, one_round['n']))
    selected, _ = local_search(one_round)
    assert np.array_equal(selected, original)
    assert adopt_schedule(one_round, {'swap': selected})[0] == 'original'
    exported=dict(record_id='verified-1',as_entries=[{'isd_as':'1-ff00:0:110'},
                  {'isd_as':'1-ff00:0:120'},{'isd_as':'1-ff00:0:110'}],expires=2,latency_ms=10)
    parsed=normalize_scion_path(exported,{'verified-1'})
    assert parsed['dependencies']==['AS:1-ff00:0:110','AS:1-ff00:0:120']
    assert not normalize_scion_path(exported,set())['accepted']
    paths=[frozenset(['a','x']),frozenset(['b','x'])]
    assert minimal_cuts(paths,2)=={frozenset(['x']),frozenset(['a','b'])}
    def p(deps,**kw):
        return dict(dependencies=deps,accepted=True,expires=2,latency_ms=10,**kw)
    records=[dict(mandatory=['host'],services=[[p(['a']),p(['b'])]])]
    scenarios,F=catalogue(records,max_order=2)
    assert not F[scenarios.index(frozenset(['a'])),0]
    assert F[scenarios.index(frozenset(['a','b'])),0]
    assert F[scenarios.index(frozenset(['host'])),0]
    records[0]['services'][0][1]['expires']=0
    scenarios,F=catalogue(records,max_order=2)
    assert F[scenarios.index(frozenset(['a'])),0]
    records[0]['services'][0][0]['accepted']=False
    try: catalogue(records)
    except ValueError: pass
    else: raise AssertionError('Missing path accepted')
    # Exhaustive hitting-set oracle, including overlaps and common endpoints.
    universe=list('abcd'); families=[frozenset(s) for k in [1,2,3] for s in combinations(universe,k)]
    cut_cases=0
    for family in combinations(families,3):
        hits={frozenset(s) for k in [1,2] for s in combinations(universe,k)
              if all(set(s)&p for p in family)}
        expected={s for s in hits if not any(t<s for t in hits)}
        assert minimal_cuts(family,2)==expected
        cut_cases+=1
    cases=0
    rng=np.random.default_rng(42)
    for N in [2,3]:
        for seed in range(8):
            n,T=4,3
            groups=list(combinations(range(n),N))
            initial=np.array([groups[j] for j in rng.integers(len(groups),size=T)])
            F=rng.integers(0,2,size=(3,n),dtype=np.int8)
            cost=np.ones((n,n)); np.fill_diagonal(cost,0)
            # Some instances forbid one edge not present in the initial schedule.
            for u,v in combinations(range(n),2):
                if not any(u in g and v in g for g in initial):
                    cost[u,v]=cost[v,u]=9; break
            ins=dict(n=n,T=T,N=N,regions=np.array([0,0,1,2]),nr=3,
                     F=F,budget=np.ones(3,dtype=int),g=min(3,N),cost=cost,tau=2,
                     initial=initial,q=quotas(initial,n),h=1+seed%3,
                     provider_F=F,provider_budget=np.ones(3,dtype=int))
            scenario = seed % len(F)
            minimum = 1 + seed % N
            target = dict(ins, survivor_target={'scenario_index': scenario, 'min_survivors': minimum})
            best=(float('inf'), T); strict_exists=False
            for sched in product(groups,repeat=T):
                arr=np.array(sched)
                if not np.array_equal(quotas(arr,n),ins['q']): continue
                if any(cost[u,v]>2 for g in arr for u,v in combinations(g,2)):continue
                m=metrics(arr,ins)
                val=10*m['geo_deficit']+m['excess']+2*m['window_misses']
                missed = sum(sum(F[scenario, v] == 0 for v in group) < minimum for group in arr)
                best=min(best,(val, missed)); strict_exists |= m['compliant']
            sched,meta=solve_direct(ins,time_limit=10)
            assert meta['status']==0 and abs(meta['objective']-best[0])<1e-6,(N,seed,meta,best)
            m=metrics(sched,ins)
            assert weighted_score(m)==best[0]
            chosen, info = solve_direct(target, time_limit=10)
            actual = metrics(chosen, target)
            assert (weighted_score(actual), actual['survivor_target_missed_rounds']) == best
            assert info['status'] == 0 and info['dual_bound'] == info['objective'] == best[0]
            assert abs(info['scalarized_objective'] - ((T+1)*best[0]+best[1])) < 1e-6
            assert actual['survivor_target_qualifying_rounds'] == T - best[1]
            ss,mm=solve_direct(ins,strict=True,time_limit=10)
            assert (mm['status']==0)==strict_exists
            assert mm['status'] in [0,2]
            hs,_=local_search(ins,iterations=50)
            metrics(hs,ins)
            cases+=1
    a=make_instance(50,4,0,backup_fraction=0)
    b=make_instance(50,4,0,backup_fraction=1)
    assert np.array_equal(a['initial'],b['initial'])
    assert np.array_equal(a['cost'],b['cost'])
    low=make_instance(100,4,0,tau=50,allocation_tau=50)
    high=make_instance(100,4,0,tau=180,allocation_tau=50)
    assert np.array_equal(low['q'],high['q'])
    assert np.array_equal(low['initial'],high['initial'])
    # Joint cyclic capacity bound checked independently on region sequences.
    regions=np.array([0,0,1,2]); T=3
    groups=[g for g in combinations(range(4),2) if g!=(2,3)]
    joint_checks=0
    for sched in product(groups,repeat=T):
        sets=[set(regions[list(g)]) for g in sched]
        for h in [1,2,3]:
            if not all(any(r in sets[(t+j)%T] for j in range(h))
                       for r in range(3) for t in range(T)):continue
            for k in [1,2,3]:
                for subset in combinations(range(3),k):
                    capacity=max(len(set(subset)&set(regions[list(g)])) for g in groups)
                    assert k*((T+h-1)//h) <= T*capacity
                    joint_checks+=1
    dest=Path(__file__).resolve().parents[1]/'results'
    dest.mkdir(exist_ok=True)
    result=dict(exhaustive_MILP_instances=cases,exhaustive_survivor_target_instances=cases,strict_and_soft=True,
                minimal_cut_families=cut_cases,joint_regional_bound_checks=joint_checks,
                backup_ablation_same_allocations=True,latency_ablation_same_allocations=True)
    (dest/'implementation-checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()

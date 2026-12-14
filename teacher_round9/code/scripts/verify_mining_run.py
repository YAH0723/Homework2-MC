"""Read-only checks against the actual, unchanged course action space."""
import argparse,json,hashlib
from pathlib import Path
from survive_day.survive_specs import SurviveDayEnvSpec
from mc_rl.macros import expand,MACROS,ACTION_SCHEMA

def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    episode=args.run/'episode'
    if not episode.exists():episode,=list((args.run/'run').glob('000-survive_day-*'))
    source=args.run/'source' if (args.run/'source').exists() else args.run/'run/source'
    manifest_path=args.run/'manifest.json' if (args.run/'manifest.json').exists() else args.run/'run/manifest.json'
    manifest=json.loads(manifest_path.read_text())
    matched={}
    for name,expected in manifest['hashes'].items():
        p=source/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==expected,name
        current=(root/'mc_rl'/name) if (root/'mc_rl'/name).exists() else (root/'scripts'/name)
        matched[name]=hashlib.sha256(current.read_bytes()).hexdigest()==expected
    rows=[json.loads(l) for l in (episode/'trace.jsonl').read_text().splitlines()]
    result=json.loads((episode/'result.json').read_text())
    assert hashlib.sha256((episode/'trace.jsonl').read_bytes()).hexdigest()==result['trace_sha']
    spec=SurviveDayEnvSpec(world_seed=88771);bottom=0
    assert 'smelt_charcoal' not in MACROS
    for r in rows:
        assert r['legal'] and r['executed']==r['proposal'],(r['row'],r['proposal'])
        for override in expand(r['executed'],r['before'],8):
            action=spec.action_space.no_op();action.update(override)
            assert spec.action_space.contains(action),(r['row'],override)
            bottom+=1
    protected={}
    baseline=root.parent/'Homework2-MC-review-20261214'
    for p in (root/'survive_day').glob('*.py'):
        assert p.read_bytes()==(baseline/'survive_day'/p.name).read_bytes(),p.name
        protected['survive_day/'+p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert (root/'mc_rl/tasks.py').read_bytes()==(baseline/'mc_rl/tasks.py').read_bytes()
    report=dict(action_schema=ACTION_SCHEMA,rows=len(rows),bottom_actions_checked=bottom,course_actions_valid=True,
                charcoal_actions=0,source_snapshot_intact=True,current_sources_match_snapshot=all(matched.values()),
                source_matches=matched,protected_source_hashes=protected,camp=result.get('mining_camp'),
                task_score_is_not_final_course_grade=True)
    (args.run/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_matches','protected_source_hashes')},ensure_ascii=True))

if __name__=='__main__':main()

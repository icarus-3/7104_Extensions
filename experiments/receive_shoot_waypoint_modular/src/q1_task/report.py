"""Pair complete task evaluations without mixing old goal rules or initial layouts."""
import argparse,json
from pathlib import Path
from .run import summarize


def read(folder):
    run=json.loads((folder/'run.json').read_text(encoding='utf-8'))
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(folder.glob('episode-*.json'))]
    planned=run['config']['trials']*len(run['config']['cohorts'])
    if run['status']!='completed' or len(rows)!=planned:raise ValueError('Incomplete task run')
    if not all('physical_release_audit' in r for r in rows):raise ValueError('Old task audit cannot be mixed with physical-release audit')
    return run,rows


def compare(paths):
    records=[read(p) for p in paths];ref,refrows=records[0]
    for run,rows in records:
        if run['config'].get('stage','full')!=ref['config'].get('stage','full'):
            raise ValueError('Different evaluation stage: navigation cannot be compared to full football')
        for key in ('rule_profile','shooting_atlas_sha256','task_audit_version'):
            if run.get(key)!=ref.get(key):raise ValueError(f'Different {key}')
        for key in ('seconds','cohorts','trials','handoff_seconds','shot_gate'):
            if run['config'].get(key)!=ref['config'].get(key):raise ValueError(f'Different {key}')
        if [(r['seed'],r['cohort'],r['layout']) for r in rows]!=[(r['seed'],r['cohort'],r['layout']) for r in refrows]:
            raise ValueError('Different initial poses')
    return dict(runs=[dict(directory=str(p.resolve()),stage=run['config'].get('stage','full'),checkpoint=run['config']['checkpoint'],
        shooting_checkpoint=run['config'].get('shooting_checkpoint'),task_audit_version=run.get('task_audit_version','legacy-unspecified'),
        searching_checkpoint=run['config'].get('searching_checkpoint'),navigation_mode=run['config'].get('navigation_mode','expert'),
        near_ball_memory_seconds=run['config'].get('near_ball_memory_seconds',1.),
        overall=summarize(rows,len(rows)),per_cohort={c:summarize([r for r in rows if r['cohort']==c],run['config']['trials'])
        for c in run['config']['cohorts']}) for p,(run,rows) in zip(paths,records)])


def main():
    cli=argparse.ArgumentParser();cli.add_argument('runs',nargs='+',type=Path);cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args();result=compare(args.runs)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

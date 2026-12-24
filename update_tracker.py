"""Refresh the status table in README.md from the Kaggle CLI.

Usage: ~/.venvs/jupyter/bin/python update_tracker.py
"""
import csv, io, json, subprocess, sys, tempfile, zipfile, glob, os, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
KAGGLE = os.environ.get('KAGGLE_BIN', str(Path.home()/'.venvs/jupyter/bin/kaggle'))
ME = os.environ.get('KAGGLE_USER', 'fanbyprinciple')
START, END = '<!-- tracker:start -->', '<!-- tracker:end -->'


def cli(*args):
    return subprocess.run([KAGGLE, *args], capture_output=True, text=True, timeout=300).stdout


def submissions(slug):
    rows = list(csv.DictReader(io.StringIO(cli('competitions', 'submissions', slug, '--page-size', '100', '-v'))))
    return [r for r in rows if r.get('ref')]


def rank(slug):
    with tempfile.TemporaryDirectory() as d:
        cli('competitions', 'leaderboard', slug, '-d', '-p', d, '-q')
        for z in glob.glob(f'{d}/*.zip'):
            zipfile.ZipFile(z).extractall(d)
        files = glob.glob(f'{d}/*.csv')
        if not files:
            return '', ''
        rows = list(csv.DictReader(open(files[0], encoding='utf-8-sig')))
        for r in rows:
            if ME in r.get('TeamMemberUserNames', '').split(','):
                return r['Rank'], str(len(rows))
        return '', str(len(rows))


def best(subs, metric):
    scored = [r for r in subs if r.get('publicScore')]
    if not scored:
        return None
    lower = 'lower is better' in metric
    return sorted(scored, key=lambda r: float(r['publicScore']), reverse=not lower)[0]


def main():
    comps = json.loads((HERE/'competitions.json').read_text())
    lines = ['| Competition | Subs | Best public | Rank | Last submission | Notebooks |', '|---|---|---|---|---|---|']
    for c in comps:
        subs = submissions(c['slug'])
        b = best(subs, c['metric'])
        rk, n = rank(c['slug'])
        last = subs[0]['date'][:10] if subs else ''
        nbs = ', '.join(f'[{x.split("/")[1]}](https://www.kaggle.com/code/{x})' for x in c['notebooks']) or '-'
        lines.append(f"| [{c['short']}](https://www.kaggle.com/competitions/{c['slug']}) | {len(subs)} | "
                     f"{b['publicScore'] if b else '-'} | {f'{rk} / {n}' if rk else '-'} | {last} | {nbs} |")
        print(c['short'], len(subs), b['publicScore'] if b else '-', rk, n, file=sys.stderr)
    stamp = datetime.date.today().isoformat()
    block = f"{START}\n_Last refreshed {stamp} with `update_tracker.py`._\n\n" + '\n'.join(lines) + f"\n{END}"
    readme = (HERE/'README.md').read_text()
    pre, rest = readme.split(START)
    post = rest.split(END)[1]
    (HERE/'README.md').write_text(pre + block + post)


if __name__ == '__main__':
    main()

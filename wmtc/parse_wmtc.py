"""Extract WMTC part 1, class 0-2 (Tables A4.App12/29-32 of ECE/TRANS/WP.29/2022/108) from the text of the official PDF."""
import re, sys, json
src = sys.argv[1]
L = open(src, encoding='utf-8', errors='replace').read().split('\n')
i0 = next(i for i, l in enumerate(L) if l.strip() == 'Table A4.App12/29')
i1 = next(i for i, l in enumerate(L) if i > i0 and l.startswith('ECE/TRANS/WP.29/2022/108') is False and re.match(r'^(Table A4\.App12/33|\d+\.\s)', l.strip()))
pat = re.compile(r'^(\d+ \d+(?:\.\d+)?(?: X)?)( \d+ \d+(?:\.\d+)?(?: X)?)*\s*$')
v = {}
for l in L[i0:i1]:
    s = l.strip()
    if not pat.match(s): continue
    for t, sp in re.findall(r'(\d+) (\d+(?:\.\d+)?)(?: X)?', s):
        t = int(t)
        if t in v and v[t] != float(sp): raise SystemExit(f'conflict at {t}')
        v[t] = float(sp)
miss = [t for t in range(601) if t not in v]
extra = [t for t in v if t > 600]
print('lines', i0, i1, 'points', len(v), 'missing', miss, 'extra', extra, 'max speed', max(v.values()))
json.dump(dict(source='ECE/TRANS/WP.29/2022/108, Annex 4, Appendix 12, Tables A4.App12/29-32 (class 0-2, part 1)',
               t_s=list(range(601)), v_kmh=[v.get(t) for t in range(601)]), open('wmtc/wmtc_part1_class02.json', 'w'))

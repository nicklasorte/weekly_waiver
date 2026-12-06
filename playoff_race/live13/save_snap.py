"""Save a pull13.js result (browser tool output file) as snapshots/<UTC>Z.json.
Usage: python save_snap.py <tool-output.json>"""
import json, sys, os
t = json.load(open(sys.argv[1]))[0]['text']
s = json.loads(json.loads(t[t.index('"'):t.rindex('"') + 1]))
fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'snapshots',
                  s['pulled'][:19].replace(':', '').replace('-', '') + 'Z.json')
json.dump(s, open(fn, 'w'), separators=(',', ':'))
print(fn, len(s['rows']), 'rows', len(s.get('plays', [])), 'plays', s.get('espn_win_prob'))

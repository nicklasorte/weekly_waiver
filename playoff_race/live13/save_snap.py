"""Save a pull13.js result (raw JSON from the console, or a browser-tool output file) as snapshots/<UTC>Z.json.
Usage: python save_snap.py <tool-output.json>"""
import json, sys, os
raw = open(sys.argv[1]).read().strip()
try:  # browser-tool wrapper: [{"type": "text", "text": "...\"{json}\"..."}]
    t = json.loads(raw)[0]['text']
    s = json.loads(json.loads(t[t.index('"'):t.rindex('"') + 1]))
except (KeyError, TypeError, IndexError, ValueError):
    s = json.loads(raw)  # plain JSON pasted from the browser console
    if isinstance(s, str):
        s = json.loads(s)
fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'snapshots',
                  s['pulled'][:19].replace(':', '').replace('-', '') + 'Z.json')
json.dump(s, open(fn, 'w'), separators=(',', ':'))
print(fn, len(s['rows']), 'rows', len(s.get('plays', [])), 'plays', s.get('espn_win_prob'))

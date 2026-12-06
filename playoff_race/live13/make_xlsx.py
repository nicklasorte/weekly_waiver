"""Build ncfom_wk13_live_odds.xlsx (for the Claude Sheet) from the CSVs. Usage: python make_xlsx.py OUT.xlsx"""
import csv, sys
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
NUM = lambda x: float(x) if x.replace('.', '', 1).replace('-', '', 1).isdigit() else x
def sheet(wb, title, path, cols, widths, freeze='A2'):
    ws = wb.create_sheet(title)
    rows = list(csv.DictReader(open(path)))
    ws.append([c[1] for c in cols])
    for r in rows:
        ws.append([NUM(r[c[0]]) if c[0] not in ('team', 'opponent', 'record_before_wk13', 'player', 'status') else r[c[0]] for c in cols])
    for c in ws[1]:
        c.fill = PatternFill('solid', fgColor='F3F3F3'); c.font = Font(bold=True)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = freeze
wb = Workbook(); wb.remove(wb.active)
sheet(wb, 'Odds', 'odds_latest.csv', [('team', 'Team'), ('p_playoffs_pct', 'Playoff odds %'), ('p_playoffs_sd26_pct', 'Odds % at SD 26'), ('p_playoffs_sd42_pct', 'Odds % at SD 42'), ('p_win_wk13_pct', 'Win Wk 13 % (model)'),
      ('espn_win_prob_pct', 'Win Wk 13 % (ESPN)'), ('live_score', 'Live score'), ('proj_final', 'Projected final (ESPN)'),
      ('opponent', 'Opponent'), ('opp_proj_final', 'Opp. projected final'), ('est_remaining', 'Points left'),
      ('record_before_wk13', 'Record before Wk 13'), ('points_for_before', 'Points for before Wk 13'), ('snapshot_utc', 'Snapshot (UTC)')],
      [24, 14, 14, 14, 17, 17, 11, 19, 24, 18, 11, 17, 20, 22], 'B2')
sheet(wb, 'Players', 'players_latest.csv', [('team', 'Team'), ('slot', 'Slot'), ('player', 'Player'), ('nfl', 'NFL'),
      ('game_state', 'Game'), ('period', 'Qtr'), ('clock', 'Clock'), ('so_far', 'Points so far'), ('projected', 'Pre-game proj.'),
      ('share_left', 'Share of game left'), ('est_final', 'Live projection'), ('snapshot_utc', 'Snapshot (UTC)')],
      [22, 7, 24, 6, 13, 6, 7, 13, 13, 16, 14, 22])
sheet(wb, 'Odds history', 'odds_history.csv', [('time_et', 'Time (ET)'), ('team', 'Team'), ('p_playoffs_pct', 'Playoff odds %'),
      ('p_win_wk13_pct', 'Win Wk 13 %'), ('score_so_far', 'Score so far'), ('proj_final', 'Projected final'), ('time_utc', 'Time (UTC)')],
      [11, 24, 14, 12, 12, 14, 22])
sheet(wb, 'ESPN win prob', 'espn_win_history.csv', [('pulled_utc', 'Pulled (UTC)'), ('team', 'Team'), ('opponent', 'Opponent'),
      ('espn_win_prob_pct', 'ESPN win prob %')], [22, 24, 24, 16])
sheet(wb, 'Check', 'check_formula_vs_espn.csv', [('team', 'Team'), ('formula_proj_final', 'Formula projected final'),
      ('espn_proj_live', 'ESPN live projection'), ('gap', 'Gap'), ('status', 'Status')], [24, 22, 20, 8, 9])
wb.save(sys.argv[1]); print('saved', sys.argv[1])

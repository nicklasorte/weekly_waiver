# Idea: auto-updating playoff dashboard (Weeks 14–17)

Status: idea, not built. Saved Sun Dec 6, 2026, from the Week 13 live-odds work.

## Goal

A web page that updates itself during playoff games and shows, for each two-week matchup
(semifinal Weeks 14–15, final Weeks 16–17):

- Live two-week totals and ESPN's live projection for both teams.
- Win probability over time (the horse-race view), rebuilt from ESPN play-by-play.
- The plays that moved it most, and which players are still to play.
- Title odds for all four teams, updated through the bracket.

## Why the Week 13 pipeline nearly does this already

`live13/` already has the pieces: `pull13.js` (one snapshot of plays, projections, game
clocks, and ESPN's live numbers), `upd13.py` (rebuild odds every 5 minutes, simulate), and
the figure scripts. What's missing is an unattended pull and a page that reads the output.
See `DATA.md` for sources and formats.

## Proposed design

1. **Pull without a browser.** Port `pull13.js` to Python (`pull.py`). ESPN private leagues
   need the `espn_s2` and `SWID` cookies; store them as GitHub Actions secrets and send them
   as cookies. To verify first: that a request from GitHub Actions with those cookies returns
   the same `mPlays` and `mMatchupScore` data as the browser.
2. **Schedule.** A GitHub Actions workflow on a cron every 10 minutes during game windows
   (Sun 1 PM–midnight ET, Mon and Thu 8 PM–midnight ET), plus a manual trigger. Each run saves
   a snapshot, runs the model, writes `site/data/latest.json` and `site/data/history.json`,
   and commits only when the data changed.
3. **Two-week matchups.** Generalize `upd13.py`: matchup periods span two scoring periods,
   so a team's total is the Week 14 final plus Week 15 live, and the simulation runs on the
   two-week total. Feed the semifinal winners into a final-round simulation for title odds.
4. **Page.** A static page on GitHub Pages (or a published dashboard artifact that reads the
   JSON) with: a hero line chart of win probability over time per matchup, live score and
   projection tiles, a players-left table, and a biggest-swings list. The page reloads the
   JSON every few minutes.
5. **Checks.** Each run asserts that plays sum to ESPN's live score per team (as in Week 13),
   that every starter has a projection, and that the latest model win probability is within a
   set distance of ESPN's `winProbability`; on failure it keeps the last good data and flags
   it on the page.

## Free, and shareable with the league

Every piece below has a free tier that covers a 12-team league.

| Piece | Free option | Limit that matters |
|---|---|---|
| Scheduled pulls | GitHub Actions in this repo | Unlimited minutes on public repos (`weekly_waiver` is public). About 6 runs an hour for about 16 game hours a week, roughly 100 runner-minutes a week. Scheduled runs can start 5 to 15 minutes late at busy times. |
| ESPN login | `espn_s2` and `SWID` cookies as Actions secrets | Secrets stay hidden in a public repo and aren't passed to pull requests from forks. The cookies expire and have to be refreshed by hand. |
| Hosting, open link | GitHub Pages from this repo (`https://nicklasorte.github.io/weekly_waiver/`) | Free for public repos. Anyone with the link can see it, and the data files in the repo are public too. |
| Hosting, members only | Cloudflare Pages plus Cloudflare Access (Zero Trust free plan) | Up to 50 users, with a one-time code sent to each member's email. Only the 12 managers' emails get in. Deploys straight from GitHub. |

Recommended: GitHub Actions for the pulls, with Cloudflare Pages and Access for hosting, so only
league members can open the page. If an open link is fine (it only shows fantasy scores and team
names, which the whole league already sees), plain GitHub Pages is simpler: one settings toggle
and no other account.

Things to know before choosing:

- Everything in this public repo is already public, including the snapshots, which carry
  manager team names. For members-only hosting, move the snapshots and the site into a private
  repo. Private repos get 2,000 free Actions minutes a month, which is still enough, but
  GitHub Pages on a private repo needs a paid plan, so hosting would go through Cloudflare.
- Not yet tested: whether ESPN answers requests from GitHub's runners. If it blocks them,
  the fallback is a scheduled job on Nick's Mac (launchd) that runs the same Python pull and
  pushes the JSON. That's still free, but it only runs while the Mac is awake.
- Sharing: post the link in the league chat. With Cloudflare Access, add the managers' emails
  to the access policy first.

## First steps (about an hour)

1. Port `pull13.js` to `pull.py`. Run it once locally with the cookies and check it against a
   browser snapshot (same plays, same live projections).
2. Add the workflow with a manual trigger only, add the secrets, and confirm one run gets ESPN data.
3. Build the page from `history.json` (win probability over time per matchup, score tiles,
   players left). Turn on Pages (or connect Cloudflare), then turn on the cron.

## Open questions for Nick

- Open link (GitHub Pages) or members only (Cloudflare Access)?
- OK to store the ESPN cookies as repo secrets? They expire and need refreshing.
- Which matchups: only yours, or the whole bracket plus the consolation games?

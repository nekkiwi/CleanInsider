# CleanInsider Live Daemon — Operator Guide

## What it does

`run_live.py` is an always-on daemon that:

1. Polls the SEC EDGAR Form 4 feed every 15 s, 06:00–20:00 ET on NYSE trading days
   (idles overnight/weekends, still writing a heartbeat at least every 60 s).
2. Filters insider purchases with the pre-registered rule (below) and sizes positions.
3. Trades on Alpaca — **paper account by default**.
4. Keeps all state in SQLite (WAL) at `state/live.db` (path set in config) and writes
   JSON-lines logs to `logs/live/`.
5. Pushes alerts (fills, errors, kill switch, daily summary) to ntfy / email / Telegram.

Subcommands (all take `--config config/live.yaml`):

| Command | Purpose |
|---|---|
| `run` | Start the daemon (foreground; handles SIGTERM / Ctrl+C gracefully) |
| `status` | Print positions, kill-switch state, last heartbeat |
| `reset-kill-switch --by <name>` | Clear a tripped kill switch via the control plane; the daemon applies it within ~1 min and rebases the drawdown high-water mark to current equity |
| `replay --from YYYY-MM-DD --to YYYY-MM-DD` | Dry-run the pipeline over past filings (no orders) |
| `flatten --yes-i-really-mean-it` | Request an emergency exit via the control plane: the running daemon trips the kill switch, cancels protection and market-sells every bot position in regular hours, and acknowledges only once every position has a working exit |
| `prereg-report [--enforce] [--trades]` | Pre-registered forward-test statistics and stop status (exit 1 if a stop rule fires); `--enforce` trips the kill switch through the control plane |

## Pre-registered forward paper test (current configuration)

`config/live.yaml` implements `docs/PREREGISTRATION.md` (frozen 2026-12-03) exactly;
`tests/live/test_prereg.py` pins every value. **Changing any strategy/sizing value
ends the test** (start a new pre-registration instead).

| Rule | Implementation |
|---|---|
| Original Form 4, ≥ 1 code-P purchase, total ≥ $10,000 | `4/A` ignored; value = Σ shares × price over the filing's code-P rows (`min_transaction_value: 10000`) |
| Filer is CEO/CFO | primary reporting owner's `officerTitle` vs the research regex (`src/common/insider_roles.py`, shared with `src/research/events.py`) |
| No cluster, no 10b5-1 filter | `min_cluster_insiders: 1`, `exclude_10b5_1: false` |
| Universe | RAW (unadjusted) SIP daily bars strictly before the acceptance date, last 20 sessions: last close ≥ $10 (bar required on the prior session), median close × volume ≥ $5M (≥ 15 bars) |
| Session | `entry_mode: on_detection`: only acceptance 09:30–15:49:59 ET (12:49:59 on early closes, exchange calendar). Pre-market / after-hours / late filings are stored as skipped with reason `session:pre|ah|rth_late|nontrading` |
| Cooldown | 5 trading days per ticker from the last *qualifying* filing (any session, traded or not; a filing blocked by the cooldown does not extend it) |
| Entry | on detection: marketable limit ask + 10 bps (cap 50; IEX quote → last trade → minute bar fallback); not submitted after, and cancelled at, **acceptance + 10 min** (`cancel_anchor: acceptance`) |
| Exit | OCO after the fill, TP +5 % / SL −5 % from the **actual average fill price**; otherwise market sell 10 min before the close on the 5th trading day after entry |
| Sizing | 10 % of equity per name, gross ≤ 100 %, max 10 positions, paper |

Known, deliberate deviations from the research simulation: a second entry in a
ticker that is still held is skipped (`already_held`; research allowed it, ≈ 6 of
956 RTH events 2016–2026); the IEX spread guard (`max_spread_pct`) defers an entry
while the quote is > 2 % wide; daily-loss / drawdown kill switches remain active.
The $-volume uses close × volume as the pre-registration states; the research
build used VWAP × volume — the only difference this makes over 2025–2026 is one
extra live event (CCNE 2026-04-27, $5.01M vs $4.99M).

**Monitoring.** The daily ntfy summary (and `prereg-report`) shows N closed
trades, mean / SD / t of the per-trade net excess return vs SPY over the identical
holding window (entry fill → exit fill, SPY 1-min SIP bars), the fill rate of
qualifying signals (capacity skips excluded), and the median entry shortfall vs
the 5-min VWAP starting at acceptance + 5 min. Stop rules: at N = 40/80/120/160/200
stop if the mean is below −41/−18/−9/−3/+1 bps; after 30 executed trades halt if
the median shortfall > 15 bps or the fill rate < 70 %. A fired stop trips the kill
switch through the control plane (reason `prereg_stop_*`) and sends a CRITICAL
alert; per the pre-registration that ends the test — do not just reset it.

**Parity checks.** `python -m src.research.live_parity [--basis vwap]` replays
research filings 2025–2026 through the live signal code (identical with
`--basis vwap`); `pytest tests/live/test_source_parity.py` re-checks 150 SEC Form 4
documents against the OpenInsider research rows offline.

## Shadow variants B and C (primary B/C evaluation)

Since 2026-12-03 variants B (TP +4 % / SL −4 %, `docs/PREREGISTRATION_B.md`) and
C (TP +4 % / SL −3 %, `docs/PREREGISTRATION_C.md`) are evaluated as **shadows of
variant A**: no orders, no second account. `src/live/shadow.py` replays each
closed A trade from A's actual entry fill on historical SIP 1-minute bars
(conservative OCO fill model: RTH-only triggers, stop first on a bar touching
both, stop at min(stop, open) − 7 bps, TP at the limit, time exit = A's own
time-exit fill when A time-exited that session). A calibration run at A's own
±5 % is compared with A's real trades and its bias is shown next to every
shadow number (flagged UNRELIABLE if |bias| > 15 bps after 30 trades).

- A's daily summary gets ONE extra line, e.g.
  `shadow B: n=12, mean +41.0bps (d vs A -3.2); C: …; bias +1.1bps n=12`.
  It runs in a worker thread with a 60 s budget; any error or timeout only logs a
  warning (A's trading, state push and the rest of the report are unaffected).
  Completed per-trade results are cached in A's store as derived kv rows
  `shadow:v1:<entry coid>` (recomputable; nothing else is written).
- Full report (read-only, recomputed from scratch with A's keys):

  ```bash
  python run_live.py shadow-report [--db a.plain.db] [--variants B,C] [--json] [--trades]
  ```

  Per variant: N, mean / SD / median net excess, hit rate, exit mix, the
  pre-registered sequential stop status, and the paired test vs A on the same
  trades (two-sided, Bonferroni α 0.025 per comparison, O'Brien–Fleming
  |t| ≥ 3.183 at N = 100 and ≥ 2.251 at N = 200).

The live variant-B instance below stays dormant (`LIVE_B_ENABLED` unset) and is
not needed for the B evaluation.

## Variant B (TP/SL ±4 %, side-by-side A/B test — dormant)

`config/live_b.yaml` implements `docs/PREREGISTRATION_B.md`: variant A's spec with
**one** change, take-profit +4 % / stop-loss −4 %. B is a fully separate instance
(`tests/live/test_variant_b.py` pins the isolation and that nothing else differs):

| | Variant A | Variant B |
|---|---|---|
| Config | `config/live.yaml` (`variant: A`) | `config/live_b.yaml` (`variant: B`) |
| Alpaca paper account / keys | `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` | **own account**: `ALPACA_API_KEY_B` / `ALPACA_SECRET_KEY_B` |
| State / control branch | `live-state` / `live-control` | `live-state-b` / `live-control-b` |
| Local DB / logs | `state/live.db` / `logs/live` | `state/b/live.db` / `logs/live_b` |
| Client order ids | `ci2-…` | `ci2b-…` (reconcile adopts only its own prefix) |
| Alerts | titles start with `[A]` | titles start with `[B]` |
| EDGAR polling | ≤ 4 req/s, slots at :00/:15/… | ≤ 4 req/s, slots offset 7 s |
| Workflow | `live_daemon.yaml` (unchanged) | `live_daemon_b.yaml` (gated by variable `LIVE_B_ENABLED`) |
| Pre-registration | `docs/PREREGISTRATION.md` | `docs/PREREGISTRATION_B.md` (stops −30/−11/−2/+3/+6 bps) |

**Startup safety (B only).** B reads its keys ONLY from the `*_B` names (no
fallback to A's). It refuses to start — exit 5 and a CRITICAL `[B] Variant B NOT
started` alert, before taking the lease or touching state — if its keys are
missing, equal A's keys, or open the same Alpaca account as A's keys (account id
compared via read-only `GET /v2/account`; an unreadable id also refuses). A's keys
are passed to B's job only for that check. Variant A has no such check (unchanged).

**Secrets / variables to add (Settings → Secrets and variables → Actions):**

- secret `ALPACA_API_KEY_B`, secret `ALPACA_SECRET_KEY_B` — keys of a SECOND Alpaca
  paper account (Alpaca dashboard → create another paper account → API keys);
- optional secret `STATE_ENCRYPTION_KEY_B` (`python run_live.py gen-state-key`; keep a
  copy in the password manager). If unset, B seals `live-state-b` with the shared
  `STATE_ENCRYPTION_KEY` — acceptable (separate branch, same owner), but a separate key
  limits the blast radius of a leaked key. Never change it once B has pushed state;
- repository **variable** `LIVE_B_ENABLED` = `true` to switch on B's daemon sessions
  and B's watchdog step (unset = B fully dormant, A unaffected).

`ntfy`/`SEC_USER_AGENT` secrets are shared. Locally, add the `*_B` keys to `.env` and
run `python run_live.py --config config/live_b.yaml run` (every CLI command accepts
`--config config/live_b.yaml`; e.g. `status`, `prereg-report`, `reset-kill-switch`).

**A-vs-B report.** Decrypt both snapshots with their keys, then:

```bash
git fetch origin live-state live-state-b
git show origin/live-state:live.db   > a.db.enc && python run_live.py decrypt --in a.db.enc --out a.plain.db
git show origin/live-state-b:live.db > b.db.enc && STATE_ENCRYPTION_KEY=<B key> python run_live.py decrypt --in b.db.enc --out b.plain.db
python run_live.py ab-report --a-db a.plain.db --b-db b.plain.db [--json]
```

It pairs closed trades on the same accession and prints the pre-registered paired
test (mean B − A net excess; O'Brien–Fleming looks at N = 100 / 200 pairs). It is
offline and uses the per-trade records each daemon caches with its daily report.
Each daily summary contains a `variant:` line about its own instance only.

## Data-quality monitoring (latency, missed filings, SIP fill check)

Three checks run inside the daemon around the forward test. None of them changes
a trading decision; their failures are logged only (never counted against the
broker circuit breaker). Settings: `monitoring:` in `src/live/config.py`
(defaults; `config/live.yaml` is unchanged).

* **Detection latency** (`src/live/latency.py`): every Form 4 row in `filings`
  keeps the atom entry's `<updated>`, when a poll first listed it and when its
  XML was parsed, next to EDGAR's acceptance time. Reported as lag from
  acceptance for filings in the entry window (09:30 to 15:49 ET), plus how many
  were parsed after the 10-minute entry deadline.
* **Missed-filing audit** (`src/live/coverage.py`): outside regular hours, for
  each past trading day, the SEC daily index (`form.YYYYMMDD.idx`) is compared
  with what the daemon recorded. Each missed original Form 4 is classified:
  outside the entry window, in the window but not a purchase, a purchase the
  rule rejects, or **qualifying** (passes every rule filter; cooldown/capacity
  ignored). A missed qualifying filing sends one ntfy WARNING. Missed filings
  are never written to `events`/`signals`, so they never affect live trading.
  The index is published after the day ends; the audit retries every 30 min
  and gives up after `coverage_give_up_days`.
* **SIP fill check** (`src/live/fill_audit.py`): 16+ minutes after each entry
  (filled or not) and each exit, the paper fill is compared with the historical
  SIP NBBO (and SIP minute bars over the order's life). "Paper edge" > 0 means
  the paper fill beat the real touch; an unfilled entry where SIP traded
  through the limit is a fill paper may have missed. Complements the prereg
  tracker's 5-minute-VWAP shortfall.

Where to see them: the daily ntfy summary, the dashboard card "10. Data
quality", and the CLI (`--db` = a decrypted state snapshot):

```
python run_live.py monitoring-report [--db live.plain.db] [--days 20] [--json]
python run_live.py monitoring-run [--db live.plain.db]   # run both audits now (SEC + Alpaca data)
```

## Cash sweep (T-bill ETF, optional)

`cash_sweep.enabled: true` parks idle cash in a T-bill ETF (`SGOV`, fallback `BIL`).
It is **cash management only** — the pre-registered signal and sizing are unchanged:

- Keeps `cash_buffer_pct` (15 % ≈ 1.5 strategy slots) of total equity as free cash,
  so an entry is always paid from cash and never waits for a sweep sale.
  Free cash = cash − unfilled notional of open buy orders − one slot per pending
  signal.
- **Sweep out** (any time in RTH): free cash < buffer, e.g. right after an entry
  fills → sell enough ETF to restore it. **Sweep in**: at `sweep_in_time` (15:45 ET,
  12:45 on half days) and after strategy exits fill, buy ETF with free cash above
  buffer + 5 % (ETF distributions arriving as cash are swept back in the same way).
- No leverage, ever: a sweep buy must leave free cash ≥ buffer, and strategy
  entries are capped at free cash. Gross exposure and position limits exclude the
  ETF; per-name sizing and the drawdown kill switch use total equity.
- Marketable limit orders, whole shares, RTH only, client ids `sw-YYYYMMDD-{i|o}N`
  in their own table: reconcile, protection, time exits, risk counts and the
  pre-registered stats ignore the ETF. A stale/halted/wide ETF quote is skipped
  with one alert per day; working orders are re-read after a restart and
  re-planned after `order_ttl_s`.
- Kill switch: entries stop; the sweep keeps replenishing / sweeping in
  (`sweep_when_killed`). `flatten` leaves the ETF; `flatten --include-sweep`
  sells it and suspends the sweep until the kill switch is reset.
- The daily summary adds strategy vs ETF share of equity, cash, and an
  *estimated* accrued yield (`assumed_annual_yield`, display only).

**Account type.** Use a **margin** account (Alpaca's default). In a cash account,
proceeds of an ETF sale are unsettled until T+1 and buying with them risks
good-faith violations; the bot itself never borrows either way. With equity under
$25k, day-trade (PDT) rules can apply to same-day round trips (e.g. a sweep sold
and bought back the same day, or a strategy TP/SL hit on the entry day) — verify
the rules for your account with Alpaca before enabling the sweep on a small account.

## Paper first — the two-key live gate

The daemon trades the **paper** account unless BOTH keys are turned:

1. `paper: false` in `config/live.yaml`, **and**
2. `LIVE_TRADING_CONFIRMED=yes` in the environment (`.env`).

Either key missing → paper. Run paper for several weeks, compare fills and P&L against
the backtest, and only then turn both keys. Live keys and paper keys are different
Alpaca key pairs — swap `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` too.

## Secrets / environment (`.env`, never commit)

```dotenv
ALPACA_API_KEY=...
ALPACA_SECRET_KEY=...
# LIVE_TRADING_CONFIRMED=yes        # second live key; leave unset for paper

# Alert channels -- all optional, configure any combination
NTFY_TOPIC=some-long-unguessable-topic
# NTFY_SERVER=https://ntfy.sh      # default
# NTFY_TOKEN=tk_...                # for protected topics / self-hosted
# SMTP_HOST=smtp.example.com
# SMTP_PORT=587
# SMTP_USER=bot@example.com
# SMTP_PASSWORD=app-password
# SMTP_FROM=bot@example.com        # defaults to SMTP_USER
# SMTP_TO=you@example.com,other@example.com
# SMTP_STARTTLS=true
# TELEGRAM_BOT_TOKEN=123456:ABC...
# TELEGRAM_CHAT_ID=123456789
```

No channel configured → alerts are disabled (logged only). A failing channel is
logged at ERROR and never stops the trading loop or the other channels. Secrets are
never written to logs. ntfy: install the ntfy phone app and subscribe to your topic —
treat the topic name like a password (anyone who knows it can read your alerts).
`alerts.redact_amounts: true` (default) keeps dollar amounts, balances and share
quantities out of every alert; set it to `false` only for a private channel.

`.env` is git-ignored. Keep it `chmod 600` on Linux.

## Configuration

Everything else lives in `config/live.yaml` (see the comments in that file). Must-set:

- `sec.user_agent` — SEC requires a descriptive User-Agent with contact info, e.g.
  `"CleanInsider your@email.com"`. Requests without one get throttled / blocked (HTTP 403).
- `paper` — keep `true` until you deliberately go live (see above).
- State DB path (default `state/live.db`) — the healthcheck must point at the same file.

In Docker `config/` is mounted read-only; edit on the host, then
`docker compose restart cleaninsider-live`.

## Linux VPS (Docker) — recommended

Any small VPS (1 vCPU / 1–2 GB RAM) works. Prefer a US-East region for latency to SEC
and Alpaca.

```bash
# 1. Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER" && newgrp docker

# 2. Clock sync (trading windows and heartbeats depend on it)
timedatectl status                 # want: "System clock synchronized: yes"
sudo timedatectl set-ntp true

# 3. Code + state dirs (owned by you; the container runs as your UID)
git clone <repo-url> /opt/cleaninsider && cd /opt/cleaninsider
mkdir -p state logs backups

# 4. Secrets
nano .env && chmod 600 .env        # see "Secrets" above

# 5. Build and start
APP_UID=$(id -u) APP_GID=$(id -g) docker compose up -d --build
```

Day-to-day:

```bash
docker compose logs -f --tail 200 cleaninsider-live         # container stdout
tail -f logs/live/*                                        # structured logs
docker compose exec cleaninsider-live python run_live.py status --config config/live.yaml
docker compose exec cleaninsider-live python run_live.py reset-kill-switch --by "<your name>" --config config/live.yaml
docker compose exec cleaninsider-live python run_live.py flatten --yes-i-really-mean-it --config config/live.yaml
docker inspect --format '{{.State.Health.Status}}' cleaninsider-live
docker compose stop                                         # graceful (SIGTERM, 60 s grace)
```

**Watchdog.** Docker marks the container `unhealthy` but does not restart it, and a
dead container cannot alert. Add a host cron job that runs the healthcheck in a
throwaway container (works even if the daemon container is down):

```cron
*/5 * * * * cd /opt/cleaninsider && docker compose run --rm --no-deps --entrypoint python cleaninsider-live scripts/healthcheck.py --db /app/state/live.db --max-age-seconds 180 --alert >> logs/watchdog.log 2>&1
```

It alerts on every failing run (every 5 min) until fixed — intentional.

**Upgrades** (outside market hours, 09:30–16:00 ET):

```bash
cd /opt/cleaninsider && git pull
APP_UID=$(id -u) APP_GID=$(id -g) docker compose up -d --build
docker compose exec cleaninsider-live python run_live.py status --config config/live.yaml
```

**Backups.** Never `cp` a live WAL database; use SQLite's online backup:

```bash
sqlite3 state/live.db ".backup 'backups/live-$(date +%F).db'"     # apt install sqlite3
# or without host sqlite3:
docker compose exec cleaninsider-live python -c "import sqlite3; sqlite3.connect('/app/state/live.db').backup(sqlite3.connect('/app/state/backup.db'))" && mv state/backup.db "backups/live-$(date +%F).db"
```

Cron it daily and copy `backups/` off the box.

## Local Windows

```powershell
cd "C:\path\to\CleanInsider"
py -3.12 -m venv .venv            # 3.12 or 3.13
.venv\Scripts\Activate.ps1
pip install -r requirements/live.txt
# create .env in the repo root (see "Secrets")
python run_live.py status --config config\live.yaml
python run_live.py run --config config\live.yaml
```

**Start at logon** (Task Scheduler, PowerShell as your user):

```powershell
$repo = "C:\path\to\CleanInsider"
$py   = "$repo\.venv\Scripts\python.exe"
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)

$daemon = New-ScheduledTaskAction -Execute $py -WorkingDirectory $repo `
    -Argument "run_live.py run --config config\live.yaml"
Register-ScheduledTask -TaskName "CleanInsider Live" -Action $daemon -Settings $settings `
    -Trigger (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME)

# Watchdog every 5 minutes (pythonw.exe avoids a console window popping up)
$watch = New-ScheduledTaskAction -Execute "$repo\.venv\Scripts\pythonw.exe" -WorkingDirectory $repo `
    -Argument "scripts\healthcheck.py --db state\live.db --max-age-seconds 180 --alert"
Register-ScheduledTask -TaskName "CleanInsider Watchdog" -Action $watch -Settings $settings `
    -Trigger (New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 5))
```

The watchdog reads alert settings from the environment, falling back to the repo `.env`.

**Prevent sleep** (a sleeping PC misses filings and exits):

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

Also turn off "automatically restart for updates" during market hours (Windows Update
active hours). Keep the time service on: `w32tm /query /status`, `w32tm /resync`.

## GitHub Actions mode (no server, paper only)

Workflow: `.github/workflows/live_daemon.yaml`. Use it to paper-trade without owning a
machine; prefer the VPS for anything long-running or live — it has no handoff gaps,
no cron jitter, and its own IP for SEC. Actions mode is **paper only**: the workflow
forces `PAPER_MODE=true` and never sets `LIVE_TRADING_CONFIRMED`.

**Repo secrets** (Settings → Secrets and variables → Actions): `ALPACA_API_KEY`,
`ALPACA_SECRET_KEY` (paper pair), `SEC_USER_AGENT` (`"CleanInsider you@email.com"`),
`NTFY_TOPIC`, `STATE_ENCRYPTION_KEY`; optional `NTFY_SERVER` (default
`https://ntfy.sh`) and `NTFY_TOKEN`. See *Public repo* below.
**ntfy is the primary alert channel** here — the daemon sends its alerts to it, and
the workflow posts a high-priority ntfy message if a session fails or times out.
Without `NTFY_TOPIC` you only see failures in the Actions tab / GitHub e-mail.

**Self-chaining (cron fallback).** GitHub cron is best-effort (new schedules have
stayed silent for hours). After a clean exit, a session checks
`run_live.py chain-due` (trading day, before the 20:05 ET report, session ≥ 20 min).
It dispatches its own workflow again only if no other run of that workflow is
queued or running. Lease refusals and crashes never chain. All runs of one variant share
a single concurrency group (`live-daemon` / `live-daemon-b`). Chaining keeps a
trading day covered once *any* session has started. The first session of the day still
needs a trigger from outside.

**External triggers (required).** Do not rely on GitHub's cron for this repository: it
fired 14 times in the first week and not at all on 2026-12-07, so the daemon missed the
open and the watchdog, which ran on the same cron, never alerted. Use an external
scheduler (cron-job.org or similar) that POSTs `workflow_dispatch` with a fine-grained
token (this repository only, Actions: read and write):

```
POST https://api.github.com/repos/<owner>/<repo>/actions/workflows/<file>/dispatches
Authorization: Bearer <token>      Accept: application/vnd.github+json
{"ref": "main"}
```

| Job | `<file>` | Schedule (timezone **America/New_York**, Mon–Fri) |
|---|---|---|
| Start the day | `live_daemon.yaml` | 05:40 |
| Watchdog | `live_watchdog.yaml` | every 30 min, 06:00–20:00 |

Set the timezone on each job. A job left on the account's local timezone fires at the
wrong hour: 05:40 Berlin is 23:40 ET the evening before, the session sees a non-trading
day, exits at once and does not chain.

The watchdog job is what makes the setup self-healing. On a coverage gap it alerts
(ntfy) and dispatches `live_daemon.yaml` itself, unless a session is already queued or
running. A missed 05:40 start is therefore repaired at 06:00, and a session that dies
mid-day is replaced within 30–40 minutes. The token stays in the scheduler only: never
in the repository, the chat or an issue.

### Public repo: what is world-readable and how it is protected

The GitHub repository is **public**. Everything a workflow writes to it (branches,
job logs, artifacts) can be read by anyone, and an ntfy topic can be read by anyone
who knows its name. The daemon is hardened for that:

| Surface | What is published | Protection |
|---|---|---|
| `live-state` branch | `live.db` (positions, orders, equity history) | AES-256-GCM with `STATE_ENCRYPTION_KEY`; without the key the daemon **refuses to start** (CRITICAL alert, exit 4); a wrong key or a tampered snapshot also aborts startup — it never starts fresh |
| `live-control` branch | kill flag + **reason code** (`max_drawdown`, `prereg_stop_edge_N40`, …), flatten request id, lease holder id + expiry, safe actor ids, timestamps | no equity, symbols or amounts; generic commit messages |
| Actions job log | coarse lines only: `live.status` (started / heartbeat counts / stopped), WARNING+ as static templates, exception **types** | arguments, extra fields and tracebacks never reach stdout/stderr; the SEC UA and ntfy server/topic are `::add-mask::`ed (repo secrets are masked by GitHub) |
| Actions artifact | `live-logs.tar.gz.enc` (full JSON logs) | sealed with the same key (`run_live.py seal-logs`); nothing is uploaded if sealing fails |
| ntfy | alerts | `alerts.redact_amounts: true` (default): `$` amounts, equity/cash/P&L, quantities → `***`; percentages, returns, counts, prices and symbols stay |
| Cloudflare Workers KV (optional dashboard) | snapshot JSON (status, account, positions, trades, prereg/shadow stats, funnel, alert titles) | **not in GitHub at all**: your private KV namespace, served only behind Cloudflare Access + the function's own JWT check; no credentials in it. See `deploy/README_DASHBOARD.md` |

**Repo secrets to set** (Settings → Secrets and variables → Actions):

| Secret | Value |
|---|---|
| `ALPACA_API_KEY` | paper key id |
| `ALPACA_SECRET_KEY` | paper secret |
| `NTFY_TOPIC` | long random topic name |
| `SEC_USER_AGENT` | `"CleanInsider <contact e-mail>"` (SEC requires a real contact) |
| `STATE_ENCRYPTION_KEY` | output of `python run_live.py gen-state-key` |

Optional: `NTFY_SERVER`, `NTFY_TOKEN`; for the private web dashboard
`CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_KV_NAMESPACE_ID`
(`deploy/README_DASHBOARD.md`; without them the daemon skips the dashboard push).

Key handling:
- Generate once: `python run_live.py gen-state-key`. Store it as the repo secret
  **and** in a password manager — without it the snapshot cannot be restored.
- Inspect the state locally: `git fetch origin live-state && git show
  origin/live-state:live.db > live.db.enc && python run_live.py decrypt --in
  live.db.enc --out live.plain.db` (with `STATE_ENCRYPTION_KEY` in your env).
  Logs: download the artifact, then `python run_live.py decrypt --in
  live-logs.tar.gz.enc --out logs.tar.gz`.
- Rotation is not automated; keep the key stable. If it leaks: disable the
  workflow, `flatten`, decrypt and archive the snapshot locally (it holds the
  forward-test history), delete the `live-state` branch, set the new secret and
  re-enable (fresh state). Never push a decrypted snapshot. The watchdog
  (`--check-state`) alerts on a missing/mismatched key before the next session
  refuses to start.
- Migration: an existing plaintext `live-state` snapshot is restored once and
  replaced encrypted on the first push. GitHub keeps the old plaintext commit
  reachable by SHA for a while; if it held real data, contact GitHub support
  to purge it, and rotate the paper keys if in doubt.
- `state_sync.require_encryption: false` disables the requirement — only for a
  private remote.
- Use a handle, not your real name, for `reset-kill-switch --by` (it is
  published as a safe token on `live-control`).

**Schedule.** Runners live at most 6 h, so the day is covered by three weekday
sessions of ≤ 5h45m (`--max-runtime`). The workflow also passes
`--exit-when-done`, so a session exits right after the 20:05 ET daily report
(and immediately on market holidays) instead of idling until its max runtime.
Cron is UTC and ignores DST:

| Cron (UTC) | Session (UTC) | EDT (UTC−4) | EST (UTC−5) |
|---|---|---|---|
| `40 9 * * 1-5` | 09:40 → ~15:25 | 05:40 → 11:25 | 04:40 → 10:25 |
| `20 15 * * 1-5` | ~15:25 → ~21:10 | 11:25 → 17:10 | 10:25 → 16:10 |
| `0 21 * * 1-5` | ~21:10 → ~03:00 | 17:10 → 23:00 | 16:10 → 22:00 |

Together that covers 05:45–20:15 ET in both seasons (polling is 06:00–20:00 ET). The
third session fires Mon–Fri evening UTC, i.e. the same ET trading day.
`workflow_dispatch` starts a session by hand (input `max_runtime`, e.g. `30m` for a
smoke test).

**State persistence.** Each job is a fresh VM. The daemon pulls `live.db` from the
orphan branch `live-state` before opening the store, and every
`state_sync.push_interval_min` plus on exit commits a consistent, **encrypted**
SQLite snapshot there (git plumbing only — never touches your checkout) as a single parentless
commit, so the branch stays one file deep. Pushes are compare-and-swap
(`--force-with-lease=refs/heads/live-state:<sha pulled>`, empty on the very first
push): a snapshot only replaces the exact commit this session restored. Failures
are **not** silently ignored any more:
- the pull returns "fresh start" only when `live-state` does not exist; a fetch
  error, a branch without `live.db`, a snapshot that cannot be decrypted, or a
  file that is not SQLite aborts the session (it never starts empty and later overwrites the real state);
- if another writer moved the branch since the pull (overlapping session, manual
  push), the push fails with a conflict and the daemon stops rather than overwrite
  it. A push whose response was lost but that actually landed counts as success.
Don't merge or edit `live-state`. Side benefit: those commits keep the repo
"active", so GitHub doesn't auto-disable the scheduled workflow after 60 days
without repository activity.

**Control plane (`live-control`).** The kill switch, flatten requests and the
instance lease are deliberately **not** in `live.db` (a per-session copy): they live
in `control.json` on the orphan branch `live-control` (VPS/Docker/local:
`state/control.json` next to the DB, shared by CLI and daemon). Every change is a
compare-and-swap push that is retried on a lost race, so concurrent writers never
clobber each other. `python run_live.py reset-kill-switch` and `python run_live.py
flatten` write the control plane, so they work from any machine with push access
(with `STATE_SYNC_BACKEND=git` set, run from a clone of the repo); the running
daemon polls it every `state_sync.control_poll_s` (60 s) and applies them within
about a minute. Inspect it with `git fetch origin live-control && git show
origin/live-control:control.json`. Don't hand-edit unless the daemon is stopped.

**Lease and handoff.** The session holds a lease (`holder`, `expires_at`) in the
control plane, renewed while it runs and valid `lease_ttl_s` (180 s); a second
daemon waits up to `lease_wait_s` for it to be released or to expire and otherwise
refuses to start. That lease — not the workflow concurrency group — is the real
cross-host mutual exclusion. Scheduled sessions share `concurrency: live-daemon`
(no cancel), so the next one queues until the previous exits and pushes its
state. A manual `workflow_dispatch` runs in its own group `live-daemon-manual`
because GitHub keeps only one *pending* run per group and a manual run would
otherwise replace a queued scheduled session; if it overlaps a live session, the
lease makes it wait/refuse. Expect a ~1–2 min gap per handoff (runner boot, pip
install, state pull); filings in the gap are caught up on start, but a signal whose
acceptance + 10 min entry window has passed is skipped (`stale`).

**Coverage watchdog.** `.github/workflows/live_watchdog.yaml` runs
`scripts/control_watchdog.py --config config/live.yaml --alert --check-state` every
30 min on
weekdays (cron `*/30 10-23 * * 1-5` and `*/30 0-1 * * 2-6`, UTC). Inside the poll
window (06:00–20:00 ET) on NYSE trading days it exits 1 and sends a CRITICAL ntfy
alert ("coverage gap: no live daemon holds the lease") when the lease is missing or
expired for more than 10 min (`--grace-min`); a lease released cleanly within the
grace period counts as a handoff, not a gap. It also alerts if the control plane
cannot be read, and (`--check-state`) if the `live-state` snapshot is plaintext
or does not open with `STATE_ENCRYPTION_KEY`. It prints one JSON status line and
needs only `contents: read`.
On a VPS you can run the same script from cron against `state/control.json`.

**Caveats.**
- Scheduled runs can start several minutes late (sometimes more at busy times); the
  session then just shifts and the next one queues behind it.
- Cost: ≈ 14.5–17 h/day × ~21 trading days ≈ 18–21k runner-minutes/month. Free only
  on **public** repos; a private repo's free tier is 2,000 min/month — budget it.
- Runners share IP ranges with other users, so SEC rate limiting/403s are more
  likely than from a VPS; a correct `SEC_USER_AGENT` is mandatory.
- Logs: each session uploads `logs/live/` only as the encrypted
  `live-logs.tar.gz.enc` artifact (kept 14 days); the job log itself is coarse.

## Healthcheck reference

```
python scripts/healthcheck.py --db state/live.db --max-age-seconds 180 [--component daemon] [--alert]
```

Exit 0 = heartbeat fresh, 1 = stale / missing / DB missing or unreadable. Prints one JSON
line, e.g. `{"ok": false, "status": "stale", "age_s": 412.3, ...}`. Statuses:
`fresh`, `stale`, `missing_db`, `missing_heartbeat`, `db_error`, `bad_timestamp`,
`future_timestamp`. Stdlib only, except `--alert` (which imports `src.live.notify`).

## Troubleshooting

**Heartbeat stale.** Check the process is running (`docker compose ps` / Task Manager).
Look at the tail of `logs/live/` for the last error. If the process is alive but the
heartbeat is old, the loop is hung (network call without timeout, DB lock) — restart it
and report the last log lines. `missing_db` usually means the healthcheck `--db` path
differs from the config's state path, or the bind mount is wrong.

**Kill switch tripped.** You get a CRITICAL alert with the reason. New entries stop.
Read `status` and the logs, check the Alpaca dashboard matches the DB, fix the cause,
then `reset-kill-switch --by <name>`. Don't reset blindly — it tripped to protect capital.
The reset rebases the drawdown high-water mark to current equity (otherwise a
drawdown trip would re-fire immediately); the full drawdown limit applies again
from that new base.

**Circuit breaker open.** Repeated failures against an external service (SEC, Alpaca)
pause calls to it for a cooldown. Usually SEC throttling (check `sec.user_agent`, stay
under 10 req/s) or an Alpaca outage (status.alpaca.markets). It closes by itself once
calls succeed; persistent trips mean bad keys, wrong account (paper vs live), or a
blocked IP.

**Clock skew.** Trading windows, heartbeats and order timestamps assume a synced clock.
`future_timestamp` from the healthcheck means the writer's clock is ahead of the
checker's. Fix NTP (`timedatectl set-ntp true` / `w32tm /resync`); in Docker the container
uses the host clock.

**Permission denied on `state/` or `logs/` (Docker).** The container runs as
`APP_UID:APP_GID` (default 1000). Rebuild with your IDs (`APP_UID=$(id -u) ...`) or
`sudo chown -R 1000:1000 state logs`.

**No alerts arriving.** Look for `alert channel ... failed` ERROR lines in the logs. Test
quickly by running the healthcheck with a wrong `--db` path and `--alert`.

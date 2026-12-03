# CleanInsider Live Daemon — Operator Guide

## What it does

`run_live.py` is an always-on daemon that:

1. Polls the SEC EDGAR Form 4 feed every 15 s, 06:00–20:00 ET on NYSE trading days
   (idles overnight/weekends, still writing a heartbeat at least every 60 s).
2. Filters insider purchases with the validated strategy and sizes positions.
3. Trades on Alpaca — **paper account by default**.
4. Keeps all state in SQLite (WAL) at `state/live.db` (path set in config) and writes
   JSON-lines logs to `logs/live/`.
5. Pushes alerts (fills, errors, kill switch, daily summary) to ntfy / email / Telegram.

Subcommands (all take `--config config/live.yaml`):

| Command | Purpose |
|---|---|
| `run` | Start the daemon (foreground; handles SIGTERM / Ctrl+C gracefully) |
| `status` | Print positions, kill-switch state, last heartbeat |
| `reset-kill-switch` | Clear a tripped kill switch (after you understand why it tripped) |
| `replay --from YYYY-MM-DD --to YYYY-MM-DD` | Dry-run the pipeline over past filings (no orders) |
| `flatten --yes-i-really-mean-it` | Close every open position (emergency exit) |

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
docker compose exec cleaninsider-live python run_live.py reset-kill-switch --config config/live.yaml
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
pip install -r requirements-live.txt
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
`NTFY_TOPIC`; optional `NTFY_SERVER` (default `https://ntfy.sh`) and `NTFY_TOKEN`.
**ntfy is the primary alert channel** here — the daemon sends its alerts to it, and
the workflow posts a high-priority ntfy message if a session fails or times out.
Without `NTFY_TOPIC` you only see failures in the Actions tab / GitHub e-mail.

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
`state_sync.push_interval_min` plus on exit commits a consistent SQLite snapshot
there (git plumbing only — never touches your checkout) and **force-pushes** a
single parentless commit, so the branch stays one file deep. Losing it is not fatal:
on start the daemon reconciles positions/orders with Alpaca. Don't merge or edit
`live-state`. Side benefit: those commits keep the repo "active", so GitHub doesn't
auto-disable the scheduled workflow after 60 days without repository activity.

**Handoff.** `concurrency: live-daemon` (no cancel) makes a new session queue until
the previous one exits and pushes its state; the store lease (`lease_ttl_s`,
`lease_wait_s`) guards against any overlap that slips through. Expect a ~1–2 min gap
per handoff (runner boot, pip install, state pull); filings in the gap are caught up
on start, but signals older than `max_entry_delay_minutes` are skipped.

**Caveats.**
- Scheduled runs can start several minutes late (sometimes more at busy times); the
  session then just shifts and the next one queues behind it.
- Cost: ≈ 14.5–17 h/day × ~21 trading days ≈ 18–21k runner-minutes/month. Free only
  on **public** repos; a private repo's free tier is 2,000 min/month — budget it.
- Runners share IP ranges with other users, so SEC rate limiting/403s are more
  likely than from a VPS; a correct `SEC_USER_AGENT` is mandatory.
- Logs: each session uploads `logs/live/` as an artifact (kept 14 days).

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
then `reset-kill-switch`. Don't reset blindly — it tripped to protect capital.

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

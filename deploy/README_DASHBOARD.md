# Private dashboard (Cloudflare Pages + Workers KV + Access)

A private web page you can open on your phone or desktop. It summarises the live
paper-trading bot: whether the daemon is running, the kill switch, the account and its
equity curve, open positions, the pre-registered test, the shadow variants B/C,
today's filing funnel, recent events and trades, and recent alerts. It replaces the
v1 Google Drive ledger.

```
GitHub Actions session (variant A daemon)
  └─ every 5 min + after the daily report + at shutdown
       PUT snapshot JSON ──► Cloudflare Workers KV  (key snapshot:A, private)
                                     ▲
phone / desktop ──► Cloudflare Access (e-mail PIN login)
                      └─► Pages site: static page + /api/snapshot function
                                     (checks the Access JWT again, reads KV)
```

Code: `src/live/dashboard.py` (snapshot + push), `dashboard/` (Pages app),
`.github/workflows/dashboard_deploy.yaml` (deploy). Everything runs on Cloudflare's free
plans.

## What leaves GitHub, and how it is protected

| Data | Where it goes | Protection |
|---|---|---|
| Snapshot JSON: status, equity, cash, positions, orders, trades, prereg/shadow stats, funnel counts, insider events, alert **titles** | Workers KV (your account only) | Written with your API token. It is read only through the Pages function, which sits behind Cloudflare Access **and** checks the Access JWT itself (RS256 signature, issuer, AUD tag, expiry). If Access were misconfigured, `/api/snapshot` would still answer `401`. `Cache-Control: no-store`. |
| Static page (HTML/JS/CSS, no data) | Pages | Behind Access too. Strict CSP: no external scripts or CDNs. |

The snapshot **never** contains credentials: no Alpaca keys, ntfy topic or token, state
encryption key, SEC user agent or e-mail, or Cloudflare token or ids. The builder never
reads them, and as a second layer `scrub()` replaces any such env value found in a
free-text field. Alert **bodies** are not included. Nothing dashboard-related goes to
the public repo, the Actions log (it prints only static warning templates) or artifacts.
The KV namespace id is injected at deploy time from a secret. `wrangler.toml` holds only
a placeholder.

**Trading is never affected.** The push runs in a background thread with a 10 s timeout,
with at most one push in flight. It never fetches market data: prereg and shadow numbers
come from the per-trade records the daily report already caches. Push failures are
logged and alerted at most once per ET day ("Dashboard push failing"). They do **not**
count toward the circuit breaker. Without the three `CLOUDFLARE_*` env vars the daemon
skips the push silently.

## Setup, step by step (about 20 minutes)

### 1. Cloudflare account (free)
1. Sign up at <https://dash.cloudflare.com/sign-up> and verify your e-mail. You do not
   need a domain.
2. Copy your **Account ID**: Cloudflare dashboard → *Workers & Pages*. The Account ID is
   in the right-hand column (or under *Account home* → ⋯ next to the account →
   *Copy account ID*).

### 2. KV namespace (where the snapshot is stored)
1. Dashboard → *Storage & databases* → *Workers KV* → *Create* (namespace).
2. Name it `cleaninsider-dashboard`, then *Create*.
3. Copy the namespace **ID**, a 32-character hex string.

### 3. API token (least privilege)
1. Dashboard → your profile icon → *My Profile* → *API Tokens* → *Create Token* →
   *Create Custom Token*.
2. Name: `cleaninsider-dashboard`.
3. Permissions. Exactly these two, both **Account**-scoped:
   - Account · **Workers KV Storage** · **Edit** (the daemon writes the snapshot)
   - Account · **Cloudflare Pages** · **Edit** (the workflow deploys the site)
4. Account Resources: *Include* → your account. Leave client IP filtering empty (GitHub
   runner IPs change). An expiry date is optional, but you will have to renew the token
   when it expires.
5. *Continue to summary* → *Create Token*. Copy the token. It is shown only once.

### 4. GitHub repository secrets
Repo → *Settings* → *Secrets and variables* → *Actions* → *New repository secret*:

| Secret | Value |
|---|---|
| `CLOUDFLARE_API_TOKEN` | the token from step 3 |
| `CLOUDFLARE_ACCOUNT_ID` | the Account ID from step 1 |
| `CLOUDFLARE_KV_NAMESPACE_ID` | the namespace ID from step 2 |

Optional: under the *Variables* tab, set `CLOUDFLARE_PAGES_PROJECT` to a project name
(lowercase letters, digits and dashes; default `cleaninsider-dashboard`). The site URL
is usually `https://<project>.pages.dev`. If that subdomain is already taken globally,
Cloudflare adds a random suffix. The real URL is shown on the project's page under
*Workers & Pages*. Use that hostname wherever this guide says `<project>.pages.dev`.

### 5. Create and deploy the Pages project
1. Merge the dashboard branch into `main`. Or, once it is on `main`, go to *Actions* →
   *Dashboard deploy (Cloudflare Pages)* → *Run workflow*.
2. On the first run the workflow creates the Pages project, then deploys it. When the run
   is green, the site is at `https://<project>.pages.dev`.
3. At this stage `/api/snapshot` correctly answers `401`, because Access is not set up
   yet.

### 6. Cloudflare Zero Trust (free) → Access in front of the site
1. Dashboard → *Zero Trust*. On first use, choose a **team name**, for example
   `ci-yourhandle`. Your team domain is then `<team>.cloudflareaccess.com`. Select the
   **Free** plan (up to 50 users, $0; Cloudflare may ask for a payment method anyway).
2. Login method: *Settings* → *Authentication* → *Login methods*. **One-time PIN** is
   on by default; leave it on.
3. Protect **both** the production hostname `<project>.pages.dev` **and** the preview
   deployments `*.<project>.pages.dev`. Cloudflare's documented way to do this for
   `pages.dev` is:
   1. *Workers & Pages* → your project → *Settings* → *General* → **Enable access
      policy**. This creates an Access application for the previews
      (`*.<project>.pages.dev`).
   2. Click *Manage* on that policy. In Zero Trust → *Access* → *Applications*, open the
      application → *Configure*. Under *Public hostname*, **delete the `*` from the
      subdomain** so it covers `<project>.pages.dev` itself. Rename the application to
      something like `cleaninsider (production)`, then *Save*.
   3. Back in the Pages project → *Settings* → *General*, click **Enable access policy**
      again. This creates a second application for `*.<project>.pages.dev`.
   4. You now have two Access applications. If the Zero Trust UI lets you add both
      hostnames (`<project>.pages.dev` and `*.<project>.pages.dev`) to **one**
      self-hosted application, that also works and gives you a single AUD tag.
4. In **each** application, open *Policies* and make sure the only policy is:
   - Action **Allow**
   - Include → **Emails** → *your own e-mail address*

   Remove any rule such as "Everyone" or a broad e-mail domain. Session duration: 24 h
   or 1 week, as you prefer.
5. Copy each application's **Application Audience (AUD) Tag**: application → *Overview*
   (or *Configure* → *Basic information*). It is a 64-character hex string.

### 7. Give the function its Access settings (`dashboard/wrangler.toml`)
`dashboard/wrangler.toml` is the Pages project's source of truth, so text variables set
in the Cloudflare dashboard are dropped on deploy. Set both values in its `[vars]`
section and commit:
- `ACCESS_TEAM` = your team name, e.g. `patient-moon-6d03`. It appears in the Access
  login redirect URL `https://<team>.cloudflareaccess.com/...`.
- `ACCESS_AUDIENCES` = the AUD tag of the application protecting `<project>.pages.dev`.
  Add more tags comma-separated if needed.

Neither is a credential: the team name is public in every login redirect, and the AUD
tag only names the application inside the signed token. The deploy workflow runs on
push. Do **not** also create dashboard variables with these names: a name used as both a
var and a secret makes the deploy fail.

### 8. Verify
1. Open `https://<project>.pages.dev` in a private browser window. You should get the
   Cloudflare Access login page, **not** the dashboard.
2. Enter your e-mail address, then the PIN you receive by e-mail. The dashboard opens.
3. Until the daemon pushes its first snapshot, it shows "No snapshot has been pushed
   yet". The next live-daemon session pushes within about 5 minutes of starting (06:00–20:15 ET on trading
   days). To push one immediately from your machine, first decrypt the state
   (README_LIVE → *Key handling*). Then, with the three `CLOUDFLARE_*` values in your
   env, run:
   `python run_live.py dashboard-snapshot --db live.plain.db --push`
4. Security spot checks:
   - `curl -sI https://<project>.pages.dev/api/snapshot` should give a redirect to
     `<team>.cloudflareaccess.com` (Access). It must never return JSON.
   - A preview URL (`https://<hash>.<project>.pages.dev`) should also ask for the PIN.
   - In the Pages project → *Deployments* → *Functions* (real-time logs), a request
     without a valid JWT shows status 401.
5. Add the page to your phone's home screen.

## Reading the page
- **Data age** (header) is the time since the daemon built the snapshot. A warning
  banner appears if it is older than 15 min during regular market hours. Outside the
  daemon's hours (about 06:00–20:15 ET on trading days) an old snapshot is expected.
  "Session ended" means the last session shut down cleanly.
- **Pre-registered test** and **shadow B/C** are refreshed by the daily report at
  20:05 ET. Trades whose bars are not cached yet count as "awaiting data".
- **vs SPY** is per closed trade, with SPY measured over the identical holding window,
  the same way the pre-registered tracker scores trades. It is not a daily SPY curve,
  because the daemon fetches no extra market data for the dashboard.
- Variant B (if ever activated) would push `snapshot:B` only if you pass the
  `CLOUDFLARE_*` secrets to `live_daemon_b.yaml`, which is not done today.
  `/api/snapshot?variant=B` would then serve it.

## Local preview (no Cloudflare needed)
```powershell
python -m http.server 8765 --directory dashboard
# open http://localhost:8765/public/index.html?src=../sample/snapshot.json  (synthetic data)
python run_live.py dashboard-snapshot --db live.plain.db --out dashboard/sample/mine.local.json
# open ...?src=../sample/mine.local.json   (real data: *.json is git-ignored; never commit it)
node --test "dashboard/test/*.test.mjs"   # Access JWT check tests
```

## Limits and cost
Everything here is free. The KV free plan allows 1,000 writes per day. A push every
300 s over a ~14.5 h session day is about 175 writes. Pages Functions requests count
against the Workers free tier of 100,000 per day. Zero Trust Free covers 50 users. If
you lower `dashboard.push_interval_s` (minimum 60), keep the daily writes under 1,000.

## Configuration (`src/live/config.py`, section `dashboard:`)
All keys are optional. The defaults are not in `config/live.yaml`.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Master switch. It does nothing without the env secrets. |
| `push_interval_s` | `300` | Periodic push interval (≥ 60) |
| `timeout_s` | `10` | HTTP timeout per push |
| `key_prefix` | `snapshot` | KV key `<prefix>:<variant>` |
| `alert_after_failures` | `3` | Consecutive failures before the (once per ET day) alert |
| `max_events` / `max_closed_trades` | `30` / `50` | List lengths |

## Troubleshooting
- **"Dashboard push failing" alert.** The token is expired, revoked or missing the KV
  Edit permission, or the account or namespace id is wrong. The alert body shows the
  HTTP code only.
- **The page says "Not signed in".** Your Access session expired. Reload the page to log
  in again.
- **401 even after login.** Open `/api/snapshot` while logged in to see the reason code.
  `config` means `ACCESS_TEAM` / `ACCESS_AUDIENCES` are missing or malformed in
  `wrangler.toml`. `aud` means the tag is not the one for the app protecting this
  hostname. `iss` or `unknown_key` means the wrong team name.
- **The deploy fails with "project not found".** The create step could not create the
  project, usually because the token lacks *Cloudflare Pages · Edit*. Fix the token, or
  create the project once by hand: *Workers & Pages* → *Create* → *Pages* → *Direct
  upload*, using the same name as `CLOUDFLARE_PAGES_PROJECT`.
- **Rotating the token.** Create a new token (step 3), update the GitHub secret, then
  delete the old token.

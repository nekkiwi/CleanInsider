"""Typed configuration for the v2 live daemon (YAML at ``config/live.yaml``).

Every strategy/risk/execution parameter lives here so research outcomes change
CONFIG, not code. Secrets never live in YAML: Alpaca keys come from the
environment. Live (non-paper) trading needs two keys: ``paper: false`` in YAML
AND env ``LIVE_TRADING_CONFIRMED=yes``.
"""

from __future__ import annotations

import os
from datetime import time
from pathlib import Path
from typing import Literal, Mapping, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.live.edgar_feed import DEFAULT_FEED_URL

DEFAULT_CONFIG_PATH = Path("config/live.yaml")
LIVE_CONFIRM_ENV = "LIVE_TRADING_CONFIRMED"
# Variant A (the original pre-registered test) keeps every legacy default:
# order-id prefix, state/control branches, DB path and Alpaca env names.
DEFAULT_VARIANT = "A"
COID_PREFIX_DEFAULT = "ci2"


class LiveTradingNotConfirmed(RuntimeError):
    """Raised when paper=false but the env confirmation key is missing."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SecConfig(_Strict):
    user_agent: str = "CleanInsiderBot admin@example.com"
    feed_url: str = DEFAULT_FEED_URL
    poll_interval_s: float = Field(15.0, ge=5.0)
    max_requests_per_s: float = Field(8.0, gt=0, le=10.0)
    # None: poll every poll_interval_s counted from the previous poll. A number:
    # poll on wall-clock slots (epoch - offset) // poll_interval_s, so two
    # instances with different offsets never hit EDGAR in the same second.
    poll_offset_s: Optional[float] = Field(None, ge=0)

    @field_validator("user_agent")
    @classmethod
    def _ua_has_contact(cls, v: str) -> str:
        if "@" not in v or len(v.split()) < 2:
            raise ValueError("sec.user_agent must be '<AppName> <contact email>'")
        return v

    @model_validator(mode="after")
    def _offset_inside_interval(self) -> "SecConfig":
        if (
            self.poll_offset_s is not None
            and self.poll_offset_s >= self.poll_interval_s
        ):
            raise ValueError("sec.poll_offset_s must be < sec.poll_interval_s")
        return self


class UniverseConfig(_Strict):
    # Both computed from RAW (unadjusted) daily bars dated strictly before the
    # filing's acceptance date, over the last ``adv_lookback_days`` exchange
    # sessions (calendar-aligned, as in research ``DailyPanel.liquidity_before``).
    min_price: float = Field(10.0, ge=0)
    min_median_dollar_volume: float = Field(5_000_000.0, ge=0)
    adv_lookback_days: int = Field(20, ge=1, le=252)
    # sessions in the window that must have a bar (research: 15 of 20)
    min_valid_bars: int = Field(15, ge=1)
    # last close must come from the session right before the acceptance date
    require_prior_session_bar: bool = True
    # daily $-volume = volume x close (pre-registration text) or x VWAP (what
    # the research build used; falls back to close when VWAP is missing)
    dollar_volume_price: Literal["close", "vwap"] = "close"


class StrategyConfig(_Strict):
    universe: UniverseConfig = UniverseConfig()
    # Roles the FILER must hold (any of). Empty list = no role filter.
    roles: list[Literal["CEO", "CFO", "COO", "PRES", "DIR", "TENPCT", "OFFICER"]] = [
        "CEO",
        "CFO",
    ]
    cluster_window_days: int = Field(30, ge=1)
    # Distinct insiders buying the same issuer inside the window, point-in-time,
    # INCLUDING the current filer. 1 disables the cluster rule.
    min_cluster_insiders: int = Field(2, ge=1)
    # Total open-market purchase value of the filing (sum of code-P rows).
    min_transaction_value: float = Field(0.0, ge=0)
    exclude_10b5_1: bool = True
    # immediate: enter now if tradable, else at the next open;
    # next_open: always the next regular open;
    # on_detection (pre-registered): only filings ACCEPTED inside the regular
    #   session window (open .. close - last_acceptance_before_close_min) are
    #   traded, immediately, until acceptance + execution.cancel_unfilled_after_min.
    entry_mode: Literal["immediate", "next_open", "on_detection"] = "immediate"
    allow_extended_hours: bool = False
    # on_detection: acceptance must be strictly before close minus this many
    # minutes (10 -> 15:49:59 ET is the last tradable acceptance; 12:49:59 on
    # early-close days).
    last_acceptance_before_close_min: int = Field(10, ge=0, le=120)
    # An "immediate" signal older than this (acceptance -> processing) is
    # skipped, e.g. filings caught up after a restart.
    max_entry_delay_minutes: float = Field(30.0, gt=0)
    hold_days: int = Field(5, ge=1)
    take_profit: Optional[float] = Field(0.05, gt=0)
    stop_loss: Optional[float] = Field(-0.05, lt=0)
    # Trading days per ticker. Anchored on the last QUALIFYING filing (passed
    # every rule filter, any session, filled or not, itself not in cooldown),
    # exactly like research ``dedupe_trading_days``.
    cooldown_days: int = Field(5, ge=0)

    @model_validator(mode="after")
    def _tp_sl_pair(self) -> "StrategyConfig":
        # The OCO needs both legs; one null would silently disable ALL
        # protection, so require both or neither (neither = time exit only).
        if (self.take_profit is None) != (self.stop_loss is None):
            raise ValueError("take_profit and stop_loss must both be set or both null")
        return self

    @property
    def protection_enabled(self) -> bool:
        return self.take_profit is not None and self.stop_loss is not None


class RiskConfig(_Strict):
    per_name_pct: float = Field(0.05, gt=0, le=0.25)
    max_positions: int = Field(10, ge=1)
    max_gross_exposure: float = Field(1.0, gt=0, le=1.0)
    daily_loss_limit_pct: float = Field(0.03, gt=0, lt=1)
    max_drawdown_pct: float = Field(0.15, gt=0, lt=1)
    max_orders_per_day: int = Field(10, ge=1)
    flatten_on_kill: bool = False
    circuit_breaker_errors: int = Field(5, ge=1)
    circuit_breaker_window_s: float = Field(300.0, gt=0)
    circuit_breaker_cooldown_s: float = Field(900.0, gt=0)


class ExecutionConfig(_Strict):
    exit_protection: Literal["oco_after_fill", "bracket", "none"] = "oco_after_fill"
    limit_buffer_bps: float = Field(20.0, ge=0)
    max_buffer_bps: float = Field(50.0, ge=0)
    max_spread_pct: float = Field(0.02, gt=0)
    max_quote_age_s: float = Field(30.0, gt=0)
    max_trade_age_s: float = Field(120.0, gt=0)
    max_bar_age_s: float = Field(180.0, gt=0)
    # Give up on a signal if no usable price appears within this window.
    quote_wait_s: float = Field(120.0, ge=0)
    cancel_unfilled_after_min: float = Field(10.0, gt=0)
    # the cancel clock starts at EDGAR acceptance (pre-registered) or at submit
    cancel_anchor: Literal["acceptance", "submission"] = "submission"
    exit_minutes_before_close: int = Field(10, ge=1, le=120)
    reconcile_interval_min: float = Field(5.0, gt=0)
    order_sync_interval_s: float = Field(15.0, gt=0)
    orphan_lookback_days: int = Field(45, ge=1)
    # Every order id is "<prefix>-<accession digits>-<purpose><attempt>";
    # reconcile adopts / cancels ONLY ids with this exact prefix, so instances
    # with different prefixes never touch each other's orders or positions.
    client_order_id_prefix: str = Field(COID_PREFIX_DEFAULT, pattern=r"^[a-z0-9]{2,8}$")

    @model_validator(mode="after")
    def _buffer_cap(self) -> "ExecutionConfig":
        if self.limit_buffer_bps > self.max_buffer_bps:
            raise ValueError("limit_buffer_bps must be <= max_buffer_bps")
        return self


class CashSweepConfig(_Strict):
    """Idle cash -> T-bill ETF. Cash management only: never touches the
    pre-registered signal/sizing; strategy entries never wait for a sweep."""

    enabled: bool = False
    # first symbol with a usable quote is bought; any held one is sold
    symbols: list[str] = ["SGOV", "BIL"]
    # settled-cash buffer kept free for entries (fraction of total equity);
    # 0.15 = 1.5 strategy slots, so an entry never needs a sweep sale first
    cash_buffer_pct: float = Field(0.15, ge=0.0, le=1.0)
    # sweep IN only if free cash > buffer + this (fraction of equity)
    sweep_in_hysteresis_pct: float = Field(0.05, ge=0.0, le=1.0)
    min_sweep_usd: float = Field(500.0, ge=0)
    # ET time on a normal day; on early closes the same offset before the close
    sweep_in_time: time = time(15, 45)
    # marketable limit: ask + buffer (buy) / bid - buffer (sell), capped
    limit_buffer_bps: float = Field(5.0, ge=0, le=25)
    max_spread_pct: float = Field(0.003, gt=0)
    max_quote_age_s: float = Field(60.0, gt=0)
    # cancel a working sweep order after this long and re-plan
    order_ttl_s: float = Field(120.0, gt=0)
    check_interval_s: float = Field(15.0, ge=1)
    # kill switch: keep replenishing / sweeping in (entries stop regardless)
    sweep_when_killed: bool = True
    # rough yield estimate for the daily summary only (no trading effect)
    assumed_annual_yield: float = Field(0.04, ge=0, le=0.2)

    @field_validator("symbols")
    @classmethod
    def _symbols(cls, v: list[str]) -> list[str]:
        out = [s.strip().upper() for s in v if s and s.strip()]
        if not out:
            raise ValueError("cash_sweep.symbols must not be empty")
        return out


class ScheduleConfig(_Strict):
    poll_start: time = time(6, 0)
    poll_end: time = time(20, 0)
    daily_report: time = time(20, 5)
    idle_sleep_s: float = Field(30.0, gt=0)


class StorageConfig(_Strict):
    db_path: Path = Path("state/live.db")
    log_dir: Path = Path("logs/live")


class StateSyncConfig(_Strict):
    backend: Literal["none", "git"] = "none"
    git_branch: str = "live-state"
    git_remote: str = "origin"
    # Control plane (kill switch / flatten request / instance lease) lives
    # OUTSIDE the synced DB so CLI commands and other hosts reach the daemon.
    control_branch: str = "live-control"
    control_poll_s: float = Field(60.0, ge=10.0)
    repo_dir: Path = Path(".")
    push_interval_min: float = Field(10.0, gt=0)
    lease_ttl_s: float = Field(180.0, ge=30)
    lease_wait_s: float = Field(900.0, ge=0)
    # The GitHub repo is PUBLIC: the git backend seals the snapshot with
    # STATE_ENCRYPTION_KEY and refuses to run without it. Set false ONLY for a
    # private remote.
    require_encryption: bool = True


class AlertsConfig(_Strict):
    # ntfy topics are readable by anyone who knows the name: strip dollar
    # equity / cash / P&L / quantities from alerts (percentages, returns,
    # counts and symbols stay).
    redact_amounts: bool = True


class DashboardConfig(_Strict):
    """Private web dashboard feed (src/live/dashboard.py, dashboard/). Pushes
    a JSON snapshot to Cloudflare Workers KV; a silent no-op unless env
    CLOUDFLARE_API_TOKEN / CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_KV_NAMESPACE_ID
    are set. Never affects trading (background thread, short timeout)."""

    enabled: bool = True
    # KV free plan: 1,000 writes/day; 300 s over a ~14.5 h day is ~175
    push_interval_s: float = Field(300.0, ge=60.0)
    timeout_s: float = Field(10.0, gt=0, le=30.0)
    # KV key = "<key_prefix>:<variant>", e.g. snapshot:A
    key_prefix: str = Field("snapshot", pattern=r"^[a-z][a-z0-9_-]{0,31}$")
    # ntfy "dashboard push failing" after this many consecutive failures
    # (at most once per ET day)
    alert_after_failures: int = Field(3, ge=1)
    max_events: int = Field(30, ge=1, le=200)
    max_closed_trades: int = Field(50, ge=1, le=500)


class MonitoringConfig(_Strict):
    """Data-quality checks around the forward test (never change a trading
    decision): detection latency per filing (src/live/latency.py), a missed-
    filing audit against the EDGAR daily index (src/live/coverage.py) and
    paper fills vs historical SIP quotes / bars (src/live/fill_audit.py)."""

    # missed-filing audit: runs outside regular hours only, a few SEC requests
    # per step so the loop stays responsive
    coverage_enabled: bool = True
    coverage_step_interval_s: float = Field(20.0, ge=5.0)
    coverage_batch: int = Field(6, ge=1, le=50)
    coverage_lookback_days: int = Field(5, ge=1, le=30)
    # give up on a day whose index is still missing this many days later
    coverage_give_up_days: int = Field(4, ge=1)
    # SIP fill audit: only data >= 16 min old (free Alpaca plan)
    fill_audit_enabled: bool = True
    fill_audit_interval_s: float = Field(300.0, ge=60.0)
    fill_audit_delay_min: float = Field(16.0, ge=15.0)
    fill_audit_max_retries: int = Field(5, ge=1)
    # summaries in the daily report / dashboard look back this many days
    report_days: int = Field(20, ge=1, le=365)


_ENV_NAME = r"^[A-Z][A-Z0-9_]{0,63}$"


class AlpacaConfig(_Strict):
    """NAMES of the env vars holding this instance's Alpaca keys (the keys
    themselves never live in YAML)."""

    api_key_env: str = Field("ALPACA_API_KEY", pattern=_ENV_NAME)
    secret_key_env: str = Field("ALPACA_SECRET_KEY", pattern=_ENV_NAME)
    # Credentials of ANOTHER instance this one must not share an account with
    # (variant B -> variant A's env names). When both are set in the env, B
    # refuses to start if its account id equals the peer's. None = no check.
    peer_api_key_env: Optional[str] = Field(None, pattern=_ENV_NAME)
    peer_secret_key_env: Optional[str] = Field(None, pattern=_ENV_NAME)

    @model_validator(mode="after")
    def _peer_pair(self) -> "AlpacaConfig":
        if (self.peer_api_key_env is None) != (self.peer_secret_key_env is None):
            raise ValueError(
                "alpaca.peer_api_key_env / peer_secret_key_env: both or neither"
            )
        own = {self.api_key_env, self.secret_key_env}
        if len(own) != 2:
            raise ValueError("alpaca.api_key_env and secret_key_env must differ")
        if own & {self.peer_api_key_env, self.peer_secret_key_env}:
            raise ValueError("alpaca peer env names must differ from this instance's")
        return self

    @property
    def peer_check_enabled(self) -> bool:
        return self.peer_api_key_env is not None


class LiveConfig(_Strict):
    # Instance id of a strategy variant running side by side with others (own
    # account, branches, DB, order-id prefix, pre-registration). "A" = the
    # original test with every legacy default.
    variant: Literal["A", "B"] = DEFAULT_VARIANT
    paper: bool = True
    alpaca: AlpacaConfig = AlpacaConfig()
    sec: SecConfig = SecConfig()
    strategy: StrategyConfig = StrategyConfig()
    risk: RiskConfig = RiskConfig()
    execution: ExecutionConfig = ExecutionConfig()
    cash_sweep: CashSweepConfig = CashSweepConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    storage: StorageConfig = StorageConfig()
    state_sync: StateSyncConfig = StateSyncConfig()
    alerts: AlertsConfig = AlertsConfig()
    dashboard: DashboardConfig = DashboardConfig()
    monitoring: MonitoringConfig = MonitoringConfig()

    @model_validator(mode="after")
    def _sweep_buffer_covers_one_entry(self) -> "LiveConfig":
        # the never-negative-cash margin relies on the buffer covering at least
        # one full strategy slot (an entry that fills between two reads)
        if (
            self.cash_sweep.enabled
            and self.cash_sweep.cash_buffer_pct < self.risk.per_name_pct
        ):
            raise ValueError(
                "cash_sweep.cash_buffer_pct must be >= risk.per_name_pct "
                f"({self.cash_sweep.cash_buffer_pct} < {self.risk.per_name_pct})"
            )
        return self

    @model_validator(mode="after")
    def _non_default_variant_is_isolated(self) -> "LiveConfig":
        # A second variant must never reuse variant A's resources: same order
        # ids would let reconcile cross-adopt, same branches / DB would make
        # the two daemons overwrite each other's state and lease.
        if self.variant == DEFAULT_VARIANT:
            return self
        ss, st, ex = StateSyncConfig(), StorageConfig(), ExecutionConfig()
        clashes = [
            name
            for name, mine, a in (
                (
                    "execution.client_order_id_prefix",
                    self.execution.client_order_id_prefix,
                    ex.client_order_id_prefix,
                ),
                ("state_sync.git_branch", self.state_sync.git_branch, ss.git_branch),
                (
                    "state_sync.control_branch",
                    self.state_sync.control_branch,
                    ss.control_branch,
                ),
                # the file control plane (control.json) lives next to the DB
                (
                    "storage.db_path directory",
                    self.storage.db_path.parent,
                    st.db_path.parent,
                ),
                ("storage.log_dir", self.storage.log_dir, st.log_dir),
                (
                    "alpaca.api_key_env",
                    self.alpaca.api_key_env,
                    AlpacaConfig().api_key_env,
                ),
            )
            if mine == a
        ]
        if clashes:
            raise ValueError(
                f"variant {self.variant} must not reuse variant A defaults: "
                + ", ".join(clashes)
            )
        if not self.alpaca.peer_check_enabled:
            raise ValueError(
                f"variant {self.variant} needs alpaca.peer_api_key_env / "
                "peer_secret_key_env (variant A's env names) for the account check"
            )
        return self

    @property
    def alert_prefix(self) -> str:
        """Title prefix of every alert this instance sends, e.g. ``[B]``."""
        return f"[{self.variant}]"

    @property
    def sweep_symbols(self) -> frozenset[str]:
        """Symbols that are cash, not strategy positions (empty if disabled):
        excluded from gross exposure, position counts, reconcile, protection,
        time exits, flatten (unless asked) and the pre-registered stats."""
        return (
            frozenset(self.cash_sweep.symbols)
            if self.cash_sweep.enabled
            else frozenset()
        )


def load_config(
    path: Path | str | None = None, env: Mapping[str, str] | None = None
) -> LiveConfig:
    """Load YAML config (missing file -> defaults) and apply env overrides.

    Env overrides: ``SEC_USER_AGENT`` -> sec.user_agent, ``PAPER_MODE=true``
    forces paper (it can only make the config SAFER, never enable live).
    """
    env = os.environ if env is None else env
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw: dict = {}
    if p.exists():
        loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
        if loaded is not None and not isinstance(loaded, dict):
            raise ValueError(f"{p}: top level must be a mapping")
        raw = loaded or {}
    ua = env.get("SEC_USER_AGENT", "").strip()
    if ua:
        raw.setdefault("sec", {})["user_agent"] = ua
    if env.get("PAPER_MODE", "").strip().lower() in {"1", "true", "yes"}:
        raw["paper"] = True
    return LiveConfig.model_validate(raw)


def assert_trading_mode_allowed(
    cfg: LiveConfig, env: Mapping[str, str] | None = None
) -> None:
    """Refuse live trading unless the explicit env confirmation is present."""
    env = os.environ if env is None else env
    if not cfg.paper and env.get(LIVE_CONFIRM_ENV, "").strip().lower() != "yes":
        raise LiveTradingNotConfirmed(
            f"paper=false requires env {LIVE_CONFIRM_ENV}=yes; refusing to start"
        )

"""Point-in-time rules of src.research.xbrl_pit on synthetic companyfacts rows."""

import json
import zipfile

import pandas as pd
import pytest

from src.research import xbrl_pit as xp

CIK = 1234


def row(tag, val, end, filed, start=None, form="10-K", fp="FY", unit="USD", accn=None):
    return (
        CIK,
        tag,
        unit,
        val,
        start,
        end,
        2020,
        fp,
        form,
        filed,
        accn or f"acc-{filed}-{form}",
    )


def pit(rows) -> xp.XbrlPIT:
    return xp.XbrlPIT(xp.facts_frame(rows))


def shares(val, end, filed, tag="EntityCommonStockSharesOutstanding", accn=None):
    return row(tag, val, end, filed, form="10-Q", fp="Q1", unit="shares", accn=accn)


# ------------------------------------------------------------------ shares
def test_shares_filed_on_or_after_t_is_invisible():
    p = pit([shares(100, "2020-04-20", "2020-05-01")])
    assert p.shares_asof(CIK, "2020-05-01") is None  # filed == t
    assert p.shares_asof(CIK, "2020-04-30") is None  # filed > t
    got = p.shares_asof(CIK, "2020-05-02")
    assert got is not None and got.shares == 100


def test_shares_latest_end_and_age_window():
    p = pit(
        [
            shares(100, "2019-01-20", "2019-02-01"),
            shares(120, "2019-10-20", "2019-11-01"),
        ]
    )
    assert p.shares_asof(CIK, "2019-12-31").shares == 120
    # 2019-10-20 + 400 days = 2020-11-23: still visible on that day, not after
    assert p.shares_asof(CIK, "2020-11-23").shares == 120
    assert p.shares_asof(CIK, "2020-11-24") is None


def test_shares_dei_preferred_over_us_gaap_fallback():
    p = pit(
        [
            shares(500, "2020-03-31", "2020-05-01", tag="CommonStockSharesOutstanding"),
            shares(100, "2020-01-31", "2020-03-01"),
        ]
    )
    assert p.shares_asof(CIK, "2020-06-01").shares == 100
    only_gaap = pit(
        [shares(500, "2020-03-31", "2020-05-01", tag="CommonStockSharesOutstanding")]
    )
    got = only_gaap.shares_asof(CIK, "2020-06-01")
    assert got.shares == 500 and got.tag == "CommonStockSharesOutstanding"


def test_shares_restatement_of_same_period_does_not_back_fill():
    p = pit(
        [
            shares(100, "2020-03-31", "2020-05-01", accn="a1"),
            shares(90, "2020-03-31", "2020-08-01", accn="a2"),  # later re-report
        ]
    )
    assert p.shares_asof(CIK, "2020-06-01").shares == 100
    assert p.shares_asof(CIK, "2020-09-01").shares == 100  # first-filed wins


def test_shares_from_foreign_issuer_forms_are_ignored():
    r = list(shares(100, "2020-03-31", "2020-05-01"))
    r[8] = "20-F"
    assert pit([tuple(r)]).shares_asof(CIK, "2020-06-01") is None
    r[8] = "10-K/A"
    assert pit([tuple(r)]).shares_asof(CIK, "2020-06-01").shares == 100


def test_shares_multiclass_values_in_one_filing_are_summed():
    p = pit(
        [
            shares(300, "2020-03-31", "2020-05-01", accn="a1"),
            shares(50, "2020-03-31", "2020-05-01", accn="a1"),
        ]
    )
    assert p.shares_asof(CIK, "2020-06-01").shares == 350


# ------------------------------------------------------------------ gross profit
def fy(tag, val, filed, end="2019-12-31", start="2019-01-01", **kw):
    return row(tag, val, end, filed, start=start, **kw)


def assets(val, filed, end="2019-12-31", **kw):
    return row("Assets", val, end, filed, **kw)


def test_gpa_invisible_until_filed():
    p = pit([fy("GrossProfit", 40, "2020-02-20"), assets(200, "2020-02-20")])
    assert p.gp_to_assets_asof(CIK, "2020-02-20") is None
    g = p.gp_to_assets_asof(CIK, "2020-02-21")
    assert g.gpa == pytest.approx(0.2) and g.method == "GrossProfit"


def test_gpa_later_restatement_does_not_change_earlier_value():
    rows = [
        fy("GrossProfit", 40, "2020-02-20", accn="k1"),
        assets(200, "2020-02-20", accn="k1"),
        fy("GrossProfit", 10, "2020-06-15", form="10-K/A", accn="k2"),
        assets(250, "2020-06-15", form="10-K/A", accn="k2"),
    ]
    p = pit(rows)
    assert p.gp_to_assets_asof(CIK, "2020-03-31").gpa == pytest.approx(0.2)
    # after the amendment is filed the first-filed value still wins
    assert p.gp_to_assets_asof(CIK, "2020-07-31").gpa == pytest.approx(0.2)


def test_gpa_comparative_in_next_10k_does_not_back_fill():
    rows = [
        fy("GrossProfit", 40, "2020-02-20", accn="k1"),
        assets(200, "2020-02-20", accn="k1"),
        # next year's 10-K: new year + restated comparative for FY2019
        fy("GrossProfit", 55, "2021-02-20", end="2020-12-31", start="2020-01-01"),
        assets(220, "2021-02-20", end="2020-12-31"),
        fy("GrossProfit", 30, "2021-02-20", accn="acc-2021-02-20-10-K"),
    ]
    p = pit(rows)
    assert p.gp_to_assets_asof(CIK, "2021-01-29").gpa == pytest.approx(0.2)
    assert p.gp_to_assets_asof(CIK, "2021-02-26").gpa == pytest.approx(55 / 220)


def test_gpa_duration_fp_form_filters():
    base = [assets(200, "2020-02-20")]
    quarter = fy("GrossProfit", 10, "2020-02-20", start="2019-10-01")
    assert pit(base + [quarter]).gp_to_assets_asof(CIK, "2020-03-31") is None
    long = fy("GrossProfit", 10, "2020-02-20", start="2018-12-01")  # 395 days
    assert pit(base + [long]).gp_to_assets_asof(CIK, "2020-03-31") is None
    week53 = fy("GrossProfit", 10, "2020-02-20", start="2018-12-27")  # 369 days
    assert pit(base + [week53]).gp_to_assets_asof(CIK, "2020-03-31") is not None
    tenq = fy("GrossProfit", 10, "2020-02-20", form="10-Q")
    assert pit(base + [tenq]).gp_to_assets_asof(CIK, "2020-03-31") is None
    not_fy = fy("GrossProfit", 10, "2020-02-20", fp="Q4")
    assert pit(base + [not_fy]).gp_to_assets_asof(CIK, "2020-03-31") is None
    a10q = assets(200, "2020-02-20", form="10-Q")
    gp = fy("GrossProfit", 10, "2020-02-20")
    assert pit([a10q, gp]).gp_to_assets_asof(CIK, "2020-03-31") is None


def test_gpa_fiscal_year_age_limit():
    p = pit([fy("GrossProfit", 40, "2020-02-20"), assets(200, "2020-02-20")])
    # 2019-12-31 + 548 days = 2021-07-01
    assert p.gp_to_assets_asof(CIK, "2021-07-01") is not None
    assert p.gp_to_assets_asof(CIK, "2021-07-02") is None


def test_gpa_fallback_revenue_minus_cogs():
    rows = [
        fy("RevenueFromContractWithCustomerExcludingAssessedTax", 100, "2020-02-20"),
        fy("CostOfGoodsAndServicesSold", 70, "2020-02-20"),
        assets(300, "2020-02-20"),
    ]
    g = pit(rows).gp_to_assets_asof(CIK, "2020-03-31")
    assert g.method == "Rev-COGS" and g.gpa == pytest.approx(0.1)
    # GrossProfit has priority over Rev - COGS
    g2 = pit(rows + [fy("GrossProfit", 60, "2020-02-20")]).gp_to_assets_asof(
        CIK, "2020-03-31"
    )
    assert g2.method == "GrossProfit" and g2.gpa == pytest.approx(0.2)
    # revenue alone (no cost of revenue, e.g. a bank) -> no gross profit
    bank = [fy("Revenues", 100, "2020-02-20"), assets(300, "2020-02-20")]
    assert pit(bank).gp_to_assets_asof(CIK, "2020-03-31") is None


def test_gpa_latest_fiscal_year_wins():
    rows = [
        fy("GrossProfit", 40, "2020-02-20"),
        assets(200, "2020-02-20"),
        fy("GrossProfit", 90, "2021-02-20", end="2020-12-31", start="2020-01-01"),
        assets(300, "2021-02-20", end="2020-12-31"),
    ]
    assert pit(rows).gp_to_assets_asof(CIK, "2021-03-31").gpa == pytest.approx(0.3)


def test_unknown_cik_returns_none():
    p = pit([shares(100, "2020-04-20", "2020-05-01")])
    assert p.shares_asof(999, "2021-01-01") is None
    assert p.gp_to_assets_asof(999, "2021-01-01") is None


# ------------------------------------------------------------------ extraction
def test_extract_reads_only_wanted_tags(tmp_path):
    doc = {
        "cik": 320193,
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {
                                "end": "2020-01-17",
                                "val": 4.4e9,
                                "accn": "0000320193-20-000010",
                                "fy": 2020,
                                "fp": "Q1",
                                "form": "10-Q",
                                "filed": "2020-01-29",
                            }
                        ]
                    }
                }
            },
            "us-gaap": {
                "GrossProfit": {
                    "units": {
                        "USD": [
                            {
                                "start": "2018-09-30",
                                "end": "2019-09-28",
                                "val": 98e9,
                                "accn": "0000320193-19-000119",
                                "fy": 2019,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2019-10-31",
                            }
                        ]
                    }
                },
                "NetIncomeLoss": {"units": {"USD": [{"end": "2019-09-28", "val": 1}]}},
            },
        },
    }
    zp = tmp_path / "companyfacts.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("CIK0000320193.json", json.dumps(doc))
        z.writestr("CIK0000000001.json", "{not json")
    out = tmp_path / "facts.parquet"
    df = xp.extract(str(zp), str(out), workers=1)
    assert sorted(df["tag"]) == ["EntityCommonStockSharesOutstanding", "GrossProfit"]
    assert (df["cik"] == 320193).all()
    back = pd.read_parquet(out)
    assert len(back) == 2 and str(back["filed"].dtype).startswith("datetime64")

#!/usr/bin/env python3
"""
Magnificent Seven (美股七姐妹) Valuation & Competitive Moat Toolkit
-------------------------------------------------------------------
Inspired by NYU Stern (Prof. Aswath Damodaran) valuation frameworks.
Implements:
  1. Two-stage Discounted Cash Flow (DCF) model with linear growth fade
  2. WACC vs. Terminal Growth Rate 2D sensitivity matrix
  3. Comparative valuation multiples (EV/Sales, EV/FCF, P/E, FCF Yield, Rule of 40)
  4. Structured 5-pillar competitive moat scoring
  5. Optional CSV export & extension hooks for live API/CSV data ingestion

Note: All embedded financial figures below are ILLUSTRATIVE SAMPLE INPUTS
for demonstration and testing. Replace or load live/filing data via CSV
or an API hook before making any real investment decisions.

Usage:
  python3 mag7_valuation.py
  python3 mag7_valuation.py --ticker NVDA --sensitivity
  python3 mag7_valuation.py --csv-out mag7_summary.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class CompanyFinancials:
    """Core financial & moat inputs (monetary values in $ Billions, shares in Billions)."""

    ticker: str
    name: str
    share_price: float
    shares_out_b: float
    cash_b: float
    total_debt_b: float
    revenue_b: float
    rev_growth_yoy: float  # e.g., 0.15 for 15%
    operating_margin: float  # e.g., 0.30 for 30%
    fcf_b: float
    net_income_b: float
    moat_scores: Dict[str, float] = field(default_factory=dict)

    @property
    def market_cap_b(self) -> float:
        return self.share_price * self.shares_out_b

    @property
    def enterprise_value_b(self) -> float:
        return self.market_cap_b + self.total_debt_b - self.cash_b

    @property
    def fcf_margin(self) -> float:
        return self.fcf_b / self.revenue_b if self.revenue_b > 0 else 0.0

    @property
    def ev_to_sales(self) -> float:
        return self.enterprise_value_b / self.revenue_b if self.revenue_b > 0 else float("inf")

    @property
    def ev_to_fcf(self) -> float:
        return self.enterprise_value_b / self.fcf_b if self.fcf_b > 0 else float("inf")

    @property
    def pe_ratio(self) -> float:
        return self.market_cap_b / self.net_income_b if self.net_income_b > 0 else float("inf")

    @property
    def fcf_yield(self) -> float:
        return self.fcf_b / self.market_cap_b if self.market_cap_b > 0 else 0.0

    @property
    def rule_of_40(self) -> float:
        """Revenue Growth (%) + FCF Margin (%) — classic tech quality/efficiency metric."""
        return (self.rev_growth_yoy + self.fcf_margin) * 100.0

    @property
    def weighted_moat_score(self) -> float:
        """Weighted average across 5 moat pillars (1-10 scale)."""
        weights = {
            "network_effect": 0.25,
            "switching_costs": 0.25,
            "scale_economies": 0.20,
            "intangibles_rd": 0.20,
            "cost_advantage": 0.10,
        }
        if not self.moat_scores:
            return 0.0
        return sum(self.moat_scores.get(k, 5.0) * w for k, w in weights.items())


@dataclass
class DCFParams:
    """Parameters for a 5-year fade DCF model."""

    wacc: float = 0.095  # 9.5% discount rate
    stage1_growth: float = 0.14  # Year 1 FCF growth rate
    terminal_growth: float = 0.035  # Perpetual growth rate (<= nominal GDP)
    projection_years: int = 5


@dataclass
class DCFResult:
    ticker: str
    pv_fcfs_b: float
    pv_terminal_b: float
    enterprise_value_b: float
    equity_value_b: float
    implied_share_price: float
    market_share_price: float
    upside_pct: float


def run_dcf_valuation(company: CompanyFinancials, params: DCFParams) -> DCFResult:
    """
    Two-stage DCF with linear growth fade from stage1_growth down to terminal_growth
    over `projection_years`, followed by a Gordon Growth terminal value.
    """
    if params.wacc <= params.terminal_growth:
        raise ValueError(
            f"WACC ({params.wacc:.3%}) must exceed terminal growth ({params.terminal_growth:.3%})."
        )

    fcf = company.fcf_b
    pv_fcfs = 0.0
    n = params.projection_years

    for year in range(1, n + 1):
        # Linearly fade growth rate from stage1_growth (Year 1) toward terminal_growth (Year N)
        fade_fraction = (year - 1) / max(n - 1, 1)
        g_t = params.stage1_growth * (1.0 - fade_fraction) + params.terminal_growth * fade_fraction
        fcf *= 1.0 + g_t
        pv_fcfs += fcf / ((1.0 + params.wacc) ** year)

    terminal_value = fcf * (1.0 + params.terminal_growth) / (params.wacc - params.terminal_growth)
    pv_terminal = terminal_value / ((1.0 + params.wacc) ** n)

    ev = pv_fcfs + pv_terminal
    equity_val = ev + company.cash_b - company.total_debt_b
    implied_price = equity_val / company.shares_out_b if company.shares_out_b > 0 else 0.0
    upside = (implied_price - company.share_price) / company.share_price

    return DCFResult(
        ticker=company.ticker,
        pv_fcfs_b=pv_fcfs,
        pv_terminal_b=pv_terminal,
        enterprise_value_b=ev,
        equity_value_b=equity_val,
        implied_share_price=implied_price,
        market_share_price=company.share_price,
        upside_pct=upside,
    )


def run_sensitivity_matrix(
    company: CompanyFinancials,
    base_params: DCFParams,
    wacc_values: List[float],
    tg_values: List[float],
) -> List[Tuple[float, List[Optional[float]]]]:
    """Computes a 2D sensitivity grid of implied share prices across WACC and terminal growth."""
    matrix: List[Tuple[float, List[Optional[float]]]] = []
    for wacc in wacc_values:
        row: List[Optional[float]] = []
        for tg in tg_values:
            if wacc <= tg:
                row.append(None)
            else:
                p = DCFParams(
                    wacc=wacc,
                    stage1_growth=base_params.stage1_growth,
                    terminal_growth=tg,
                    projection_years=base_params.projection_years,
                )
                row.append(run_dcf_valuation(company, p).implied_share_price)
        matrix.append((wacc, row))
    return matrix


def get_sample_mag7_data() -> Tuple[List[CompanyFinancials], Dict[str, DCFParams]]:
    """
    Returns ILLUSTRATIVE / EDITABLE sample data for the Magnificent Seven.
    Replace with SEC 10-K/10-Q figures or load from CSV for live analysis.
    """
    companies = [
        CompanyFinancials(
            ticker="AAPL",
            name="Apple Inc.",
            share_price=225.0,
            shares_out_b=15.2,
            cash_b=65.0,
            total_debt_b=100.0,
            revenue_b=391.0,
            rev_growth_yoy=0.06,
            operating_margin=0.31,
            fcf_b=108.0,
            net_income_b=94.0,
            moat_scores={
                "network_effect": 8.5,
                "switching_costs": 9.8,
                "scale_economies": 9.5,
                "intangibles_rd": 9.5,
                "cost_advantage": 8.5,
            },
        ),
        CompanyFinancials(
            ticker="MSFT",
            name="Microsoft Corp.",
            share_price=420.0,
            shares_out_b=7.43,
            cash_b=75.0,
            total_debt_b=45.0,
            revenue_b=254.0,
            rev_growth_yoy=0.15,
            operating_margin=0.44,
            fcf_b=74.0,
            net_income_b=90.0,
            moat_scores={
                "network_effect": 9.0,
                "switching_costs": 9.8,
                "scale_economies": 9.5,
                "intangibles_rd": 9.2,
                "cost_advantage": 8.5,
            },
        ),
        CompanyFinancials(
            ticker="GOOGL",
            name="Alphabet Inc.",
            share_price=175.0,
            shares_out_b=12.3,
            cash_b=93.0,
            total_debt_b=13.0,
            revenue_b=340.0,
            rev_growth_yoy=0.14,
            operating_margin=0.32,
            fcf_b=68.0,
            net_income_b=94.0,
            moat_scores={
                "network_effect": 9.5,
                "switching_costs": 8.0,
                "scale_economies": 9.5,
                "intangibles_rd": 9.2,
                "cost_advantage": 9.0,
            },
        ),
        CompanyFinancials(
            ticker="AMZN",
            name="Amazon.com Inc.",
            share_price=210.0,
            shares_out_b=10.5,
            cash_b=88.0,
            total_debt_b=58.0,
            revenue_b=620.0,
            rev_growth_yoy=0.11,
            operating_margin=0.10,
            fcf_b=48.0,
            net_income_b=50.0,
            moat_scores={
                "network_effect": 9.2,
                "switching_costs": 8.8,
                "scale_economies": 9.8,
                "intangibles_rd": 8.5,
                "cost_advantage": 9.5,
            },
        ),
        CompanyFinancials(
            ticker="META",
            name="Meta Platforms",
            share_price=590.0,
            shares_out_b=2.53,
            cash_b=70.0,
            total_debt_b=29.0,
            revenue_b=156.0,
            rev_growth_yoy=0.20,
            operating_margin=0.41,
            fcf_b=52.0,
            net_income_b=55.0,
            moat_scores={
                "network_effect": 9.8,
                "switching_costs": 8.2,
                "scale_economies": 9.2,
                "intangibles_rd": 8.8,
                "cost_advantage": 8.8,
            },
        ),
        CompanyFinancials(
            ticker="NVDA",
            name="NVIDIA Corp.",
            share_price=135.0,
            shares_out_b=24.5,
            cash_b=38.0,
            total_debt_b=8.5,
            revenue_b=113.0,
            rev_growth_yoy=0.90,
            operating_margin=0.62,
            fcf_b=56.0,
            net_income_b=63.0,
            moat_scores={
                "network_effect": 9.5,  # CUDA ecosystem lock-in
                "switching_costs": 9.5,
                "scale_economies": 9.0,
                "intangibles_rd": 9.9,
                "cost_advantage": 8.5,
            },
        ),
        CompanyFinancials(
            ticker="TSLA",
            name="Tesla Inc.",
            share_price=320.0,
            shares_out_b=3.21,
            cash_b=33.0,
            total_debt_b=7.5,
            revenue_b=97.0,
            rev_growth_yoy=0.08,
            operating_margin=0.09,
            fcf_b=4.0,
            net_income_b=12.5,
            moat_scores={
                "network_effect": 7.5,
                "switching_costs": 7.0,
                "scale_economies": 8.5,
                "intangibles_rd": 8.8,
                "cost_advantage": 8.2,
            },
        ),
    ]

    dcf_assumptions = {
        "AAPL": DCFParams(wacc=0.088, stage1_growth=0.08, terminal_growth=0.035),
        "MSFT": DCFParams(wacc=0.090, stage1_growth=0.14, terminal_growth=0.035),
        "GOOGL": DCFParams(wacc=0.092, stage1_growth=0.13, terminal_growth=0.035),
        "AMZN": DCFParams(wacc=0.095, stage1_growth=0.18, terminal_growth=0.035),
        "META": DCFParams(wacc=0.098, stage1_growth=0.15, terminal_growth=0.035),
        "NVDA": DCFParams(wacc=0.105, stage1_growth=0.28, terminal_growth=0.040),
        "TSLA": DCFParams(wacc=0.115, stage1_growth=0.22, terminal_growth=0.040),
    }
    return companies, dcf_assumptions


def load_companies_from_csv(csv_path: Path) -> List[CompanyFinancials]:
    """
    Extension hook: Load custom financial inputs from a CSV file.
    Expected columns: ticker,name,share_price,shares_out_b,cash_b,total_debt_b,
                      revenue_b,rev_growth_yoy,operating_margin,fcf_b,net_income_b
    """
    companies: List[CompanyFinancials] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            companies.append(
                CompanyFinancials(
                    ticker=row["ticker"].strip().upper(),
                    name=row["name"].strip(),
                    share_price=float(row["share_price"]),
                    shares_out_b=float(row["shares_out_b"]),
                    cash_b=float(row["cash_b"]),
                    total_debt_b=float(row["total_debt_b"]),
                    revenue_b=float(row["revenue_b"]),
                    rev_growth_yoy=float(row["rev_growth_yoy"]),
                    operating_margin=float(row["operating_margin"]),
                    fcf_b=float(row["fcf_b"]),
                    net_income_b=float(row["net_income_b"]),
                )
            )
    return companies


def export_summary_csv(
    companies: List[CompanyFinancials],
    dcf_results: Dict[str, DCFResult],
    out_path: Path,
) -> None:
    fieldnames = [
        "ticker",
        "name",
        "market_cap_b",
        "ev_b",
        "ev_sales",
        "ev_fcf",
        "pe_ratio",
        "fcf_yield_pct",
        "rule_of_40",
        "moat_score",
        "market_price",
        "dcf_implied_price",
        "dcf_upside_pct",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in companies:
            res = dcf_results[c.ticker]
            writer.writerow(
                {
                    "ticker": c.ticker,
                    "name": c.name,
                    "market_cap_b": f"{c.market_cap_b:.2f}",
                    "ev_b": f"{c.enterprise_value_b:.2f}",
                    "ev_sales": f"{c.ev_to_sales:.2f}",
                    "ev_fcf": f"{c.ev_to_fcf:.2f}",
                    "pe_ratio": f"{c.pe_ratio:.2f}",
                    "fcf_yield_pct": f"{c.fcf_yield * 100:.2f}",
                    "rule_of_40": f"{c.rule_of_40:.1f}",
                    "moat_score": f"{c.weighted_moat_score:.2f}",
                    "market_price": f"{c.share_price:.2f}",
                    "dcf_implied_price": f"{res.implied_share_price:.2f}",
                    "dcf_upside_pct": f"{res.upside_pct * 100:.2f}",
                }
            )


def print_dashboard(companies: List[CompanyFinancials], dcf_results: Dict[str, DCFResult]) -> None:
    print("=" * 108)
    print("MAGNIFICENT SEVEN — COMPARATIVE MULTIPLES, MOAT & DCF VALUATION (SAMPLE INPUTS)")
    print("=" * 108)
    header = (
        f"{'Ticker':<7} {'MktCap($B)':>10} {'EV/Sales':>9} {'EV/FCF':>9} "
        f"{'P/E':>7} {'Rule40':>8} {'Moat':>6} {'Mkt($)':>9} {'DCF($)':>9} {'Upside':>9}"
    )
    print(header)
    print("-" * 108)
    for c in companies:
        res = dcf_results[c.ticker]
        print(
            f"{c.ticker:<7} {c.market_cap_b:>10.1f} {c.ev_to_sales:>9.2f} {c.ev_to_fcf:>9.2f} "
            f"{c.pe_ratio:>7.1f} {c.rule_of_40:>7.1f}% {c.weighted_moat_score:>6.2f} "
            f"{c.share_price:>9.2f} {res.implied_share_price:>9.2f} {res.upside_pct * 100:>8.1f}%"
        )
    print("-" * 108)
    print("Note: All financial figures are illustrative sample inputs. Edit or load via --csv-in.")


def print_sensitivity(company: CompanyFinancials, params: DCFParams) -> None:
    wacc_vals = [params.wacc - 0.015, params.wacc - 0.0075, params.wacc, params.wacc + 0.0075, params.wacc + 0.015]
    tg_vals = [0.025, 0.030, 0.035, 0.040, 0.045]
    matrix = run_sensitivity_matrix(company, params, wacc_vals, tg_vals)

    print(f"\nDCF SENSITIVITY MATRIX — {company.ticker} (Implied Share Price $)")
    print(f"Base Stage-1 FCF Growth: {params.stage1_growth:.1%} | Market Price: ${company.share_price:.2f}")

    header = "WACC \\ g_term | " + " | ".join(f"{tg:>7.1%}" for tg in tg_vals)
|---|
    print("-" * len(header))
    for wacc, row in matrix:
        cells = " | ".join(f"${v:>6.1f}" if v is not None else "    N/A" for v in row)
        print(f"{wacc:>12.2%}  | {cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Magnificent Seven DCF & Moat Valuation Toolkit")
    parser.add_argument("--csv-in", type=Path, help="Optional path to custom company CSV")
    parser.add_argument("--csv-out", type=Path, help="Optional path to export valuation summary CSV")
    parser.add_argument("--ticker", type=str, default="MSFT", help="Ticker for sensitivity matrix")
    parser.add_argument("--sensitivity", action="store_true", help="Print 2D WACC vs g_term sensitivity table")
    args = parser.parse_args()

    sample_companies, dcf_assumptions = get_sample_mag7_data()
    companies = load_companies_from_csv(args.csv_in) if args.csv_in else sample_companies

    dcf_results: Dict[str, DCFResult] = {}
    for c in companies:
        params = dcf_assumptions.get(c.ticker, DCFParams())
        dcf_results[c.ticker] = run_dcf_valuation(c, params)

    print_dashboard(companies, dcf_results)

    if args.sensitivity:
        target = next((c for c in companies if c.ticker == args.ticker.upper()), companies[0])
        print_sensitivity(target, dcf_assumptions.get(target.ticker, DCFParams()))

    if args.csv_out:
        export_summary_csv(companies, dcf_results, args.csv_out)
        print(f"\nExported summary to: {args.csv_out}")


if __name__ == "__main__":
    main()

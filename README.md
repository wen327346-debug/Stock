# SJTU CS & Quantitative Projects

Personal computer science, numerical computing, and equity valuation projects developed during undergraduate study at **Shanghai Jiao Tong University (Pujiang International College)**.

## Projects

### 1. Magnificent Seven Valuation & Competitive Moat Toolkit (`mag7_valuation.py`)
- Standalone Python 3 CLI toolkit inspired by NYU Stern (Prof. Aswath Damodaran) valuation frameworks.
- Implements a 2-stage Discounted Cash Flow (DCF) model with linear growth fade, a 2D WACC vs. terminal growth sensitivity matrix, comparative multiples (`EV/Sales`, `EV/FCF`, `P/E`, `FCF Yield`, `Rule of 40`), and a weighted 5-pillar competitive moat scoring module.
- Includes illustrative sample inputs for `AAPL`, `MSFT`, `GOOGL`, `AMZN`, `META`, `NVDA`, and `TSLA`, plus CSV import/export hooks.

```bash
python3 mag7_valuation.py --sensitivity --ticker MSFT

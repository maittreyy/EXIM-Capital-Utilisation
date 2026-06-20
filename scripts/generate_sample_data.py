"""Generate a SYNTHETIC dataset in the real EXIM "Data.gov Report" schema so the
pipeline can run end-to-end without the official ~hundreds-of-MB export.

WARNING: values are randomly generated and are NOT real EXIM figures. They exist
only to smoke-test the code. Download the official authorizations file (see
README) to reproduce real findings.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "sample_exim.csv"

# Real EXIM program values, each with a typical (mean, spread) utilization and a
# dominant financing term.
PROGRAMS = {
    "Working Capital": (0.88, 0.10, "Short Term"),
    "Insurance": (0.80, 0.14, "Short Term"),
    "Guarantee": (0.58, 0.20, "Medium Term"),
    "Loan": (0.38, 0.20, "Long Term"),   # direct loans: large, slow-deploying
}
COUNTRIES = ["Mexico", "India", "Brazil", "Nigeria", "United Arab Emirates",
             "Indonesia", "Turkey", "Vietnam", "Colombia", "South Africa"]
PRODUCTS = ["Aircraft", "Power Generation Equipment", "Oil & Gas Equipment",
            "Construction Machinery", "Agricultural Equipment", "Medical Devices",
            "Telecommunications Equipment", "Rail Equipment"]


def main(n: int = 6000, seed: int = 11) -> None:
    rng = np.random.default_rng(seed)
    progs = list(PROGRAMS)
    weights = np.array([0.34, 0.30, 0.20, 0.16])
    chosen = rng.choice(len(progs), size=n, p=weights)

    rows = []
    for i in range(n):
        program = progs[chosen[i]]
        mu, sd, term = PROGRAMS[program]

        # Heavy-tailed authorization size; loans skew much larger. Means chosen
        # so amounts land in the realistic EXIM range (~$1M to several $100M).
        scale = 15.2 if program != "Loan" else 17.3
        authorized = max(float(np.expm1(rng.normal(scale, 1.0))), 250_000.0)

        util = float(np.clip(rng.normal(mu, sd), 0.0, 1.0))
        disbursed = round(authorized * util, 2)
        undisbursed = round(max(authorized - disbursed, 0.0), 2)

        # Mostly approved & active; a few declined / cancelled to exercise filters.
        decision = "Declined" if rng.random() < 0.04 else "Approved"
        cancelled = "Yes" if rng.random() < 0.02 else "No"

        rows.append({
            "Fiscal Year": int(rng.integers(2015, 2025)),
            "Deal Number": 100000 + i,
            "Decision": decision,
            "Deal Cancelled": cancelled,
            "Country": rng.choice(COUNTRIES),
            "Program": program,
            "Term": term,
            "Product Description": rng.choice(PRODUCTS),
            "Approved/Declined Amount": f"${round(authorized, 2):,.2f}",
            "Disbursed/Shipped Amount": f"${disbursed:,.2f}",
            "Undisbursed Exposure Amount": f"${undisbursed:,.2f}",
            "Outstanding Exposure Amount": f"${round(undisbursed * 0.9, 2):,.2f}",
        })

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} synthetic authorizations -> {OUT}")
    print("  (currency stored as strings like '$1,234,567.00' to mirror EXIM)")


if __name__ == "__main__":
    main()

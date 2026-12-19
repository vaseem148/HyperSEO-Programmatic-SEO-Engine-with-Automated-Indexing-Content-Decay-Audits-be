"""Synthetic datasets of any size for tests, the concurrency check and the benchmark."""

import random
from typing import Any

TYPES = [
    ("Apartments", "شقق", 1.0),
    ("Villas", "فلل", 2.6),
    ("Townhouses", "تاون هاوس", 1.9),
]
DEALS = [("rent", "للإيجار"), ("sale", "للبيع")]


def property_rows(count: int, seed: int = 5) -> list[dict[str, Any]]:
    """`count` rows in the shape the `real_estate_listing` library template expects: communities
    x property types x deal, each with its own numbers (one row becomes one EN and one AR page)."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    number = 0
    while len(rows) < count:
        number += 1
        lat = round(24.95 + rng.random() * 0.35, 4)
        lng = round(55.05 + rng.random() * 0.45, 4)
        tier = rng.uniform(0.7, 2.2)
        for type_en, type_ar, size_factor in TYPES:
            for deal, deal_ar in DEALS:
                if len(rows) >= count:
                    break
                size = round(850 * size_factor * rng.uniform(0.8, 1.25) / 10) * 10
                ppsf = round((95 if deal == "rent" else 1450) * tier * rng.uniform(0.8, 1.2), 1)
                rows.append(
                    {
                        "community_en": f"Community {number:04d}",
                        "community_ar": f"مجتمع {number:04d}",
                        "property_type_en": type_en,
                        "property_type_ar": type_ar,
                        "deal": deal,
                        "deal_ar": deal_ar,
                        "lat": lat,
                        "lng": lng,
                        "listings": rng.randint(3, 400),
                        "avg_price": round(size * ppsf, -2),
                        "price_per_sqft": ppsf,
                        "avg_size_sqft": size,
                        "beds_min": rng.randint(0, 2),
                        "beds_max": rng.randint(3, 6),
                        "yoy_change_pct": round(rng.gauss(6, 4), 1),
                        "days_on_market": rng.randint(15, 90),
                        "service_charge_sqft": "" if deal == "rent" else round(rng.gauss(18, 4), 1),
                        "metro_station_en": f"Station {rng.randint(1, 60)}",
                        "metro_station_ar": f"محطة {rng.randint(1, 60)}",
                        "schools_nearby": rng.randint(1, 20),
                        "popularity": rng.randint(1, 10),
                        "updated_on": f"2026-11-{rng.randint(1, 28):02d}",
                    }
                )
    return rows

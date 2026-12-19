"""Demo datasets. Brand names are fictional; community names and coordinates are approximate;
every price, count and trend is synthetic, illustrative demo data, not market data.

A few rows are deliberately bad so the quality gates have something to hold: rows with most
fields missing (thin), one row without a price (missing required field), a community copied from
another with identical numbers (near-duplicate), and one community without an Arabic name
(incomplete hreflang pair).
"""

import csv
import io
import json
import random
from datetime import date, timedelta
from typing import Any

# name_en, name_ar, lat, lng, metro_en, metro_ar, popularity (1-10), price tier, property types
COMMUNITIES: list[tuple[str, str, float, float, str, str, int, float, str]] = [
    ("Dubai Marina", "دبي مارينا", 25.0805, 55.1403, "DMCC", "دي إم سي سي", 10, 1.25, "AP"),
    (
        "Downtown Dubai",
        "وسط مدينة دبي",
        25.1972,
        55.2744,
        "Burj Khalifa/Dubai Mall",
        "برج خليفة/دبي مول",
        10,
        1.55,
        "AP",
    ),
    ("Palm Jumeirah", "نخلة جميرا", 25.1124, 55.1390, "", "", 9, 2.1, "AVPT"),
    ("Jumeirah Village Circle", "قرية جميرا الدائرية", 25.0593, 55.2077, "", "", 9, 0.75, "ATV"),
    (
        "Business Bay",
        "الخليج التجاري",
        25.1857,
        55.2638,
        "Business Bay",
        "الخليج التجاري",
        9,
        1.2,
        "AP",
    ),
    (
        "Jumeirah Lake Towers",
        "أبراج بحيرات جميرا",
        25.0693,
        55.1413,
        "DMCC",
        "دي إم سي سي",
        8,
        0.95,
        "A",
    ),
    ("Arabian Ranches", "المرابع العربية", 25.0550, 55.2690, "", "", 8, 1.3, "VT"),
    ("Dubai Hills Estate", "دبي هيلز استيت", 25.1100, 55.2440, "", "", 9, 1.45, "AVT"),
    (
        "Jumeirah Beach Residence",
        "جميرا بيتش ريزيدنس",
        25.0780,
        55.1340,
        "Sobha Realty",
        "شوبا العقارية",
        8,
        1.35,
        "AP",
    ),
    ("Dubai Silicon Oasis", "واحة دبي للسيليكون", 25.1180, 55.3820, "", "", 6, 0.7, "ATV"),
    (
        "Al Barsha",
        "البرشاء",
        25.1130,
        55.2000,
        "Mall of the Emirates",
        "مول الإمارات",
        7,
        0.9,
        "AV",
    ),
    ("Mirdif", "مردف", 25.2200, 55.4200, "Rashidiya", "الراشدية", 6, 0.85, "VTA"),
    ("Dubai Creek Harbour", "ميناء خور دبي", 25.2000, 55.3450, "Creek", "الخور", 7, 1.3, "AP"),
    ("City Walk", "سيتي ووك", 25.2070, 55.2620, "", "", 6, 1.4, "A"),
    ("Jumeirah", "جميرا", 25.2050, 55.2450, "", "", 7, 1.6, "V"),
    ("Damac Hills", "داماك هيلز", 25.0250, 55.2500, "", "", 7, 0.95, "VTA"),
    ("Town Square", "تاون سكوير", 25.0130, 55.2800, "", "", 6, 0.65, "TA"),
    ("Motor City", "موتور سيتي", 25.0480, 55.2370, "", "", 5, 0.8, "AT"),
    ("Dubai Sports City", "مدينة دبي الرياضية", 25.0380, 55.2210, "", "", 5, 0.7, "A"),
    ("The Springs", "الينابيع", 25.0560, 55.1900, "", "", 6, 1.1, "TV"),
    ("The Meadows", "المروج", 25.0640, 55.1700, "", "", 5, 1.5, "V"),
    ("Al Furjan", "الفرجان", 25.0300, 55.1500, "Al Furjan", "الفرجان", 6, 0.85, "TVA"),
    ("International City", "المدينة العالمية", 25.1650, 55.4070, "", "", 5, 0.45, "A"),
    (
        "Discovery Gardens",
        "ديسكفري جاردنز",
        25.0400,
        55.1400,
        "Ibn Battuta",
        "ابن بطوطة",
        4,
        0.55,
        "A",
    ),
    ("Bluewaters Island", "جزيرة بلووترز", 25.0800, 55.1200, "", "", 5, 1.9, "AP"),
    ("Emirates Hills", "تلال الإمارات", 25.0700, 55.1700, "", "", 4, 3.2, "V"),
    ("Al Jaddaf", "الجداف", 25.2180, 55.3300, "Al Jadaf", "الجداف", 4, 0.8, "A"),
    ("Meydan", "", 25.1600, 55.3000, "", "", 5, 1.2, "AV"),
]

PROPERTY_TYPES: dict[str, tuple[str, str, float, float, tuple[int, int]]] = {
    # code: (en, ar, size factor, price factor, bedrooms)
    "A": ("Apartments", "شقق", 1.0, 1.0, (0, 3)),
    "V": ("Villas", "فلل", 3.4, 2.6, (3, 6)),
    "T": ("Townhouses", "تاون هاوس", 2.2, 1.7, (2, 4)),
    "P": ("Penthouses", "بنتهاوس", 2.8, 3.1, (3, 5)),
}

# (en, ar) duplicate of a community with the same numbers -> near-duplicate cluster.
NEAR_DUPLICATE_OF = ("Jumeirah Village Circle", "Jumeirah Village Triangle", "قرية جميرا المثلث")
THIN_COMMUNITIES = {"International City", "Al Jaddaf", "Discovery Gardens"}
STALE_COMMUNITIES = {"Mirdif", "Motor City", "Al Barsha", "The Springs"}
MISSING_PRICE = ("Dubai Sports City", "A", "sale")

SERVICES: list[dict[str, Any]] = [
    {
        "service_key": "ac-maintenance",
        "service_en": "AC maintenance",
        "service_ar": "صيانة المكيفات",
        "base_price": 199,
        "price_unit_en": "per unit",
        "price_unit_ar": "لكل وحدة",
        "duration_hours": 2,
        "warranty_days": 30,
        "rating": 4.7,
        "jobs_completed": 5400,
        "popularity": 10,
    },
    {
        "service_key": "ac-repair",
        "service_en": "AC repair",
        "service_ar": "إصلاح المكيفات",
        "base_price": 249,
        "price_unit_en": "per visit",
        "price_unit_ar": "لكل زيارة",
        "duration_hours": 3,
        "warranty_days": 90,
        "rating": 4.6,
        "jobs_completed": 3900,
        "popularity": 9,
    },
    {
        "service_key": "deep-cleaning",
        "service_en": "Deep cleaning",
        "service_ar": "التنظيف العميق",
        "base_price": 450,
        "price_unit_en": "per apartment",
        "price_unit_ar": "لكل شقة",
        "duration_hours": 6,
        "warranty_days": 7,
        "rating": 4.8,
        "jobs_completed": 4100,
        "popularity": 8,
    },
    {
        "service_key": "pest-control",
        "service_en": "Pest control",
        "service_ar": "مكافحة الحشرات",
        "base_price": 299,
        "price_unit_en": "per visit",
        "price_unit_ar": "لكل زيارة",
        "duration_hours": 2,
        "warranty_days": 60,
        "rating": 4.5,
        "jobs_completed": 2600,
        "popularity": 7,
    },
    {
        "service_key": "plumbing",
        "service_en": "Plumbing",
        "service_ar": "السباكة",
        "base_price": 150,
        "price_unit_en": "per hour",
        "price_unit_ar": "لكل ساعة",
        "duration_hours": 2,
        "warranty_days": 30,
        "rating": 4.6,
        "jobs_completed": 3100,
        "popularity": 7,
    },
    {
        "service_key": "electrical",
        "service_en": "Electrical repairs",
        "service_ar": "الإصلاحات الكهربائية",
        "base_price": 170,
        "price_unit_en": "per hour",
        "price_unit_ar": "لكل ساعة",
        "duration_hours": 2,
        "warranty_days": 30,
        "rating": 4.6,
        "jobs_completed": 2200,
        "popularity": 6,
    },
    {
        "service_key": "handyman",
        "service_en": "Handyman",
        "service_ar": "أعمال الصيانة العامة",
        "base_price": 120,
        "price_unit_en": "per hour",
        "price_unit_ar": "لكل ساعة",
        "duration_hours": 3,
        "warranty_days": 14,
        "rating": 4.4,
        "jobs_completed": 2900,
        "popularity": 6,
    },
    {
        "service_key": "painting",
        "service_en": "Painting",
        "service_ar": "الدهان",
        "base_price": 900,
        "price_unit_en": "per room",
        "price_unit_ar": "لكل غرفة",
        "duration_hours": 8,
        "warranty_days": 180,
        "rating": 4.7,
        "jobs_completed": 1300,
        "popularity": 5,
    },
    {
        "service_key": "pool-cleaning",
        "service_en": "Pool cleaning",
        "service_ar": "تنظيف المسابح",
        "base_price": 350,
        "price_unit_en": "per visit",
        "price_unit_ar": "لكل زيارة",
        "duration_hours": 2,
        "warranty_days": 7,
        "rating": 4.5,
        "jobs_completed": 800,
        "popularity": 4,
    },
    {
        "service_key": "sofa-cleaning",
        "service_en": "Sofa and carpet cleaning",
        "service_ar": "تنظيف الكنب والسجاد",
        "base_price": 180,
        "price_unit_en": "per seat",
        "price_unit_ar": "لكل مقعد",
        "duration_hours": 2,
        "warranty_days": 7,
        "rating": 4.6,
        "jobs_completed": 1900,
        "popularity": 5,
    },
]

# area_en, area_ar, lat, lng, response minutes, technicians, price factor, share of jobs, villas
AREAS: list[tuple[str, str, float, float, int, int, float, float, bool]] = [
    ("Dubai Marina", "دبي مارينا", 25.0805, 55.1403, 35, 18, 1.1, 0.11, False),
    ("Downtown Dubai", "وسط مدينة دبي", 25.1972, 55.2744, 40, 16, 1.15, 0.1, False),
    ("Jumeirah Village Circle", "قرية جميرا الدائرية", 25.0593, 55.2077, 45, 14, 0.95, 0.09, True),
    ("Business Bay", "الخليج التجاري", 25.1857, 55.2638, 40, 15, 1.1, 0.08, False),
    ("Arabian Ranches", "المرابع العربية", 25.0550, 55.2690, 55, 9, 1.05, 0.06, True),
    ("Dubai Hills Estate", "دبي هيلز استيت", 25.1100, 55.2440, 45, 11, 1.1, 0.07, True),
    ("Palm Jumeirah", "نخلة جميرا", 25.1124, 55.1390, 50, 10, 1.3, 0.06, True),
    ("Al Barsha", "البرشاء", 25.1130, 55.2000, 35, 13, 0.95, 0.08, True),
    ("Al Barsha South", "البرشاء جنوب", 25.0950, 55.2150, 35, 13, 0.95, 0.08, True),
    ("Mirdif", "مردف", 25.2200, 55.4200, 50, 10, 0.9, 0.06, True),
    ("Jumeirah Lake Towers", "أبراج بحيرات جميرا", 25.0693, 55.1413, 35, 12, 1.0, 0.07, False),
    ("Damac Hills", "داماك هيلز", 25.0250, 55.2500, 60, 7, 1.0, 0.04, True),
    ("Dubai Silicon Oasis", "واحة دبي للسيليكون", 25.1180, 55.3820, 55, 8, 0.85, 0.04, True),
    ("Al Furjan", "الفرجان", 25.0300, 55.1500, 50, 8, 0.9, 0.04, True),
    ("Deira", "ديرة", 25.2700, 55.3100, 40, 12, 0.8, 0.02, False),
]


def _recent(rng: random.Random, today: date, stale: bool) -> str:
    days = rng.randint(300, 420) if stale else rng.randint(4, 40)
    return (today - timedelta(days=days)).isoformat()


def real_estate_rows(today: date, seed: int = 11) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for name_en, name_ar, lat, lng, metro_en, metro_ar, popularity, tier, codes in COMMUNITIES:
        for code in codes:
            type_en, type_ar, size_f, _price_f, (beds_min, beds_max) = PROPERTY_TYPES[code]
            for deal, deal_ar in (("rent", "للإيجار"), ("sale", "للبيع")):
                size = round(850 * size_f * rng.uniform(0.85, 1.2) / 10) * 10
                if deal == "rent":
                    ppsf = 95 * tier * rng.uniform(0.85, 1.15) * (1.0 if code == "A" else 0.85)
                else:
                    ppsf = 1450 * tier * rng.uniform(0.85, 1.15) * (1.0 if code == "A" else 0.9)
                price = round(ppsf * size, -3)
                listings = max(
                    3, int(rng.gauss(40 * popularity * (1.0 if code == "A" else 0.4), 25))
                )
                thin = name_en in THIN_COMMUNITIES and code == "A"
                row: dict[str, Any] = {
                    "community_en": name_en,
                    "community_ar": name_ar,
                    "property_type_en": type_en,
                    "property_type_ar": type_ar,
                    "deal": deal,
                    "deal_ar": deal_ar,
                    "lat": lat,
                    "lng": lng,
                    "listings": listings,
                    "avg_price": price,
                    "price_per_sqft": round(ppsf, 1),
                    "avg_size_sqft": "" if thin else size,
                    "beds_min": "" if thin else beds_min,
                    "beds_max": "" if thin else beds_max,
                    "yoy_change_pct": "" if thin else round(rng.gauss(6.5 * (tier / 1.1), 4.0), 1),
                    "days_on_market": "" if thin else rng.randint(18, 75),
                    "service_charge_sqft": ""
                    if thin or deal == "rent"
                    else round(rng.uniform(11, 28), 1),
                    "metro_station_en": "" if thin else metro_en,
                    "metro_station_ar": "" if thin else metro_ar,
                    "schools_nearby": "" if thin else rng.randint(2, 14),
                    "popularity": popularity,
                    "updated_on": _recent(rng, today, name_en in STALE_COMMUNITIES),
                }
                if (name_en, code, deal) == MISSING_PRICE:
                    row["avg_price"] = ""
                rows.append(row)
    source, dup_en, dup_ar = NEAR_DUPLICATE_OF
    for row in [
        r for r in rows if r["community_en"] == source and r["property_type_en"] == "Apartments"
    ]:
        copy = dict(row, community_en=dup_en, community_ar=dup_ar, lat=25.0480, lng=55.2160)
        copy["popularity"] = row["popularity"] - 5
        rows.append(copy)
    return rows


def service_rows() -> list[dict[str, Any]]:
    return [dict(s) for s in SERVICES]


def area_rows() -> list[dict[str, Any]]:
    return [
        {
            "area_en": a[0],
            "area_ar": a[1],
            "lat": a[2],
            "lng": a[3],
            "response_minutes": a[4],
            "technicians": a[5],
            "price_factor": a[6],
            "area_share": a[7],
            "has_villas": a[8],
        }
        for a in AREAS
    ]


def to_csv(rows: list[dict[str, Any]]) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: ("true" if v is True else "false" if v is False else v) for k, v in row.items()}
        )
    return out.getvalue().encode()


def to_json(rows: list[dict[str, Any]]) -> bytes:
    return json.dumps(rows, ensure_ascii=False).encode()


GLOSSARY_REAL_ESTATE = [
    {"en": "Qamar Keys", "ar": "", "kind": "keep"},
    {"en": "Dubai Marina", "ar": "دبي مارينا", "kind": "term"},
    {"en": "Downtown Dubai", "ar": "وسط مدينة دبي", "kind": "term"},
    {"en": "Apartments", "ar": "شقق", "kind": "term"},
    {"en": "Villas", "ar": "فلل", "kind": "term"},
    {"en": "Townhouses", "ar": "تاون هاوس", "kind": "term"},
    {"en": "for rent", "ar": "للإيجار", "kind": "term"},
    {"en": "for sale", "ar": "للبيع", "kind": "term"},
]
GLOSSARY_SERVICES = [
    {"en": "Sahm", "ar": "", "kind": "keep"},
    {"en": "AC maintenance", "ar": "صيانة المكيفات", "kind": "term"},
    {"en": "Deep cleaning", "ar": "التنظيف العميق", "kind": "term"},
    {"en": "Book a visit", "ar": "احجز زيارة", "kind": "term"},
]

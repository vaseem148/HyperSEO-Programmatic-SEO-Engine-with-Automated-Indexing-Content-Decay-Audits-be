"""Built-in bilingual templates: the seed data, "start from a template" and the AI fallback.

Note what the templates do *not* contain: paragraphs of generic prose. Every sentence is a frame
around row values (prices, counts, distances, trends), so two pages differ because their data
differs. That is the unique-data principle the quality gates enforce.
"""

from typing import Any

from app.engine.spec import TemplateSpec

DEAL_LABEL_EN = "{{ 'Rent' if deal == 'rent' else 'Sale' }}"
PRICE_LABEL_EN = "{{ 'annual rent' if deal == 'rent' else 'price' }}"
PRICE_LABEL_AR = "{{ 'الإيجار السنوي' if deal == 'rent' else 'السعر' }}"

REAL_ESTATE: dict[str, Any] = {
    "url": "/{{ property_type_en|slugify }}-for-{{ deal }}-in-{{ community_en|slugify }}",
    "title": {
        "en": "{{ property_type }} for "
        + DEAL_LABEL_EN
        + " in {{ community }}: {{ listings|num }} listings",
        "ar": "{{ property_type }} {{ deal_ar }} في {{ community }}: {{ listings|count_ar('إعلان واحد', 'إعلانان', 'إعلانات', 'إعلاناً', 'إعلان') }}",
    },
    "meta": {
        "en": "Average "
        + PRICE_LABEL_EN
        + " {{ avg_price|aed }} ({{ price_per_sqft|aed }}/sq ft){% if yoy_change_pct is not none %}, {{ yoy_change_pct|pct }} year on year{% endif %}. Compare {{ listings|num }} {{ property_type|lower }} in {{ community }}.",
        "ar": "متوسط "
        + PRICE_LABEL_AR
        + " {{ avg_price|aed }} ({{ price_per_sqft|aed }} للقدم المربع){% if yoy_change_pct is not none %} وتغير سنوي {{ yoy_change_pct|pct }}{% endif %}. قارن {{ listings|count_ar('إعلان واحد', 'إعلانان', 'إعلانات', 'إعلاناً', 'إعلان') }} ضمن فئة {{ property_type }} في {{ community }}.",
    },
    "h1": {
        "en": "{{ property_type }} for " + DEAL_LABEL_EN + " in {{ community }}",
        "ar": "{{ property_type }} {{ deal_ar }} في {{ community }}",
    },
    "primaryKeyword": {
        "en": "{{ property_type|lower }} for {{ deal }} in {{ community }}",
        "ar": "{{ property_type }} {{ deal_ar }} في {{ community }}",
    },
    "sections": [
        {
            "kind": "intro",
            "body": {
                "en": "<p>{{ community }} has <strong>{{ listings|num }}</strong> {{ property_type|lower }} listed for {{ deal }}, with an average "
                + PRICE_LABEL_EN
                + " of <strong>{{ avg_price|aed }}</strong> and {{ price_per_sqft|aed }} per sq ft for a typical {{ avg_size_sqft|num }} sq ft home.{% if yoy_change_pct is not none %} Prices moved {{ yoy_change_pct|pct }} over twelve months{% if days_on_market %} and listings stay on the market for about {{ days_on_market }} days{% endif %}.{% endif %}</p>{% if metro_station %}<p>The nearest Metro station is {{ metro_station }}{% if schools_nearby %}, and {{ schools_nearby }} schools are within 3 km{% endif %}.</p>{% endif %}",
                "ar": "<p>يضم {{ community }} <strong>{{ listings|count_ar('إعلان واحد', 'إعلانان', 'إعلانات', 'إعلاناً', 'إعلان') }}</strong> ضمن فئة {{ property_type }} {{ deal_ar }}، بمتوسط "
                + PRICE_LABEL_AR
                + " <strong>{{ avg_price|aed }}</strong> و{{ price_per_sqft|aed }} للقدم المربع لمساحة نموذجية تبلغ {{ avg_size_sqft|num }} قدم مربع.{% if yoy_change_pct is not none %} تغيرت الأسعار بنسبة {{ yoy_change_pct|pct }} خلال اثني عشر شهراً{% if days_on_market %} ويبقى الإعلان معروضاً نحو {{ days_on_market|count_ar('يوماً واحداً', 'يومين', 'أيام', 'يوماً', 'يوم') }}{% endif %}.{% endif %}</p>{% if metro_station %}<p>أقرب محطة مترو هي {{ metro_station }}{% if schools_nearby %}، وتوجد {{ schools_nearby|count_ar('مدرسة واحدة', 'مدرستان', 'مدارس', 'مدرسة', 'مدرسة') }} ضمن 3 كم{% endif %}.</p>{% endif %}",
            },
        },
        {
            "kind": "table",
            "title": {
                "en": "Market snapshot (illustrative demo data)",
                "ar": "لمحة عن السوق (بيانات توضيحية تجريبية)",
            },
            "rows": [
                {
                    "label": {"en": "Average " + PRICE_LABEL_EN, "ar": "متوسط " + PRICE_LABEL_AR},
                    "value": "{{ avg_price|aed }}",
                },
                {
                    "label": {"en": "Price per sq ft", "ar": "السعر للقدم المربع"},
                    "value": "{{ price_per_sqft|aed }}",
                },
                {
                    "label": {"en": "Typical size", "ar": "المساحة النموذجية"},
                    "value": "{{ avg_size_sqft|num }} {{ 'قدم مربع' if is_ar else 'sq ft' }}",
                    "when": "avg_size_sqft > 0",
                },
                {
                    "label": {"en": "Bedrooms", "ar": "غرف النوم"},
                    "value": "{{ beds_min }}–{{ beds_max }}",
                    "when": "beds_max > 0",
                },
                {
                    "label": {"en": "Active listings", "ar": "الإعلانات النشطة"},
                    "value": "{{ listings|num }}",
                },
                {
                    "label": {"en": "Year on year", "ar": "التغير السنوي"},
                    "value": "{{ yoy_change_pct|pct }}",
                    "when": "not empty(yoy_change_pct)",
                },
                {
                    "label": {"en": "Days on market", "ar": "أيام العرض"},
                    "value": "{{ days_on_market|num }}",
                    "when": "days_on_market > 0",
                },
                {
                    "label": {"en": "Service charge", "ar": "رسوم الخدمة"},
                    "value": "{{ service_charge_sqft|aed(1) }} {{ 'للقدم المربع' if is_ar else '/ sq ft' }}",
                    "when": "service_charge_sqft > 0",
                },
                {
                    "label": {"en": "Nearest Metro", "ar": "أقرب مترو"},
                    "value": "{{ metro_station }}",
                    "when": "not empty(metro_station)",
                },
                {
                    "label": {"en": "Data as of", "ar": "تاريخ البيانات"},
                    "value": "{{ updated_on|date }}",
                    "when": "not empty(updated_on)",
                },
            ],
        },
        {
            "kind": "faq",
            "title": {"en": "Questions about {{ community }}", "ar": "أسئلة عن {{ community }}"},
            "items": [
                {
                    "q": {
                        "en": "How much does it cost to {{ 'rent' if deal == 'rent' else 'buy' }} {{ property_type|lower }} in {{ community }}?",
                        "ar": "كم تكلفة {{ 'استئجار' if deal == 'rent' else 'شراء' }} {{ property_type }} في {{ community }}؟",
                    },
                    "a": {
                        "en": "<p>The average "
                        + PRICE_LABEL_EN
                        + " is {{ avg_price|aed }}, about {{ price_per_sqft|aed }} per sq ft across {{ listings|num }} listings (illustrative demo data).</p>",
                        "ar": "<p>متوسط "
                        + PRICE_LABEL_AR
                        + " {{ avg_price|aed }}، أي نحو {{ price_per_sqft|aed }} للقدم المربع عبر {{ listings|count_ar('إعلان واحد', 'إعلانان', 'إعلانات', 'إعلاناً', 'إعلان') }} (بيانات توضيحية).</p>",
                    },
                },
                {
                    "q": {
                        "en": "Is {{ community }} close to the Metro?",
                        "ar": "هل {{ community }} قريب من المترو؟",
                    },
                    "a": {
                        "en": "<p>Yes: {{ metro_station }} is the closest station.</p>",
                        "ar": "<p>نعم، أقرب محطة هي {{ metro_station }}.</p>",
                    },
                    "when": "not empty(metro_station)",
                },
                {
                    "q": {
                        "en": "Are {{ property_type|lower }} in {{ community }} getting more expensive?",
                        "ar": "هل ترتفع أسعار {{ property_type }} في {{ community }}؟",
                    },
                    "a": {
                        "en": "<p>Prices changed {{ yoy_change_pct|pct }} over the last twelve months{% if days_on_market %}, and the average listing is on the market for {{ days_on_market }} days{% endif %}.</p>",
                        "ar": "<p>تغيرت بنسبة {{ yoy_change_pct|pct }} خلال الاثني عشر شهراً الماضية{% if days_on_market %}، ويبقى الإعلان المتوسط معروضاً {{ days_on_market|count_ar('يوماً واحداً', 'يومين', 'أيام', 'يوماً', 'يوم') }}{% endif %}.</p>",
                    },
                    "when": "not empty(yoy_change_pct)",
                },
            ],
        },
        {
            "kind": "related",
            "title": {"en": "More in {{ community }}", "ar": "المزيد في {{ community }}"},
            "limit": 6,
        },
        {
            "kind": "nearby",
            "title": {
                "en": "{{ property_type }} near {{ community }}",
                "ar": "{{ property_type }} بالقرب من {{ community }}",
            },
            "limit": 5,
        },
        {
            "kind": "cta",
            "title": {
                "en": "Talk to a {{ community }} specialist",
                "ar": "تحدث مع خبير في {{ community }}",
            },
            "body": {
                "en": "<p>Get a shortlist of {{ property_type|lower }} in {{ community }} that match your budget.</p>",
                "ar": "<p>احصل على قائمة مختارة من {{ property_type }} في {{ community }} تناسب ميزانيتك.</p>",
            },
            "button": {"en": "Request a shortlist", "ar": "اطلب قائمة مختارة"},
            "href": "#enquire",
        },
    ],
    "requiredFields": ["community", "property_type", "avg_price", "price_per_sqft", "listings"],
    "areaField": "community",
    "typeField": "property_type",
    "valueField": "popularity",
    "schemaType": "Place",
    "minWords": 100,
    "warnWords": 140,
    "minUniqueRatio": 0.12,
    "warnUniqueRatio": 0.16,
}

SERVICES: dict[str, Any] = {
    "url": "/{{ service_key }}/{{ area_en|slugify }}",
    "title": {
        "en": "{{ service }} in {{ area }} from {{ (base_price * price_factor)|aed }}",
        "ar": "{{ service }} في {{ area }} ابتداءً من {{ (base_price * price_factor)|aed }}",
    },
    "meta": {
        "en": "{{ service }} in {{ area }}: technicians arrive in about {{ response_minutes }} minutes, from {{ (base_price * price_factor)|aed }} {{ price_unit }}, with a {{ warranty_days }}-day warranty.",
        "ar": "{{ service }} في {{ area }}: يصل الفني خلال {{ response_minutes|count_ar('دقيقة واحدة', 'دقيقتين', 'دقائق', 'دقيقة', 'دقيقة') }} تقريباً، ابتداءً من {{ (base_price * price_factor)|aed }} {{ price_unit }}، مع ضمان {{ warranty_days|count_ar('يوماً واحداً', 'يومين', 'أيام', 'يوماً', 'يوم') }}.",
    },
    "h1": {"en": "{{ service }} in {{ area }}", "ar": "{{ service }} في {{ area }}"},
    "primaryKeyword": {"en": "{{ service|lower }} {{ area }}", "ar": "{{ service }} {{ area }}"},
    "sections": [
        {
            "kind": "intro",
            "body": {
                "en": "<p>{{ technicians }} {{ service|lcfirst }} technicians cover {{ area }}, reaching most homes in about <strong>{{ response_minutes }} minutes</strong>. Prices start at <strong>{{ (base_price * price_factor)|aed }}</strong> {{ price_unit }} and a typical visit takes {{ duration_hours }} hours.{% if has_villas %} Villa visits are available.{% endif %}</p>",
                "ar": "<p>يغطي {{ technicians|count_ar('فني واحد', 'فنيان', 'فنيين', 'فنياً', 'فني') }} لخدمة {{ service }} منطقة {{ area }}، ويصلون إلى معظم المنازل خلال <strong>{{ response_minutes|count_ar('دقيقة واحدة', 'دقيقتين', 'دقائق', 'دقيقة', 'دقيقة') }}</strong> تقريباً. تبدأ الأسعار من <strong>{{ (base_price * price_factor)|aed }}</strong> {{ price_unit }} وتستغرق الزيارة عادةً {{ duration_hours|count_ar('ساعة واحدة', 'ساعتين', 'ساعات', 'ساعة', 'ساعة') }}.{% if has_villas %} تتوفر زيارات للفلل.{% endif %}</p>",
            },
        },
        {
            "kind": "table",
            "title": {
                "en": "{{ service }} in {{ area }} at a glance",
                "ar": "{{ service }} في {{ area }} باختصار",
            },
            "rows": [
                {
                    "label": {"en": "Starting price", "ar": "السعر المبدئي"},
                    "value": "{{ (base_price * price_factor)|aed }}",
                },
                {
                    "label": {"en": "Response time", "ar": "وقت الاستجابة"},
                    "value": "{% if is_ar %}{{ response_minutes|count_ar('دقيقة واحدة', 'دقيقتان', 'دقائق', 'دقيقة', 'دقيقة') }}{% else %}{{ response_minutes|num }} min{% endif %}",
                },
                {
                    "label": {"en": "Technicians in area", "ar": "الفنيون في المنطقة"},
                    "value": "{{ technicians|num }}",
                },
                {
                    "label": {"en": "Typical duration", "ar": "المدة المعتادة"},
                    "value": "{% if is_ar %}{{ duration_hours|count_ar('ساعة واحدة', 'ساعتان', 'ساعات', 'ساعة', 'ساعة') }}{% else %}{{ duration_hours|num }} {{ 'hour' if duration_hours == 1 else 'hours' }}{% endif %}",
                },
                {
                    "label": {"en": "Warranty", "ar": "الضمان"},
                    "value": "{% if is_ar %}{{ warranty_days|count_ar('يوم واحد', 'يومان', 'أيام', 'يوماً', 'يوم') }}{% else %}{{ warranty_days|num }} days{% endif %}",
                },
                {
                    "label": {"en": "Customer rating", "ar": "تقييم العملاء"},
                    "value": "{{ rating|num(1) }} / 5",
                    "when": "rating > 0",
                },
                {
                    "label": {"en": "Jobs completed here", "ar": "الأعمال المنجزة هنا"},
                    "value": "{{ (jobs_completed * area_share)|round|int|num }}",
                    "when": "jobs_completed > 0",
                },
            ],
        },
        {
            "kind": "faq",
            "title": {"en": "{{ service }} questions", "ar": "أسئلة عن {{ service }}"},
            "items": [
                {
                    "q": {
                        "en": "How much is {{ service|lcfirst }} in {{ area }}?",
                        "ar": "كم تكلفة {{ service }} في {{ area }}؟",
                    },
                    "a": {
                        "en": "<p>From {{ (base_price * price_factor)|aed }} {{ price_unit }} (illustrative demo price).</p>",
                        "ar": "<p>ابتداءً من {{ (base_price * price_factor)|aed }} {{ price_unit }} (سعر توضيحي).</p>",
                    },
                },
                {
                    "q": {
                        "en": "How fast can a technician reach {{ area }}?",
                        "ar": "ما سرعة وصول الفني إلى {{ area }}؟",
                    },
                    "a": {
                        "en": "<p>About {{ response_minutes }} minutes on average, with {{ technicians }} technicians covering the area.</p>",
                        "ar": "<p>نحو {{ response_minutes|count_ar('دقيقة واحدة', 'دقيقتين', 'دقائق', 'دقيقة', 'دقيقة') }} في المتوسط، مع {{ technicians|count_ar('فني واحد', 'فنيان', 'فنيين', 'فنياً', 'فني') }} لتغطية المنطقة.</p>",
                    },
                },
            ],
        },
        {
            "kind": "related",
            "title": {"en": "Other services in {{ area }}", "ar": "خدمات أخرى في {{ area }}"},
            "limit": 6,
        },
        {
            "kind": "nearby",
            "title": {"en": "{{ service }} nearby", "ar": "{{ service }} في مناطق قريبة"},
            "limit": 4,
        },
        {
            "kind": "cta",
            "title": {
                "en": "Book {{ service|lcfirst }} in {{ area }}",
                "ar": "احجز {{ service }} في {{ area }}",
            },
            "body": {
                "en": "<p>Pick a slot and a technician confirms within the hour.</p>",
                "ar": "<p>اختر موعداً وسيؤكد الفني خلال ساعة.</p>",
            },
            "button": {"en": "Book a visit", "ar": "احجز زيارة"},
            "href": "#book",
        },
    ],
    "requiredFields": ["service", "area", "base_price", "response_minutes"],
    "areaField": "area",
    "typeField": "service",
    "valueField": "popularity",
    "schemaType": "Service",
    "minWords": 90,
    "warnWords": 115,
    "minUniqueRatio": 0.1,
    "warnUniqueRatio": 0.13,
}

AREA_GUIDE: dict[str, Any] = {
    "url": "/guides/{{ community_en|slugify }}",
    "title": {
        "en": "Living in {{ community }}: prices and transport",
        "ar": "العيش في {{ community }}: الأسعار والمواصلات",
    },
    "meta": {
        "en": "{{ community }} at a glance: {{ listings|num }} homes listed, average {{ avg_price|aed }}, {{ schools_nearby }} schools nearby.",
        "ar": "{{ community }} باختصار: {{ listings|num }} منزل معروض، بمتوسط {{ avg_price|aed }} و{{ schools_nearby|count_ar('مدرسة واحدة', 'مدرستان', 'مدارس', 'مدرسة', 'مدرسة') }} قريبة.",
    },
    "h1": {"en": "Living in {{ community }}", "ar": "العيش في {{ community }}"},
    "primaryKeyword": {"en": "living in {{ community }}", "ar": "العيش في {{ community }}"},
    "sections": [
        {
            "kind": "intro",
            "body": {
                "en": "<p>{{ community }} lists {{ listings|num }} homes at an average of {{ avg_price|aed }}.</p>",
                "ar": "<p>يعرض {{ community }} {{ listings|num }} منزلاً بمتوسط {{ avg_price|aed }}.</p>",
            },
        },
        {
            "kind": "related",
            "title": {"en": "Explore {{ community }}", "ar": "استكشف {{ community }}"},
        },
    ],
    "requiredFields": ["community", "avg_price"],
    "areaField": "community",
    "schemaType": "Place",
}

LIBRARY: dict[str, dict[str, Any]] = {
    "real_estate_listing": {
        "name": "Property type x deal x community",
        "description": "Rent and sale market pages per community and property type, with prices, trends, FAQs and nearby communities.",
        "keywords": ["property", "real estate", "rent", "sale", "apartment", "villa", "community"],
        "spec": REAL_ESTATE,
    },
    "services_area": {
        "name": "Service x area",
        "description": "Local service landing pages from a services dataset crossed with an areas dataset.",
        "keywords": ["service", "services", "cleaning", "repair", "maintenance", "area", "booking"],
        "spec": SERVICES,
    },
    "area_guide": {
        "name": "Community guide",
        "description": "One guide per community with market headline numbers and links to its pages.",
        "keywords": ["guide", "community", "neighbourhood", "living"],
        "spec": AREA_GUIDE,
    },
}


def library_spec(key: str) -> TemplateSpec:
    return TemplateSpec.model_validate(LIBRARY[key]["spec"])


def closest_template(description: str, columns: set[str]) -> str:
    """Pick the library template whose keywords and fields best match (AI fallback)."""
    text = description.lower()
    best, best_score = "real_estate_listing", -1.0
    for key, entry in LIBRARY.items():
        spec = TemplateSpec.model_validate(entry["spec"])
        score = float(sum(word in text for word in entry["keywords"]))
        needed = set(spec.required_fields)
        have = {c.removesuffix("_en").removesuffix("_ar") for c in columns} | columns
        if needed:
            score += 3.0 * len(needed & have) / len(needed)
        if score > best_score:
            best, best_score = key, score
    return best

# HyperSEO API

The backend of **HyperSEO**, a programmatic SEO engine. Structured data (Dubai communities, property
types, home services) and bilingual templates go in. Thousands of English and Arabic landing pages
come out, and quality gates hold back the ones that are too thin or too similar. The rest are
published with sitemaps, hreflang and JSON-LD, pushed to search engines and followed into the index.
Then the engine watches search data for pages that lose traffic, says since when and why, and
measures whether a refresh worked.

Frontend (Next.js dashboard and the published pages):
**[HyperSEO web](https://github.com/vaseem148/HyperSEO-Programmatic-SEO-Engine-with-Automated-Indexing-Content-Decay-Audits-fe)**

|         |                                                                                                        |
| ------- | ------------------------------------------------------------------------------------------------------ |
| Stack   | Python 3.12 · FastAPI · Pydantic v2 · SQLAlchemy 2 (async) + asyncpg · Alembic · PostgreSQL 16 · numpy |
| Search  | IndexNow and Google Search Console clients (httpx), or a clearly labelled simulator                    |
| Jobs    | PostgreSQL queue (`FOR UPDATE SKIP LOCKED`), progress over WebSockets with `LISTEN/NOTIFY`, no Redis   |
| AI      | Anthropic Python SDK, structured outputs, server-side model fallbacks, deterministic fallback for all  |
| Quality | 148 pytest tests (Hypothesis property tests), 88% coverage, ruff, mypy strict, CI                      |
| Runs on | Your computer with zero setup (embedded PostgreSQL); Dockerfile and Render + Neon blueprint included   |

## Two rules the code follows

1. **Data makes pages unique, not generated text.** Claude helps to write and translate _templates_
   and to plan refreshes. It never writes prose page by page. A page without enough data of its own
   is _held_: served with `noindex`, left out of the sitemaps, and no other page links to it. This is
   how the engine stays clear of Google's
   [scaled content abuse](https://developers.google.com/search/docs/essentials/spam-policies#scaled-content)
   policy.
2. **Integrations are honest.** IndexNow and Search Console have real protocol clients, tested
   against mocked transports. The demo projects have no public host and no Search Console property, so
   they run on a simulator. Everything it produces is stored as simulated and wears a "Simulated" badge
   in the interface.

## Contents

- [Run it](#run-it) · [What it does](#what-it-does) · [Architecture](#architecture) ·
  [Data model](#data-model) · [State machines](#state-machines)
- [One address for both languages](#one-address-for-both-languages) ·
  [How generation stays idempotent](#how-generation-stays-idempotent) ·
  [Quality gates and why](#quality-gates-and-why)
- [Indexing: what we use and what we deliberately don't](#indexing-what-we-use-and-what-we-deliberately-dont) ·
  [Search data and the simulator](#search-data-and-the-simulator)
- [How decay is detected](#how-decay-is-detected) ·
  [Refresh impact (diff-in-diff)](#refresh-impact-diff-in-diff) ·
  [Concurrency and speed](#concurrency-and-speed)
- [AI with fallbacks](#ai-with-fallbacks) · [Security](#security) ·
  [Configuration](#configuration) · [Testing](#testing) · [Docker and CI](#docker-and-ci) ·
  [Deploy](#deploy-render--neon) · [Limits](#known-limits) ·
  [Interview talking points](#interview-talking-points)

## Run it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/), and neither Docker nor PostgreSQL: in
development the API starts an embedded PostgreSQL 16 (`pgserver`) in `.pgdata/`, migrates it and
seeds the demo.

```bash
uv sync
uv run uvicorn app.main:app --port 4006
# http://localhost:4006/api/docs     interactive OpenAPI
# http://localhost:4006/api/health   database, migration, realtime listener, jobs, AI
```

The first start takes about 40 seconds because it simulates 16 months of search history. Then start
the [web app](https://github.com/vaseem148/HyperSEO-Programmatic-SEO-Engine-with-Automated-Indexing-Content-Decay-Audits-fe)
on port 3006.

Demo accounts, password `Demo@123`:

| Email                  | Role   | Can                                                                         |
| ---------------------- | ------ | --------------------------------------------------------------------------- |
| `owner@hyperseo.demo`  | Owner  | everything, including keys, Search Console credentials and members          |
| `editor@hyperseo.demo` | Editor | datasets, templates, generating, publishing, indexing, audits, refresh work |
| `viewer@hyperseo.demo` | Viewer | read everything, change nothing                                             |

The seed creates two fictional businesses. **Qamar Keys Realty** has 288 pages from 112 rows
(property type × rent or sale × community) and **Sahm Home Services** has 341 pages from a cross-join
of services and areas. Both contain thin rows and near-duplicates on purpose, so the gates have
something to hold, and both have planted decay to find. All prices are made up, and every page says
so. To start over, stop the API and delete `.pgdata/`.

## What it does

- **Datasets.** CSV or JSON. Column types are inferred (text, integer, decimal, boolean, latitude,
  longitude) and `name_en` / `name_ar` columns become one bilingual field. Row errors come back with
  line numbers. Every upload is a new version.
- **Templates.** Patterns for the address, title, description and H1, plus sections: intro, data
  table, nearby areas, FAQ, related links, call to action. Sections can be conditional. A template
  draws from one dataset or from the cross-join of two, filtered with a small expression language.
  Versions, live preview against any row, and a dry run that shows what would be held and why.
- **Generation.** An idempotent background job with live progress. Tested beyond 10,000 pages.
- **Internal links.** Related pages (same area, other types), nearby areas by haversine distance, hub
  pages per area and type, breadcrumbs, plus click depth, orphans and internal PageRank.
- **Publishing.** Everything at once, or a few pages a day. Sitemap index with child sitemaps,
  `robots.txt`, canonical, reciprocal hreflang with `x-default`, and JSON-LD (BreadcrumbList,
  FAQPage, ItemList, Place, Service).
- **Indexing.** Submissions, inspections within quota, a timeline per URL, indexation rate by template
  and by quality, time to index.
- **Decay audits.** A prioritised list of pages that lost traffic, each with a cause and evidence.
- **Refresh tasks.** From open to recovered or not recovered, decided by measurement.

## Architecture

```mermaid
flowchart TB
  dash([Dashboard])
  visitor([Visitor or crawler])
  subgraph web [Next.js, port 3006]
    proxy["/api/* proxy"]
    site["/site/... published pages (ISR)"]
  end
  subgraph api [FastAPI, port 4006]
    hub[WebSocket hub]
    routes[Routes and services]
    workers[Job workers]
    engine[Engine: render, gates, links]
    detector[Decay detector]
  end
  db[(PostgreSQL 16)]
  sim[Simulator]
  real[IndexNow, Search Console]
  claude[Claude]

  dash --> proxy --> routes
  visitor --> site -- page payload --> routes
  dash <-. live progress .-> hub
  routes -- "enqueue a job" --> db
  db -- "SKIP LOCKED" --> workers
  db -. NOTIFY .-> hub
  workers --> engine
  workers --> detector
  workers -- "demo projects" --> sim
  workers -- "real projects" --> real
  claude <-- "templates, refresh plans" --> routes
```

The interesting logic is pure and has no database in it, so tests, the dry run, the benchmark and the
job all run the same code:

```text
app/
  core/       config, database, embedded Postgres, jobs, realtime, security, errors, metrics
  engine/     expressions, sandboxed rendering, quality gates, MinHash, link graph, pipeline, SEO
  decay/      statistics, detector and diagnosis, diff-in-diff
  sim/        search simulator, per-project clock, evaluation harness
  ai/         Claude client with circuit breaker, the three AI features and their fallbacks
  modules/    auth, projects, datasets, templates, pages, publishing, indexing, search, audits
  seed/       demo data
  tasks.py    job handlers and periodic jobs
migrations/   Alembic
scripts/      concurrency.py, benchmark.py, evaluate_detector.py
tests/
```

## Data model

```mermaid
erDiagram
  workspaces ||--o{ memberships : has
  users ||--o{ memberships : joins
  users ||--o{ refresh_tokens : "signs in with"
  workspaces ||--o{ projects : owns
  projects ||--o{ project_secrets : "encrypts"
  projects ||--o{ quota_ledger : "spends"
  projects ||--o{ datasets : has
  datasets ||--o{ dataset_versions : versions
  projects ||--o{ templates : has
  datasets ||--o{ templates : feeds
  templates ||--o{ template_versions : versions
  templates ||--o{ generation_runs : logs
  templates ||--o{ pages : generates
  projects ||--o{ pages : has
  pages ||--o{ page_revisions : keeps
  pages ||--|| index_states : "is in"
  pages ||--o{ index_events : timeline
  pages ||--o{ indexnow_submissions : "sent as"
  pages ||--o{ url_inspections : "checked by"
  pages ||--o{ page_metrics_daily : earns
  pages ||--o{ page_query_weekly : "ranks for"
  projects ||--o{ decay_audits : runs
  decay_audits ||--o{ decay_findings : finds
  pages ||--o{ decay_findings : "flagged in"
  decay_findings ||--o| refresh_tasks : "leads to"
  pages ||--o{ refresh_tasks : "improved by"
  pages ||--o{ sim_scenarios : "ground truth"

  pages {
    uuid project_id UK
    text locale UK
    text path UK
    text status "draft, published, held, gone"
    jsonb content "everything a visitor sees"
    text content_hash "SHA-256 of content"
    int revision
    timestamptz lastmod
    text bucket "pass, warn, fail"
    float pagerank
  }
  indexnow_submissions {
    uuid project_id UK
    text url UK
    text content_hash UK
    text status
    int http_status
  }
  quota_ledger {
    text api PK
    text window PK "day or minute"
    timestamptz window_start PK
    int limit
    int remaining
  }
  page_metrics_daily {
    uuid page_id PK
    date day PK
    int clicks
    int impressions
    float position_sum "position x impressions"
  }
  decay_findings {
    text diagnosis
    float lost_clicks_month
    float confidence
    float priority
    date changepoint
  }
  refresh_tasks {
    text status
    timestamptz refreshed_at
    jsonb did "uplift and interval"
  }
```

`jobs`, `ws_tickets`, `sitemap_submissions` and `gsc_ingest_state` are left out for space.

## State machines

A page has a publishing status. What search engines think of it is tracked separately, per URL:

```mermaid
stateDiagram-v2
  direction LR
  [*] --> draft
  draft --> published : publish
  draft --> held : publish, but a gate failed
  published --> held : new data fails a gate
  held --> published : data is fixed
  published --> gone : its row is removed
  held --> gone : its row is removed
  gone --> draft : the row is back
```

```mermaid
stateDiagram-v2
  direction LR
  [*] --> discovered
  discovered --> submitted
  discovered --> crawled
  discovered --> excluded
  submitted --> crawled
  submitted --> indexed
  submitted --> excluded
  crawled --> indexed
  crawled --> excluded
  indexed --> submitted : content changed
  indexed --> excluded
  excluded --> submitted
  excluded --> crawled
  excluded --> indexed
```

Any other index transition is rejected. Each accepted one is written to `index_events` with its
reason and source, which is what the timeline on a page shows.

Refresh tasks go `open → in progress → refreshed → monitoring → recovered | not recovered`. People can
set the first three. Monitoring and the outcome are only ever set by the measurement.

## One address for both languages

`/en/villas-for-rent-in-dubai-marina` and `/ar/villas-for-rent-in-dubai-marina` share one English
slug.

- The pair is found by path, so hreflang cannot drift apart when one language changes.
- Arabic in a URL is percent-encoded whenever it is pasted into WhatsApp, a log or an IndexNow
  payload: `/ar/%D9%81%D9%84%D9%84-...` is long and unreadable.
- The price is that the Arabic address carries no Arabic keyword. The title, H1, breadcrumb and body
  do, and those are what a reader sees.

## How generation stays idempotent

Running a template twice on the same data must change nothing: no new revision, no new `lastmod`, no
resubmission to search engines. A sitemap whose `lastmod` moves every night teaches crawlers to ignore
it.

1. **A page has a natural key**: `(project, locale, path)`, with a unique constraint. The path comes
   from the template's URL pattern.
2. **A page has a content hash**: SHA-256 over everything a visitor sees, in canonical JSON.
3. **The upsert only touches rows whose hash changed.** Only then does `revision` go up, a
   `page_revisions` row appear and `lastmod` move. Figures that depend on the rest of the site, such as
   PageRank or the number of links in, are updated without a new revision.
4. **A row that disappears** turns its page into `gone`. The API answers 410 and the page leaves the
   sitemaps. If the row returns, the page comes back as a draft.
5. **Runs cannot interleave.** Ten clicks on "Generate" become one job, through a partial unique index
   on the job's dedupe key. The job then takes `pg_advisory_xact_lock` on the template and on the
   project, because hub pages are shared by every template.

Writes go out in batches of 500 inside one transaction, so a crash leaves the previous version intact.

## Quality gates and why

Google's policy on scaled content abuse does not ban generating pages. It bans generating many pages
that add nothing for the reader. So each page has to show that its data makes it different:

| Gate              | Warns at                                | Holds the page at         | Why                                         |
| ----------------- | --------------------------------------- | ------------------------- | ------------------------------------------- |
| `thin_content`    | under 280 words                         | under 150 words           | nothing to read                             |
| `unique_data`     | under 20% of words from the row         | under 12%                 | the rest is the same on every page          |
| `required_fields` |                                         | a required field is empty | "Average price: –" helps nobody             |
| `near_duplicate`  | the page that represents its cluster    | every other page in it    | 85% of the text is shared (Jaccard)         |
| `title_length`    | outside 30–65 characters (Arabic 25–65) | empty                     | cut off in results, or says too little      |
| `meta_length`     | outside 70–160 characters               |                           | same                                        |
| `title_unique`    | two pages share a title                 |                           | searchers cannot tell them apart            |
| `cannibalization` | two pages target the same keyword       |                           | they compete with each other                |
| `broken_links`    | a link points to a page that is gone    |                           | dead ends for visitors and crawlers         |
| `click_depth`     | more than 3 clicks from the home page   |                           | crawled late or never                       |
| `orphan`          | no page links to it                     |                           | hard to find at all                         |
| `hreflang`        | the other language is missing or held   |                           | an unreciprocated pair is ignored by Google |

- **How "words from the row" is counted.** The renderer wraps every value printed by `{{ ... }}` in
  invisible marker characters. After rendering, the gate knows which words are data and which are
  template, and then removes the markers.
- **How near-duplicates are found.** Comparing 10,000 pages pair by pair is 50 million comparisons.
  Instead: 5-word shingles, 64 MinHash values, 16 bands of 4 (LSH) to find candidates, then exact
  Jaccard on the candidates only. The page with the most data of its own represents the cluster.
- **Why the structural gates only warn.** Holding a page removes links, which changes depth, orphans
  and hreflang for other pages. If those gates could hold pages too, holds would cause more holds.

The thresholds for words and unique data can be set per template.

## Indexing: what we use and what we deliberately don't

| Channel                                                                                                        | Used?  | Why                                                                                                                                        |
| -------------------------------------------------------------------------------------------------------------- | ------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
| [IndexNow](https://www.indexnow.org/documentation)                                                             | Yes    | An open protocol for new and changed URLs, up to 10,000 per request. Bing, Yandex and others take part. Google does not.                   |
| [Search Console: sitemaps](https://developers.google.com/webmaster-tools/v1/sitemaps/submit)                   | Yes    | The supported way to tell Google about a sitemap.                                                                                          |
| [Search Console: URL Inspection](https://developers.google.com/webmaster-tools/v1/urlInspection.index/inspect) | Yes    | Says whether a URL is indexed and why not. 2,000 a day and 600 a minute per property, so the engine has to choose.                         |
| [Google Indexing API](https://developers.google.com/search/apis/indexing-api/v3/quickstart)                    | **No** | It only supports pages with `JobPosting` or `BroadcastEvent` data. Property pages have neither, however often blog posts suggest using it. |
| [Sitemap ping](https://developers.google.com/search/blog/2023/06/sitemaps-lastmod-ping)                        | **No** | Retired by Google in 2023.                                                                                                                 |

**The same content is never sent twice.** `indexnow_submissions` is unique on
`(project, url, content_hash)`. A request first claims its rows with
`INSERT … ON CONFLICT DO UPDATE … WHERE status = 'failed' RETURNING`, then sends only what came back. A
URL that was sent, or that another request is sending right now, comes back empty. Twenty parallel
submissions of the same 500 URLs send 500 URLs.

**Retries follow the protocol.** 429, 5xx and network errors are retried up to four times with
exponential backoff and full jitter, or after `Retry-After`. 400, 403 and 422 are final, because
repeating a wrong key does not make it right. Requests to one host are spaced out. The real client
refuses hosts that are not public, so a laptop cannot submit `localhost`.

**The inspection quota is a ledger, not a counter in memory.**

```sql
UPDATE quota_ledger SET remaining = remaining - :n
WHERE project_id = :project AND api = 'url_inspection'
  AND "window" = :window AND window_start = :start AND remaining >= :n
RETURNING remaining
```

No row back means the quota is used up, and the page is deferred to the next day. The day and the
minute window are taken together or not at all. With 30 left and 50 parallel requests, exactly 30 run.
The scheduler spends the quota in this order: never inspected, changed since the last inspection,
valuable but not indexed, then not checked for 30 days.

## Search data and the simulator

**Storage.** One row per page and day. The table grows in date order, which is what a BRIN index is made
for: it stores the lowest and highest day per block of pages instead of one entry
per row. In the seeded database the 236,025 daily rows have a 14 MB primary key and a **24 kB** BRIN
index on the date. Monthly partitions would also work. They would add work (creating next month's
partition, the partition key in every unique key) mainly to make deleting old months cheap, and at this
size a `DELETE` is fine. The whole seeded database is 91 MB.

**Average position** is stored as `position × impressions`. Averages of averages are wrong, sums can be
added up over any period.

**Real projects** read `searchAnalytics.query`: one request per day, paginated at 25,000 rows, only
final data (Search Console is 2–3 days behind), with a 16-month backfill on first use. Each day commits
together with its cursor, so a crash resumes where it stopped.

**Demo projects** use the simulator in `app/sim/core.py`. Every random number is a hash of
`(seed, page, query, day)`, so simulating 100 days at once or in ten steps gives the same result. It
models the ramp after indexing, the UAE weekend (Saturday and Sunday), a summer dip, a click-through
curve by position, slower indexing for thin pages, and six planted problems. The planted problems are
stored, which makes it possible to grade the detector. "Advance 7 / 30 days" runs the same simulator
for the next days.

## How decay is detected

Search Console data is incomplete for two to three days, so everything ends at today minus three.

```text
L     clicks in the last 28 days
P     clicks in the 28 days before
peak  best 28 days of the past year, before L
peers pages of the same template and language

adj       = (L / P)    / median of (L / P)    over the peers
adj_peak  = (L / peak) / median of (L / peak) over the peers

flag when  adj <= 0.75                                                 a sudden loss
       or  adj_peak <= 0.65 and the page is in a significant decline   a slow one

and only if  (expected - L) / sqrt(noise) >= 2.6     3.5 against the peak, which is biased upwards
             lost >= 10 clicks a month
             P >= 40 clicks, or peak >= 60

expected  = P x median of the peers                  or peak x median, for slow decay
lost      = (expected - L) x 30 / 28                 clicks a month
priority  = lost x confidence                        x 0.3 if it dropped the same way last year
```

- **Peers come first.** If the whole market drops 30% in summer, every page drops 30% and no page is to
  blame. Dividing by the median of the peers removes that.
- **Noise** is the Poisson variance of both windows. Hundreds of pages are tested at once, so the bar is
  higher than the usual two sigma.
- **Trend** is a Mann–Kendall test and a Theil–Sen slope on 16 weekly totals. Both use ranks or medians,
  so one viral day does not bend them.
- **When it started** is a single changepoint: the split of `log(1 + clicks)` that leaves the least
  squared error on both sides.

The cause is the first rule that fits:

| Diagnosis         | Rule                                                                                       |
| ----------------- | ------------------------------------------------------------------------------------------ |
| `cannibalization` | another page of ours picked up at least 40% of the lost impressions on this page's queries |
| `stale_data`      | the data is at least 180 days old and the page ranks at least 1 place lower                |
| `ranking_loss`    | the page ranks at least 2 places lower                                                     |
| `ctr_loss`        | impressions held, click-through rate fell by at least 25%                                  |
| `query_loss`      | one query explains at least 70% of the loss                                                |
| `demand_drop`     | none of the above: fewer people search                                                     |
| `seasonal_demand` | a demand drop or query loss that also happened in the same weeks last year                 |

### How good is it?

`uv run python scripts/evaluate_detector.py` simulates 20 sites with 240 pages each, plants 480
problems and compares:

```text
with cohort control: precision 0.981  recall 0.752  (368 flagged, 480 planted, 20 sites)
  scenario           planted  recall  diagnosis ok
  ranking_loss            80    0.96          1.00
  ctr_loss                80    0.69          1.00
  demand_drop             80    0.80          0.94
  seasonal_demand         80    0.78          0.61
  cannibalization         80    0.61          0.71
  stale_data              80    0.68          0.98
  recovered pages wrongly flagged: 0
without cohort control: precision 0.308  recall 0.896  (1395 flagged, 480 planted, 20 sites)
```

Comparing with peers is what makes it usable: without it, two out of three alerts are false. The
detector is tuned to be right when it speaks, so it misses some small losses on pages with few clicks,
and it is weakest at telling a seasonal drop from a general one. These numbers describe simulated data.
Real traffic is messier, and the thresholds would need checking against it. `tests/test_decay.py` fails
if precision or recall falls below a floor.

## Refresh impact (diff-in-diff)

Clicks went up after a refresh. Because of the refresh, or because October is always better than
August? The engine compares the page with up to five untouched pages from the same template and
language, matched on earlier traffic level and trend:

```text
uplift = (post / pre of the refreshed page) / (post / pre of its control pages) - 1

pre   28 days before the refresh
lag    7 days for recrawling, not counted
post  28 days after that
```

The 95% interval comes from 1,000 bootstrap samples of whole weeks, which keeps the weekday pattern
intact. A task is **recovered** when the lower end of the interval is above zero and the uplift is at
least 10%. In the demo, one refreshed page shows about +114% and counts as recovered. Another shows +58%
and does not, because its interval still includes zero.

## Concurrency and speed

`uv run python scripts/concurrency.py` runs against a started API:

```text
PASS  generate  10 requests -> 1 job (708 pages created); re-run: 0 created, 0 updated, 0 new revisions  [4.8s]
PASS  indexnow  20 x 500 URLs -> 500 sent, 9500 skipped as duplicates, 500 log rows, 500 distinct URLs (provider: simulated)  [2.7s]
PASS  quota     50 inspections, quota 30 -> 30 ran, 20 deferred, 0 left  [1.1s]
3/3 checks passed
```

`uv run python scripts/benchmark.py` generates 10,000 pages from a synthetic dataset (5,000 rows in two
languages, plus hubs). On a laptop (Ryzen 7 5825U) running on battery:

```text
Parse CSV            0.69 s  (5000 rows)
  render            31.84 s
  local_gates        5.97 s
  linking            4.08 s
  structural_gates   0.86 s
  total             42.75 s
Engine total        43.91 s  11676 pages (1676 hubs), 266 pages/s
Gates: 10000 pass, 0 warn, 0 held, 0 duplicate clusters
Full job, first run 106.34 s  110 pages/s  (created 11676, updated 0, unchanged 0, new revisions 11676)
Full job, re-run   53.42 s  219 pages/s  (created 0, updated 0, unchanged 11676, new revisions 0)
```

With the processor at full speed the same laptop reached 592 pages/s in the engine and 241 pages/s for
the full job. Rendering is three quarters of the engine's time: every page goes through the sandbox and
the HTML sanitiser, section by section. The gates take 7 seconds for the whole site, near-duplicate
search included, and linking takes 4. With `--database-url` the script also runs the real job against a
PostgreSQL database of your choice.

## AI with fallbacks

| Feature                      | With Claude                                                           | Without                                             |
| ---------------------------- | --------------------------------------------------------------------- | --------------------------------------------------- |
| Template writer              | a bilingual template from a description and the dataset's columns     | the closest template from the built-in library      |
| Arabic translation           | translates the template, keeping variables and the project's glossary | fills in glossary terms, lists the rest as missing  |
| Refresh plan for a lost page | titles, sections, questions and links based on the audit's evidence   | rules per diagnosis, built from the page's own data |

Every answer carries `source: "ai"` or `"fallback"`, and the interface shows which one it was. The
fallback never invents a translation.

To turn AI on, sign in with `ant auth login` or set `ANTHROPIC_API_KEY`, then restart. `GET
/api/ai/status` shows whether it works.

`app/ai/claude.py` is the only file that talks to the model:

- **Structured output**: `client.beta.messages.parse` with a Pydantic model. The result then goes
  through the same validation as a template written by hand.
- **Effort**: low for translation, medium for the rest.
- **Server-side fallback**: `fallbacks="default"` with the `server-side-fallback-2026-07-01` beta. If
  the model declines, the API answers with its fallback model in the same call. A test checks the exact
  request that SDK 2.22 sends, through a mocked transport.
- **Circuit breaker**: 45 seconds per call and no SDK retries. Wrong credentials switch AI off until a
  restart. Three timeouts or server errors in a row pause it for a minute.

## Security

- **Templates are untrusted code.** In plain Jinja2, `{{ ''.__class__.__mro__[1].__subclasses__() }}`
  leads to remote code execution. Templates run in `ImmutableSandboxedEnvironment` without a loader (no
  includes, no files), with `StrictUndefined` and autoescaping. The output passes an nh3 allow-list.
- **A template cannot hang the server either.** That needs no sandbox escape: two nested
  `range(100000)` loops print nothing and run for hours, and so do a macro that calls itself twice or
  `(10 ** 32) ** 32`. So `check_policy` walks the parsed template before it runs and only lets through
  `{% if %}`, one level of `{% for %}`, `range()` and a short list of filters. Loops stop at 100
  iterations, and each page has a CPU budget of 2 seconds (a normal page takes a few milliseconds). Previews
  render in a thread, so a slow template only slows down its author.
- **Filters are parsed, not evaluated.** Expressions such as `listings >= 5 and deal == "rent"` go
  through a small hand-written parser. `eval` is never used.
- **Search Console credentials are encrypted** with Fernet before they reach the database. The key comes
  from `SECRETS_KEY`. The API only returns the account's email and a fingerprint, never the file. The
  token address in an uploaded file has to be Google's own, otherwise a crafted file could make the
  server call any address (SSRF).
- **CSV export** puts a `'` in front of values that start with `=`, `+`, `-`, `@`, a tab or a line break,
  so a page title cannot run as a formula in Excel.
- **Sessions**: Argon2id, 15-minute access tokens, rotating refresh tokens in an httpOnly cookie. A
  replayed refresh token revokes the whole family. Fifteen seconds of grace cover two tabs refreshing at
  the same moment.
- **WebSockets** open with a single-use ticket that lives 30 seconds, and the `Origin` is checked.
- **Roles** are checked in the service layer, in one place (`require_project`). Someone else's project
  answers 404, not 403.
- In production the API refuses to start without a real `JWT_SECRET` and `SECRETS_KEY`.

## Configuration

Everything has a working default for development. [`.env.example`](.env.example) has the details.

| Variable                                           | Default                 | Meaning                                                       |
| -------------------------------------------------- | ----------------------- | ------------------------------------------------------------- |
| `ENV`                                              | `development`           | `production` requires the secrets below                       |
| `DATABASE_URL`                                     | embedded PostgreSQL     | Neon: the direct connection string, not the pooled one        |
| `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`                  | 10, 10                  | 4 and 4 on Render's free plan                                 |
| `WEB_ORIGIN`                                       | `http://localhost:3006` | CORS, WebSocket origin check, canonical URLs of demo projects |
| `WEB_REVALIDATE_URL`, `REVALIDATE_SECRET`          | local web app           | lets the API drop cached pages after a publish                |
| `JWT_SECRET`                                       | development only        | required in production, 32 characters or more                 |
| `SECRETS_KEY`                                      | development only        | required in production, Fernet key for stored credentials     |
| `COOKIE_SECURE`                                    | on in production        | sends the refresh cookie over HTTPS only                      |
| `AI_ENABLED`, `ANTHROPIC_API_KEY`                  | on, none                | see [AI with fallbacks](#ai-with-fallbacks)                   |
| `ANTHROPIC_MODEL`, `AI_TIMEOUT_SECONDS`            | `claude-opus-5-5`, 45   |                                                               |
| `DATASET_MAX_BYTES`, `MAX_PAGES_PER_TEMPLATE`      | 5 MB, 40,000            | also 50,000 rows and 80 columns per dataset                   |
| `INSPECTION_DAILY_QUOTA`, `…_MINUTE_QUOTA`         | 2,000, 600              | Google's limits per property                                  |
| `RUN_JOBS`, `JOB_WORKERS`                          | on, 2                   | workers run inside the API process                            |
| `SEED_ON_EMPTY`, `RATE_LIMIT_ENABLED`, `LOG_LEVEL` | on, on, `INFO`          |                                                               |

## Testing

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy app tests scripts
uv run pytest --cov=app          # 148 tests, 3 to 4 minutes, 88% coverage
```

Each run gets a fresh database: a throwaway embedded PostgreSQL, or `TEST_DATABASE_URL` in CI. The suite
empties every table, so it never looks at `DATABASE_URL`. No test touches the network.

| File                                                 | What it covers                                                                                  |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `test_engine.py`                                     | gates, MinHash against exact Jaccard, link graph, sitemaps, JSON-LD                             |
| `test_expr_render.py`                                | Hypothesis on the expression parser, sandbox escapes, render limits, formatting                 |
| `test_generation.py`                                 | idempotency, parallel runs, gone and returning rows, roles, publishing                          |
| `test_indexing.py`                                   | exact IndexNow and Search Console requests, retries, parallel submissions, quota, state machine |
| `test_decay.py`                                      | statistics, every diagnosis, precision and recall floors, diff-in-diff                          |
| `test_audits_seed.py`                                | the demo end to end: scenarios found, weekly audit through the queue, a refresh measured        |
| `test_ai.py`                                         | the real SDK on a mocked transport: request, refusal, breaker, fallbacks                        |
| `test_jobs.py`                                       | retries with backoff, lost workers, parallel claims, the scheduler                              |
| `test_access.py`, `test_realtime.py`, `test_seed.py` | sign-in and token rotation, tickets and origin check, an interrupted seed starts over           |

## Docker and CI

```bash
docker build -t hyperseo-api .
docker run -p 4006:4006 -e DATABASE_URL=... -e JWT_SECRET=... -e SECRETS_KEY=... -e WEB_ORIGIN=... hyperseo-api
```

The image is `python:3.12-slim` with uv and production dependencies only, runs as a non-root user and
has a health check. Migrations run at startup, and the demo is only seeded into an empty database.

[CI](.github/workflows/ci.yml) runs ruff, the format check, mypy and the tests against `postgres:16`,
then builds the image.

A production-like start was checked without Docker: an environment from `uv sync --frozen --no-dev`,
`ENV=production` and a separate PostgreSQL. Migrations and the seed ran, `/api/health` answered 200, and
memory peaked at 252 MB.

## Deploy (Render + Neon)

1. Create a [Neon](https://neon.tech) project and copy the **direct** connection string, the one without
   `-pooler` in the host. `LISTEN/NOTIFY` needs a session that stays open, and PgBouncer does not keep
   one, so with the pooled string live progress would silently stop working.
2. Seed it once from your computer. The seed needs about a minute of CPU time, which takes far longer
   on a small free server:

   ```bash
   DATABASE_URL="postgresql://..." uv run uvicorn app.main:app --port 4006   # wait for seed_done, then stop
   ```

3. In Render, create a Blueprint from this repository ([`render.yaml`](render.yaml)). Set `DATABASE_URL`,
   `SECRETS_KEY`, `WEB_ORIGIN`, `WEB_REVALIDATE_URL` and `REVALIDATE_SECRET`. `JWT_SECRET` is generated.
4. Set `API_URL`, `NEXT_PUBLIC_WS_URL` and the same `REVALIDATE_SECRET` in the web app.

A free server sleeps when nobody visits, and jobs sleep with it. When it wakes up, the demo catches up on
the missed days by itself.

## Known limits

- The demo has never met a real search engine. The IndexNow and Search Console clients follow the
  documentation and are tested against mocked transports, not against a live property.
- The Docker image and the Render + Neon setup have not been tried yet: the development machine has no
  Docker. The production-like start above ran the same steps without it, and CI builds the image.
- Workers live in the API process. That suits one small server. For more, run a second process with
  `RUN_JOBS=true` and switch it off in the web-facing one: the queue already allows it.
- The rate limiter counts per process. Nothing correct depends on it, quotas are in PostgreSQL.
- Generation holds one transaction per template, so a very large template keeps it open for minutes.

## Interview talking points

- **Why hold pages at all?** Because the easy part of programmatic SEO is making pages, and the hard part
  is not making bad ones. The gates turn a spam policy into numbers that can be tested.
- **Idempotency by content hash.** One hash decides about revisions, `lastmod`, IndexNow and inspections.
  Run it every night and nothing happens until the data changes.
- **Let the database decide races.** A partial unique index for jobs, `ON CONFLICT … RETURNING` for
  submissions, a conditional `UPDATE` for the quota. No locks in application code, and it still holds with
  several servers.
- **Compare with peers before blaming a page.** One division by a median takes precision from 0.31 to
  0.98.
- **Build the simulator so that it can prove you wrong.** Planted problems give the detector a grade. The
  weak spots are in the table above, not hidden.
- **Causal, not just "up 40% since".** Control pages and a bootstrap interval are the difference between
  measuring a refresh and congratulating yourself.
- **Say no to the wrong API.** Google's Indexing API would be easy to call and is wrong for these pages.
- **Where AI belongs.** Templates and plans, where one result is reviewed by a person, not 10,000 pages
  nobody reads.

# UK Postcode Motor Pricing Feature Pipeline

Self-updating, reproducible UK postcode geospatial & property enrichment pipeline designed for motor insurance pricing (**Theft**, **TPPD / Collisions**, **TPBI / VRU**, and **Severity**).

All datasets are built from **free, commercially-usable UK open data** (OGL / ODbL / CDLA-Permissive) and assembled into a single tabular Parquet/CSV file with an auto-generated interactive HTML Data Dictionary.

---

## Downloading Pre-Built Releases (Fastest)

Pre-built, validated full-UK snapshots (`postcodes_uk_YYYYMMDD.parquet`, `.metadata.json`, and `data_dictionary.html`) are published under **GitHub Releases**:

* **Browser (Windows / macOS):** Download directly from [Releases](https://github.com/serband/UK-Postcodes-Enriched/releases).
* **CLI (PowerShell / Terminal, requires `gh auth login`):**
  ```bash
  gh release download --repo serband/UK-Postcodes-Enriched --pattern "*.parquet"
  ```

---

## Quickstart (Rebuild from Scratch on Windows & macOS)

Only **Git** and **[uv](https://docs.astral.sh/uv/getting-started/installation/)** are required. No raw data is committed to Git—everything downloads and builds reproducibly from code.

```bash
# 1. Clone the repository
git clone https://github.com/serband/UK-Postcodes-Enriched.git
cd UK-Postcodes-Enriched

# 2. Install locked Python 3.12 environment (cross-platform via uv.lock)
uv sync --locked

# 3. Download all upstream sources, build Silver tables, validate, assemble Gold + CSV + HTML Data Dictionary
uv run postcode update all --csv
```

> **Windows PowerShell tip:** Install `uv` with `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`, then run the exact same commands above.

---

## Included Data Sources (13 Sources · 250 Columns)

| Source | Refresh Cadence | What It Provides |
| :--- | :--- | :--- |
| **ONS Postcode Directory (ONSPD)** | Quarterly (auto-discovered) | Master postcode spine, BNG/WGS84 coordinates, LSOA/OA, 2021 Urban/Rural, OAC21, 2025 IMD + normalized `imd_pct_rank` |
| **OpenStreetMap (Geofabrik)** | Monthly (ETag tracked) | Street class, speed limits + UK defaults, 2-core cul-de-sac detection, rat-run centrality, junctions, roundabouts, sharp bends, land-use mix, escape routes, VRU/NTE POIs |
| **HM Land Registry Price Paid (PPD)** | Monthly (5-year rolling) | Credibility-adjusted house prices (`postcode -> sector -> district`), property type mix, 3 km surrounding fleet value, 3 km wealth & IMD contrast |
| **Overture Maps Buildings** | Monthly (STAC auto-discovered) | Near-100% UK building footprints, heights, spacing (detached vs. terraced), detached outbuildings/garages, road setback, street canyon width |
| **OS Terrain 50** | Annual (OS Data Hub API) | Elevation, local slope gradient (`deg` & `%`), 250m max slope & relief, 500m valley/hilltop relative elevation |
| **DfT STATS19** | Annual (last 5 years) | Collision counts, KSI counts & severity rate, multi-vehicle, junction, darkness, wet/icy, pedestrian & cyclist casualties |
| **data.police.uk** | Monthly (24-month rolling) | Vehicle crime & residential burglary counts (250m / 1km / 3km) + smoothed YoY trends |
| **DfT AADF Traffic Counts** | Annual (ETag tracked) | Actual daily motor vehicle flow, HGV/lorry share, pedal cyclist & motorcycle flows (nearest + 1 km / 3 km corridors) |
| **Domestic EPC Open Data (GB)** | Quarterly (E&W token/drop-in + Scotland auto-download) | House vs. flat / bungalow / maisonette, built form, interior floor area (`m²`), construction era, tenure, SAP score, `£/m²` (E&W) |
| **Environment Agency Flood Risk (England)** | Periodic (auto-probed) | Long-term flood risk counts & band, groundwater risk, RoFRS river/sea counts & share, Flood Warning/Alert Areas, historic flood outlines (1946+) |
| **ONS Census 2021 (E&W OA)** | Decennial (Nomis bulk ZIPs) | Population density, household count, cars/vans per household, WFH, commute mode & estimated commute distance |
| **DfE GIAS Schools (England)** | Daily (auto-discovered) | Distance to nearest school/primary/secondary, phase, pupil headcount/capacity, counts & pupil sums within 500m / 1km |

### Optional: Enabling EPC Open Data (England & Wales)

1. Sign in at [Get energy performance of buildings data](https://get-energy-performance-data.communities.gov.uk/) with **GOV.UK One Login** and generate a bearer API token.
2. Copy `.env.example` to `.env` (gitignored) and paste your token:
   ```dotenv
   EPC_API_TOKEN=your_bearer_token_here
   ```
3. Run:
   ```bash
   uv run postcode update epc
   uv run postcode update all --rebuild-only
   ```
*(Alternatively, download the domestic bulk CSV/ZIP manually into `data/bronze/epc/`—the pipeline detects local drop-in files automatically if no token is set.)*

---

## CLI Commands

```bash
# Refresh all sources (skips unchanged upstream files via data/bronze/manifest.json)
uv run postcode update all --csv

# Download & build optional EPC Open Data (requires EPC_API_TOKEN in .env)
uv run postcode update epc

# Refresh a single source (e.g. ppd, epc, flood, census, schools)
uv run postcode update ppd --csv

# Rebuild Gold + HTML Data Dictionary offline from cached Silver tables (no network calls)
uv run postcode update all --rebuild-only --csv

# Resilient run: keep going if one upstream API is temporarily unavailable
uv run postcode update all --continue-on-error --csv

# Run automated QA validation gate on the latest Gold table
uv run postcode validate

# View tracked upstream release versions
uv run postcode status

# Regenerate docs/data_dictionary.html
uv run postcode docs

# Publish latest Gold Parquet + metadata + HTML dictionary as a GitHub Release
uv run postcode publish --tag v2026.12-v2
```

---

## Outputs & Auditability

* `data/gold/postcodes_latest.parquet` / `.csv` — Enriched tabular rating dataset
* `data/gold/postcodes_<scope>_YYYYMMDD.metadata.json` — Full audit record (Git commit SHA, config snapshot, validation report, and exact upstream release IDs/ETags)
* `docs/data_dictionary.html` — Interactive offline HTML data dictionary with search, category filter, null-rate bars, and live distributions

---

## Configuration & Scaling

Edit `config/pipeline.yaml` to change scope (`scope.postcode_prefix: "SW1A"` for fast pilot iteration, or `null` for full UK), buffer radii, or rolling windows.

## Development & Tests

```bash
uv run pytest -v
```

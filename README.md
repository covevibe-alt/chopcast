# Chopcast

A turbulence forecast for any flight. Pick two airports, a departure time and an aircraft. Chopcast flies the route minute by minute through the latest NOAA weather model run and shows:
- where the bumps are;
- how the wind changes the flight time;
- what the runways will be like;
- which official warnings and pilot reports touch your route.

Everything runs in the browser from static files. A small Python job refreshes the data.

## What's in it

**My flight**
- Verdict in plain words, flight time, local arrival time, wind effect, and how this aircraft rides compared with an A320.
- Ride chart, one bar per minute, coloured smooth / light / moderate / severe / extreme, with the altitude profile, storm markers and SIGMET spans.
- Route map over the turbulence field at any flight level. Pan and zoom, with optional wind arrows, storm cells, SIGMET polygons and pilot reports. Hovering a chart moves the aircraft along the map.
- Cross-section of every level from FL100 to FL450 along the whole route. A strip of cards compares cruise levels, and clicking one re-runs the forecast at that level.
- Head/tailwind along the track.
- Take-off and landing:
  - likely runway, cross- and headwind, with a compass;
  - the latest METAR (with gusts) is used instead of the model when the time is close to now.
- SIGMETs the flight passes through, checked against area, altitude and validity time.
- Recent pilot turbulence reports near the track.
- Thunderstorms per tenth of the flight, plus a line from live US radar (strongest echo and storm top near the route) when the route crosses it.
- Compared with the last 30 days: one bar per day for this route at cruise height, from NOAA analyses, with your flight's forecast at the end and a rougher / about usual / calmer verdict.
- Saved flights (localStorage) and shareable links (`#AMS-JFK-B789-20261220-1145`).

**Live map**
- The whole globe at any flight level and any forecast hour (48 h, 3-hourly).
- Shading by turbulence or jet-stream speed, plus optional wind arrows, storms, US radar with lightning, SIGMETs and pilot reports.
- Bumpiest routes of the last 30 days: 48 well-known routes ranked, with a daily sparkline and how each looks in the current forecast.
- Hover readout of EDR and wind at the cursor.

Light and dark themes are included, and the layout works down to 360 px.

## How the forecast is made

| Step | Where |
|---|---|
| Download only the needed GRIB messages from NOAA GFS 0.5° (open data on AWS), using `.idx` byte ranges. That is ~12 MB per forecast hour, not 500 MB. | `chopcast/ingest.py` |
| Compute six clear-air-turbulence diagnostics on 12 pressure levels: vertical wind shear, Ellrod TI1 and TI2, inverse Richardson number, horizontal temperature gradient, and Brown. Remap each onto a log-normal EDR climatology, then blend them. | `chopcast/turbulence.py` |
| Fit the blend to NOAA's Graphical Turbulence Guidance: `ln EDR = 0.495 + 1.096 ln blend`, fitted on matched times and levels (FL200–FL390). Pattern correlation with GTG is 0.78–0.88; on JFK→LHR at FL360 the route mean is 0.209 vs GTG 0.207. Refit with `scripts/calibrate.py`. | `turbulence.CAL_A/CAL_B` |
| Below the GTG fit (600–700 hPa, ~FL140–FL100) there is no free GTG to fit to. Keep each level's median (in-situ EDR climatology has these heights no calmer than cruise) but narrow the spread to 0.9: the diagnostics have little skill there against pilot reports and over-forecast moderate. Check with `scripts/calibrate.py --pireps`. | `turbulence.LOW_SPREAD` |
| Add mountain-wave turbulence, as GTG does, from what drives the waves: rough terrain (GFS surface height, max − min within ±1°, 500 → 2000 m), strong flow across it (700–500 hPa wind along the terrain slope, 12 → 25 m/s) and a stable layer (N 0.004 → 0.010 s⁻¹). Each factor runs 0–1 and their product × 0.34 is the mountain-wave EDR up to 3 km above the terrain. Higher up the waves keep 65% of that and get the rest back where they are likely to break (Richardson number below 1, or a critical level where the wind in the low-level direction drops below half). So strong flow over the Rockies, Alps or Andes reads moderate (0.22–0.34); flat land and oceans are untouched. The result is the larger of the clear-air and mountain-wave EDR, as in GTG. | `turbulence.mountain_wave_edr` |
| Derive a storm index (0–3) from CAPE and convective precipitation rate. | `turbulence.storm_index` |
| Thin to a 1° grid and quantise: EDR ×250 as uint8, u/v as int8 m/s, 10 m wind, and storm (the strongest 0.5° cell within ±0.5°, so small cells aren't dropped). Each forecast hour's 2.5 MB of planes is stored losslessly as an 8-bit grayscale PNG (~1.25 MB), which every static host serves and the browser decodes with colour management off. | `ingest.process_hour` |
| Also write the same planes unthinned at 0.5° to `hr/h{FFF}.png` (same order and encoding, 720 bytes per row, each plane 361 rows × 720 columns, row 0 = 90°S, column 0 = 180°W, so point (j, i) is lat −90 + 0.5 j, lon −180 + 0.5 i). EDR there gets only a light smoothing (80% own value) against single-cell noise, so the route line keeps its small-scale ups and downs (about twice the step-to-step variation of the 1° line). ~3.8 MB per hour, rows stored with PNG's "sub" filter. `manifest.json` points to them with `"hr": {"res": 0.5, "path": "hr/"}`. | `ingest.process_hour` |
| Pull SIGMETs (international plus US), pilot reports (6 h rolling window) and METARs for every listed airport from the Aviation Weather Center. | `chopcast/obs.py` |
| Pull the latest US radar mosaic, echo tops and lightning density from NOAA MRMS (open data on AWS), max-pooled to 0.05° / 0.25°. | `chopcast/radar.py` |
| Run the same diagnostics on the 00Z and 12Z analyses of the last 30 days; keep the roughest of FL300/FL340/FL390 on a 2° grid, one plane per day (~0.3 MB), and rank well-known routes. Cached per cycle, so each day only fetches two new analyses. | `chopcast/history.py` |
| In the browser, fly the great circle with climb, cruise and descent. Ground speed comes from airspeed plus the along-track wind. Sample EDR and wind every minute, interpolating in log-pressure between levels and linearly between forecast hours. | `web/engine.js` |
| Scale the ride for the aircraft by airspeed ÷ wing loading, relative to an A320 (gust-response relation), clamped to 0.6–1.5. | `web/aircraft.js` |

Ride levels use EDR (m^⅔ s⁻¹), already scaled for the aircraft:

| Level | EDR |
|---|---|
| smooth | < 0.13 |
| light | 0.13–0.22 |
| moderate | 0.22–0.34 |
| severe | 0.34–0.46 |
| extreme | ≥ 0.46 |

These follow the thresholds used with GTG for a mid-size airliner. The blend is calibrated to GTG, not to aircraft EDR reports directly, so treat the categories as indicative. Use it to set expectations, not to make safety decisions.

## Run it locally

```bash
pip install -r requirements.txt
python -m chopcast.ingest --out web/data     # newest complete GFS run, hours 0–48 (~1 min)
python -m chopcast.obs --out web/data        # SIGMETs, PIREPs, METARs (~5 s)
python -m chopcast.radar --out web/data      # US radar, storm tops, lightning (~5 s)
python -m chopcast.history --out web/data    # 30 days of analyses (~3 min first time, cached after)
python -m http.server -d web 8000            # open http://localhost:8000
```

`web/data/airports.json` and `web/data/land.json` are checked in. Rebuild them with `python scripts/build_reference.py`, which needs the OurAirports `airports.csv` and `runways.csv` plus Natural Earth 50 m land in `dl/`.

## Deploy

Any static host works. The site is `web/`, and the two jobs only write into `web/data/`.

- `chopcast.ingest` and `chopcast.history`: every 6 hours, about 4 h after 00/06/12/18 UTC.
- `chopcast.obs` and `chopcast.radar`: every 15 minutes.

`.github/workflows/update.yml` does this on GitHub Actions and publishes to GitHub Pages. Forecast grids and history are cached between runs, so the 15-minute job only refreshes observations and radar. `manifest.json` carries `code`, a hash of `chopcast/ingest.py` and `chopcast/turbulence.py`; `--if-newer` rebuilds when a newer GFS cycle is out or when that hash differs, so a push that changes the grids takes effect right away. The grid cache (~100 MB with the 0.5° files) is only saved after a rebuild. To set it up: push the repo, then in Settings → Pages choose "GitHub Actions" as the source and run the workflow once. Writes are atomic (`*.tmp` then rename), so a cron job can safely overwrite a live directory.

## Tests

```bash
python -m pytest -q tests            # ingest: regridding, 0.5° layout, .idx parsing, diagnostics, mountain waves, storm index, PIREP parsing, PNG, rebuild stamp, history
node --test tests/engine.test.mjs    # engine: ISA, great circle, sampling, flight profile, wind, aircraft, runways, time zones, SIGMETs, history
```

## Data and credits

- Weather: NOAA Global Forecast System, MRMS radar (public domain) and NOAA Aviation Weather Center data API.
- Airports and runways: OurAirports (public domain).
- Coastlines: Natural Earth (public domain).
- Time zones: timezonefinder.

## Not included

These would need paid or keyed data sources:
- Flight-number lookup and schedules.
- Live aircraft positions.
- Radar outside the US (no free global mosaic).

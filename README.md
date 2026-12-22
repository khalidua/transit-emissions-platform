# Transit emissions platform

A transit planner can compare two bus fleets on the same scheduled service. This development branch includes a local demonstration, the editable design and the test protocols. The demonstration uses six Boston trips to show how an assumed fleet mix and estimated travel times affect running CO₂.

## Run a comparison

Use a disposable single-user Linux environment. The local database uses loopback trust authentication and gets a fresh directory at each launch. The example serves only localhost. The prototype has a reduced input schema, two test accounts and a single job queue. Keep the demo isolated from agency systems.

Install Java 21, Node 24 with npm, Python 3.12, curl, PostgreSQL 17 server and client, and the R environment below. Run as an unprivileged user. Put initdb, pg_ctl and psql on PATH. Use an isolated Python environment.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r poc/requirements.txt
    bash demo.sh

The first launch downloads the reference schedule and observations, verifies their digests, builds a local route model, and prepares the JVM and browser assets. Open http://127.0.0.1:18565 and enter the temporary analyst password shown in the terminal. Stop with Ctrl+C. Each subsequent launch starts a fresh database. The restart test keeps the same database while restarting Spring.

1. Run fleet A with timetable speeds. Expect about 56.066 kg on 43.678 km.
2. Keep the timetable and select B. Half the bus kilometres now use 2018 vehicles. Expect about 54.641 kg. The comparison computes differences from unrounded values.
3. Run both again with the route model. The experiment yielded 58.073 kg for A and 56.577 kg for B. Reload the page and sign in again to reopen the latest run.
4. The model is experimental. On held-out April 2024 intervals the historical median was more accurate. The exercise tests interoperability. These are hypothetical inventories, with no direct exhaust measurements.

## R runtime

Use R 4.5.2 with a C++17 compiler, GDAL, GEOS, PROJ and its data, udunits2, libcurl, OpenSSL, libuv and XML development libraries. The tested host used Debian 13. Install dependencies in a separate R library. Pin the four transport packages with the following R commands. The complete observed environment is in experiments/versions.csv. Use matching builds of sf, terra and units for numerical comparisons.

    options(repos=c(CRAN="https://cran.r-project.org"))
    install.packages("remotes")
    pins <- c(Rcpp="1.1.2", geometries="0.2.5", sfheaders="0.4.5", gtfsio="1.2.2",
              gtfstools="2.0.1", gtfs2gps="3.0-0", gtfs2emis="0.2.0")
    for (pkg in names(pins)) remotes::install_version(pkg,version=pins[[pkg]],upgrade="never")

The setup instructions describe the pinned target. The reported runs used locally extracted R binaries and Debian libraries plus compiled sources. The install script does not provision the host.

## Reproduce the tests

Use a local Chromium binary and set CHROMIUM to its absolute path. From the repository root, run each test in its own session.

    set -o pipefail
    bash demo.sh verify | tee integration.log
    (cd poc && python reference.py ../integration.log)
    bash demo.sh network | tee network.log
    python experiments/network_check.py network.log

The network test saves over two million rows across six runs. Allow several GB for database files and temporary outputs. A one-worker run and a two-worker run process the same six batches. The browser test checks sign-in, disabled access, duplicate submissions and reopening a result. The reference script recalculates emissions directly in R using the central durations from the browser run. Archived uncertainty bounds require the private sample package.

The application design adds operator-provisioned accounts, isolation, durable job claims, validated uploads and optional local models. See [engineering decisions](docs/TECHNICAL_DECISIONS.md), [requirements](docs/requirements/TRACE.csv), [coverage](docs/requirements/EXERCISES.md), [architecture](docs/design/architecture.svg) and [editable diagrams](docs/design/24CSAI.drawio).

## Data and attribution

MassDOT provides the MBTA schedule and observations. This educational example has no agency endorsement. The files stay on the local machine. Follow the [MassDOT developer agreement](https://www.mass.gov/doc/developers-license-agreement-11132009/download). The input script uses the [14 December timetable snapshot](https://cdn.mbtace.com/archive/20261207.zip) and [2024 arrival and departure records](https://www.arcgis.com/sharing/rest/content/items/96c77138c3144906bce93d0257531b6a/data). The service calendar selects 16 December 2026. Check changed digests as new inputs.

The inventory uses [gtfs2emis](https://cran.r-project.org/package=gtfs2emis) and the [published method](https://doi.org/10.1016/j.trd.2023.103757). Third-party tools and data retain their own terms.

## License and attribution

The platform is available under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. If you deploy the platform, we welcome a link to [24CSAI](https://github.com/khalidua/transit-emissions-platform) on your About page.

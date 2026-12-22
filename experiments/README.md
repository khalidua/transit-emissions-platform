# Recorded checks

The integration protocol precedes the release runs. See the top-level README for the browser, standalone R and network commands. The four browser results matched the independent R calculation within 1e-8 relative error. Login, role checks, duplicate handling, reopening, and refusal of a disabled account after a Spring restart passed. Disabled status moved from memory to PostgreSQL for the restart regression.

|Workers|Trial 1 (s)|Trial 2 (s)|Trial 3 (s)|
|---|---:|---:|---:|
|One|47.48|47.42|46.38|
|Two|28.56|30.06|31.76|

All runs stored 380,243 segment keys on 14,693 trips. Submission time includes R startup and PostgreSQL writes through API completion polling. Measurements were made locally on a Linux host exposing nine logical CPUs and 9.73 GiB memory. The network test bypasses interactive maps, full upload validation and container resource limits.

The route model used 123,126 training intervals. On 41,844 later intervals, the timetable, historical median and model gave mean absolute errors of 108.33, 59.99 and 61.33 seconds. Treat the model as an integration fixture.

The earlier six-column format comparison runs with pyarrow 20.0.0 and duckdb 1.4.3 via python experiments/formats.py. The CSV contract and arithmetic check in import_test.py uses rows.csv and totals.csv beside the script. Run it from a copy beside the private archived 16-case fixture. No raw records are included in Git.

The [December 22 follow-up](round2/README.md) records the MOVES compatibility, mixed-fuel, partitioning and monitored batch investigations. It includes reconstructed reproduction scripts and identifies the limits of the recovered evidence.

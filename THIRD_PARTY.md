# Third-party data

| Source | Used in | Files here | Terms |
|---|---|---|---|
| CO2Map: T. Fürmann, M. Schäfer, N. Harder, R. L. Grether, R. Qussous, A. Weidlich, Zenodo, doi:10.5281/zenodo.13987372 | Frozen protocol, R1 to R6 | `05_data/co2map_splits` (three areas, selected periods, reformatted) and carbon traces inside result files | CC BY 4.0 |
| SMARD electricity market data: Bundesnetzagentur, SMARD.de | R7 | `04_replication_R7/pilot1/smard_until_2025-06-30.json.gz`, `final/data`; carbon intensity computed by us from generation by source | CC BY 4.0, credit "Bundesnetzagentur \| SMARD.de" |
| Carbon Intensity API for Great Britain (National Energy System Operator), api.carbonintensity.org.uk | R7, secondary run | `04_replication_R7/pilot1/uk_national_until_2025-06-30.json.gz`, `final/data` | CC BY 4.0 |
| WfInstances, WfCommons project, commit b7f6dff75de3138072dfb3427aa4e246ac4c17fb, github.com/wfcommons/WfInstances | R7 | `04_replication_R7/pilot1/workflows.pkl`, `pilot2/workflows.pkl` (converted: task graph, run times and file sizes, rescaled) | LGPL-3.0, https://www.gnu.org/licenses/lgpl-3.0.html |
| Emission factors: P. Icha and T. Lauf, Umweltbundesamt, doi:10.60810/openumwelt-8399 | R7 | Factors in the R7 code | Cited as a source |

We changed the data as described in the article (selection of periods and areas, unit conversion, aggregation, gap handling). The providers do not endorse this work.

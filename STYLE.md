# Code style

The code should read as a description of the economics it models. A reader who knows the
subject but not this codebase should be able to follow a function without looking up what
its variables mean. These rules apply to all code in the repository: the simulator
(`econsim`), the data pipeline (`econdata`), the app (`ui`, `app.py`), the tools and the
tests. `ruff` and `tests/test_style.py` check the parts a machine can check.

## 1. Names

**1.1 Say what the value is.** Use the subject's words: `rent`, `home_price`,
`net_income`, `country`, `partner_age`, `replacement_rate`. Do not use a letter or a
fragment (`r`, `cd`, `hh`, `inc`, `g`) that the reader has to decode from context.

**1.2 Put the unit or basis in the name wherever the value could be read two ways.**

| Kind | Convention | Examples |
|---|---|---|
| Percent (0–100) | `_pct` suffix | `down_payment_pct`, `inflation_pct` |
| Fraction (0–1) | no suffix; a noun such as `share` or `rate` | `equity_share`, `inflation` (0.02) |
| Money per period | `_monthly` or `_annual` when the period is not the module's default | `rent_monthly` |
| Real vs nominal | nominal unless the name says `_real` | `income_real` |
| Currency | local currency unless the name says `_usd`, `_intl` (PPP dollars), `_pps` or `_eur` | `pay_usd` |
| Price level | an index is `_index` and is 1 (or 100) in a stated base year | `rent_index` |
| Time | `age` (a person's), `year` (calendar), `years` (a duration), `t` (years since the start) | `start_year`, `years_left` |
| The start | a trailing `0`: the value in the start year (t = 0), in start-year money | `rent0`, `budget0` |
| A year index | a `_t` suffix: the value of `t` when something happens | `birth_t`, `marry_t` |

Each module states its default period and price basis in its docstring. In the engine,
money is nominal local currency per year.

**1.3 Abbreviate only with the glossary below.** Spell everything else out. Most of the
listed abbreviations are names of surveys, statistical offices or standard measures that
the data sources themselves use.

**1.4 Short names are allowed only here:**

* `i`, `j`, `k`: integer positions in a loop.
* `t`: the year index in the simulation (years since the start).
* `x`, `y`: the axes in a small mathematical helper, such as a fit or an interpolation.
* `e`: an exception. `_`: a value that is ignored.
* `df`: a DataFrame inside a small, generic helper. Elsewhere, name the table (`rents`, `wages`).
* Module aliases: `np`, `pd`, `st` (Streamlit), `cst` (libcst).

**1.5 Counts.** `n_children`, `n_years`: the `n_` prefix means "number of".

**1.6 Case.** `snake_case` for functions, variables and attributes. `CapWords` for classes.
`UPPER_SNAKE` for module-level constants. No upper-case local variables. A leading
underscore marks a name private to its module.

**1.7 Functions.**
* A function that returns a value with no side effects gets a noun phrase for what it
  returns: `rent_elasticity(country)`, `mortgage_payment(...)`.
* A function that acts gets a verb: `fetch_rents`, `write_params`, `apply_overrides`.
* A function returning a boolean reads as a question: `is_tertiary`, `has_state_tax`.

**1.8 Collections.** Use plural nouns for sequences (`rents`, `countries`). Name mappings
`value_by_key` (`rent_by_country`, `factor_by_age`), or after what they hold when the key
is obvious (`budget` maps budget lines to amounts).

**1.9 No generic names.** Avoid `data`, `info`, `tmp`, `val`, `res`, `out`, `obj`, `item`,
`thing`, `stuff` and numbered copies such as `df2` or `x_new`. Name the result after what
it is: `rows`, `rates`, `shares`.

**1.10 Codes from the sources stay as they are.** Survey variables (`HH060`, `PEEDUCA`),
dataset ids (`ilc_di01`) and series ids (`CUUR0000SA0`) keep the source's spelling, so
they can be looked up. Put them in string literals or named constants, with a comment
saying what each one is.

## 2. Numbers

**2.1 No unexplained numbers.** Give a number that encodes a fact or a modelling choice a
named constant, with its unit and source in a comment. Constants shared across modules
go in `econsim/assumptions.py`, the rest at the top of the module that uses them. The
literals `0`, `1`, `2` (halves), `12` (months), `100` (percent) and array positions can
stay inline.

**2.2 Convert units once, at the boundary.** Inputs arrive as percentages (`Plan`, the
data tables). Convert them to fractions where they are read, and give the converted
value a name that follows 1.2.

## 3. Structure and documentation

**3.1 Docstrings.** Every module opens with a docstring saying what it does, its
conventions (units, price basis) and its sources. Every public function and class has a
docstring saying what it returns, in what units, and on what evidence. A private function
needs one only when its name and signature are not enough.

**3.2 Comments explain why, not what.** Use them for the evidence behind a number, the
reason for a choice, a caveat, or a reference ("Knell 2025: sitting tenants' rents rise
1.5% a year less than new leases"). Do not use them to restate the code.

**3.3 Type hints on every function signature**, except test functions and pytest fixtures.

**3.4 One job per function.** A function's name should describe all of what it does. If
it needs "and", consider splitting it. Pass values in and return them out rather than
changing arguments in place, except for builders that are clearly named as such
(`rows.add(...)`).

**3.5 Formatting.** Use `ruff format`, with lines of 99 characters or fewer. Imports are
sorted by `ruff` (`I`).

## 4. Names that leave the code are contracts

Some names are stored or shared outside the code. A refactor must not rename them without
a migration:

* `Plan` and `Earner` fields: shared links and saved browser settings encode them.
* Streamlit widget keys (`w:...`) and URL query parameters.
* Built-table names, columns, and `measure` / `statistic` / `indicator` values in
  `econ_data/`: the app reads them, and old builds stay on disk. Changing them needs a
  `DATA_VERSION` bump.
* Column names in `econsim/params/*.csv`.

## 5. Tests

Name a test for the behaviour it checks: `test_renters_stay_unless_rent_becomes_unaffordable`,
not `test_rent2`. A test sets up its inputs, runs one thing, and checks the outcome. The
naming rules apply to tests too.

## 6. Checking

```
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/python -m pytest tests/test_style.py
```

`test_style.py` checks every identifier. Each word in a name of five letters or fewer
(splitting at `_` and at digits) must be an English word or a glossary entry. To add a
word, add it to `tests/vocabulary.txt`. Add an abbreviation only if it belongs in the
glossary.

A refactor that is meant to change nothing must pass the golden checks unchanged:

```
python -m tools.golden check && python -m tools.app_golden check && python -m tools.build_golden check
```

## Glossary of allowed abbreviations

| Abbreviation | Meaning |
|---|---|
| `acs` | US Census American Community Survey |
| `agi` | US adjusted gross income |
| `ahd` | OECD Affordable Housing Database |
| `api` | application programming interface |
| `asec` | CPS Annual Social and Economic Supplement |
| `ashe` | UK Annual Survey of Hours and Earnings (ONS) |
| `bis` | Bank for International Settlements |
| `bls` | US Bureau of Labor Statistics |
| `boe` | Bank of England |
| `brfss` | CDC Behavioral Risk Factor Surveillance System |
| `cdc` | US Centers for Disease Control and Prevention |
| `ce` | BLS Consumer Expenditure Survey |
| `cmhc` | Canada Mortgage and Housing Corporation |
| `coicop`, `cp` | UN classification of household spending; `cp04` = COICOP division 04 (housing, energy) |
| `conda` | the conda package manager's environment |
| `cpi` | consumer price index |
| `cps` | US Current Population Survey |
| `csv` | comma-separated values file |
| `ctc` | US child tax credit |
| `dsti` | debt-service-to-income limit (macroprudential lending rules) |
| `dwa` | ECB Distributional Wealth Accounts |
| `eag` | OECD Education at a Glance |
| `edcl` | SCF education class (1 no high school ... 4 college degree) |
| `ecb` | European Central Bank |
| `eff` | Bank of Spain Survey of Household Finances (Encuesta Financiera de las Familias) |
| `ehis` | European Health Interview Survey |
| `eitc` | US earned income tax credit |
| `eu` | European Union |
| `eurostat` | the EU statistical office |
| `feie` | US foreign earned income exclusion |
| `fica` | US payroll taxes (Social Security and Medicare) |
| `fpl` | US federal poverty level (HHS poverty guideline) |
| `fred` | Federal Reserve Economic Data (St. Louis Fed) |
| `ftc` | US foreign tax credit |
| `fte` | full-time equivalent |
| `fx` | exchange rate |
| `gdp` | gross domestic product |
| `hbs` | Household Budget Survey (Eurostat) |
| `hci` | UK ONS Household Costs Indices |
| `hefpi` | World Bank Health Equity and Financial Protection Indicators |
| `hfcs` | ECB Household Finance and Consumption Survey |
| `hicp` | Harmonised Index of Consumer Prices (Eurostat) |
| `hpi` | house price index |
| `id` | identifier |
| `idd` | OECD Income Distribution Database |
| `ilo` | International Labour Organization |
| `imf` | International Monetary Fund |
| `intl` | international (PPP) dollars |
| `jst` | Jordà-Schularick-Taylor Macrohistory Database |
| `isced` | International Standard Classification of Education |
| `iso3`, `iso2` | three- and two-letter ISO 3166 country codes |
| `iv` | instrumental variables (two-stage least squares) |
| `lcu` | local currency units (World Bank) |
| `lfs` | Labour Force Survey |
| `logit` | log-odds, ln(p / (1 - p)) |
| `ltc` | long-term care |
| `lti` | loan-to-income limit |
| `ltv` | loan-to-value ratio |
| `mbm` | Statistics Canada Market Basket Measure |
| `mfj` | US married filing jointly |
| `mpc` | marginal propensity to consume |
| `naag` | OECD National Accounts at a Glance |
| `nchs` | US National Center for Health Statistics |
| `nrr` | net replacement rate (OECD): net income out of work, or in retirement, as a share of net income in work |
| `nuts` | EU regions (Nomenclature of Territorial Units for Statistics) |
| `oecd` | Organisation for Economic Co-operation and Development |
| `ols` | ordinary least squares |
| `ons` | UK Office for National Statistics |
| `pce` | BEA personal consumption expenditures |
| `pct` | percent (0–100) |
| `pdf` | Portable Document Format |
| `pip` | World Bank Poverty and Inequality Platform |
| `pmi` | US private mortgage insurance |
| `ppp` | purchasing power parity |
| `pps` | purchasing power standard (Eurostat) |
| `pums` | Census Public Use Microdata Sample |
| `rmse` | root mean squared error |
| `salt` | US state and local tax deduction |
| `scf` | Federal Reserve Survey of Consumer Finances |
| `sfcc` | Federal Reserve 1962-63 Survey of Financial Characteristics of Consumers |
| `shiw` | Bank of Italy Survey on Household Income and Wealth |
| `stata` | the Stata statistics package (its .dta files) |
| `sdlt` | UK stamp duty land tax |
| `sdmx` | Statistical Data and Metadata eXchange (an API format) |
| `ses` | Eurostat Structure of Earnings Survey |
| `shs` | Statistics Canada Survey of Household Spending |
| `silc` | EU Statistics on Income and Living Conditions |
| `spm` | US Census Supplemental Poverty Measure |
| `ssc` | social security contributions |
| `ui` | user interface |
| `uri` | uniform resource identifier (an address in an API) |
| `url` | web address |
| `us`, `usa`, `uk` | the countries |
| `usd`, `eur` | currencies |
| `venv` | a Python virtual environment |
| `vsrr` | CDC Vital Statistics Rapid Release |
| `wgi` | World Bank Worldwide Governance Indicators |
| `wui` | World Uncertainty Index |

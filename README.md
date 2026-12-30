# Economic Calculator and Planner

**What would our financial life look like in another country?** This app simulates a
couple's - or a single person's - working life and retirement, year by year, in any of 34 countries (EU27, EFTA,
the UK, the US and Canada) or any US state: what they earn, pay in tax and spend, what
they save, when they can buy a home, and what they retire with. It uses official
statistics throughout, and every default shows its source.

It is built to answer "how would the same life go here rather than there?" Every country
runs the same model, and only the data differ. The model is checked by starting real
households in past surveys, running them through what actually happened, and comparing
them with the same birth years later on.

## Features

- **Incomes that match today's job market.** Pay by age, percentile and degree. Each
  partner's career moves between full-time graduate jobs, other full-time jobs, part-time
  work and looking for work, at the pace people really move. Your generation's pay gap
  to older cohorts lasts as far as such gaps have lasted in the past.
- **Taxes for each country.** Local income tax and social contributions, joint taxation
  and youth exemptions. US residents get federal, state and local tax, FICA, the CTC and
  the EITC, plus Medicaid / CHIP. US citizens abroad get the FEIE / FTC layer.
- **Costs of living from household budget surveys**, raised to national-accounts totals
  and scaled with income. Children, childcare, cars, health insurance, student loans,
  emergencies and weddings are counted separately. Each cost follows its own recent price
  trend.
- **Housing.** Rent, or a purchase that waits until the down payment and fees are saved
  and the loan fits the country's lending rules, then the mortgage, refinancing and
  upkeep.
- **Life events:** marriage, children with parental leave and mothers' typical work
  pattern, job loss, family gifts, inheritance, university, long-term care.
- **Retirement.** The retirement age for people starting work today, a pension from
  career-average pay and the OECD replacement rate, and savings drawn down slowly.
- **Comparison.** The same plan in up to three places, with net worth, saving, wages and
  prices over time, and 🏠 where each household buys.
- **Wellbeing over time** (Context tab), for each place compared: happiness (World
  Happiness Report), poverty at each country's own cost of living (US: the Census
  Supplemental Poverty Measure, computed from the CPS microdata; Canada: the Market
  Basket Measure; UK: absolute low income after housing costs; Europe: the share who
  cannot afford at least 5 of 13 necessities, Eurostat), depression (Eurostat EHIS; US:
  CDC BRFSS), deaths from alcohol and drugs (Eurostat; US: CDC overdose deaths) and
  suicide (WHO). Poverty, depression and addiction are national measures on different
  definitions, so compare them over time within a country; no country publishes yearly
  addiction prevalence on a common definition.
- **Government debt** (Context tab): gross and net debt, interest as a share of
  government revenue, and the fiscal gap (the yearly budget change that would stop debt
  growing faster than the economy), with the IMF's projections dashed (IMF Fiscal Monitor
  and World Economic Outlook).
- **Jobs and the people who want them** (Context tab): open jobs per unemployed person;
  all jobs, filled and open, per 100 people who have or want one; and the share of
  unemployed people at the partner's age (and, in the US, degree) who are in work three
  months later. No statistical office counts openings by career level, so the career
  stage shows on the seekers' side, in how quickly they are hired (US: matched CPS
  households; Europe: Eurostat labour-market transitions).
- **Real wages against the cost of living.** Average wages deflated by the CPI and by a
  cost-of-living index that counts what households cannot squeeze (housing, utilities,
  health, insurance) at what they spend on it - the home's costs per household, health
  and insurance per person - quality upgrades they are pushed into included, and
  everything else at its price index (national accounts; US health care
  from the Consumer Expenditure Survey).
- **Your own inflation.** A cost index of the household's own basket, with your rent or
  mortgage, next to the CPI.
- **Shareable.** Settings are kept in your browser. "🔗 Share this plan" gives a link that
  carries every setting, and nothing is stored on the server.

## Quick start

```
python run.py                  # first time: venv + packages + data + tests, then starts the app
python run.py setup            # set up only;  `python run.py start` starts without the data/test steps
python run.py test             # engine tests + headless UI smoke tests
python run.py data [--refresh] # rebuild the data (30-day download cache; --refresh ignores it)
```

`run.py` uses only the standard library and works on macOS, Linux and Windows. Use
`python3` on macOS/Linux, or `py` on Windows, if `python` isn't on PATH. It needs
Python 3.10+. The first run downloads and builds the data, which takes about 10-20
minutes.

Settings (port, host, Census key, ...) are in `config.env`. `example.config.env`
documents them and is copied to `config.env` on the first run. To host the app on a
network, set `HOST=0.0.0.0` and `OPEN_BROWSER=false`. Behind a reverse proxy, forward
WebSockets (Streamlit uses `/_stcore/stream`) and optionally set `BASE_URL_PATH`. Restart
the app after `python run.py data` so it loads the new tables.

The manual equivalent is `pip install -r requirements.txt`, then
`python build_econ_dataset.py`, `streamlit run app.py` and `pytest -q`.

### Docker (website mode)

`compose.yaml` runs the app plus a Cloudflare Tunnel, both restarting automatically
whenever Docker runs. Put `TUNNEL_TOKEN` in `config.env`, then:

```
docker compose up -d --build     # first start builds the data into a volume (~10-20 min)
docker compose logs -f econ      # watch progress
docker compose down              # stop (data volume kept; `down -v` deletes it)
```

The container runs `python run.py`, so setup behaves exactly as above. Inside the
container `HOST` and `PORT` (8501) come from `compose.yaml`, and everything else comes
from `config.env`. In the Cloudflare dashboard, the tunnel's public hostname uses the
path in `config.env` and the service `http://econ:8501`. To refresh the data, run
`docker compose exec econ python run.py data`, then `docker compose restart econ`.

### Deploying (automatic updates with doco-cd)

On the machine that hosts the site, [doco-cd](https://github.com/kimdre/doco-cd) keeps the
stack on the latest stable release of the repo it follows (this one, or your fork).

Publishing a GitHub release runs the **full** test suite on GitHub, on the built data
([`.github/workflows/release.yml`](.github/workflows/release.yml)). The tables are kept
between runs for each `DATA_VERSION`, so only a new data version rebuilds them (~10-20
min, then ~20 min of tests). Only if the suite passes does the workflow move the
`release` branch to the new release. A release that fails never reaches the server: the
old version keeps running, and GitHub emails you (*Settings → Notifications → Actions*:
"Notify me for failed workflows").

The data build needs the Census key as a repository secret, set once with
`gh secret set CENSUS_API_KEY` (paste the key from `config.env`). You can also run the
suite by hand: *Actions → test and release → Run workflow*.

doco-cd polls the `release` branch and runs the equivalent of `docker compose up -d
--build`, so changes to the code, `Dockerfile` and `compose.yaml` all apply:

- Plain commits and pre-releases deploy nothing.
- The data volume is kept, and cloudflared is updated to its latest image at each deploy.
- The container starts serving at once (`RUN_TESTS=never` in `compose.yaml`), because
  the release was tested before it was deployed.
- A release that bumps `DATA_VERSION` rebuilds the data on its first start, reusing
  cached downloads. The site is down for those ~10-20 minutes.

doco-cd can also tell you about its own failures (a broken build or compose file) through
[Apprise](https://github.com/caronc/apprise-api). For email, set
`APPRISE_NOTIFY_URLS: mailto://you:app-password@gmail.com` and
`APPRISE_NOTIFY_LEVEL: failure` on the doco-cd service; see doco-cd's documentation for
your version.

One doco-cd instance serves every project on the machine. Put this in a folder of its own
(e.g. `~/docker/doco-cd/`), outside any project:

```yaml
# compose.yaml
services:
  doco-cd:
    image: ghcr.io/kimdre/doco-cd:latest
    restart: unless-stopped
    environment:
      TZ: Etc/UTC                    # your time zone, for the log timestamps
      POLL_CONFIG: |
        - url: https://github.com/bmck039/economic-calculator.git   # or your fork
          reference: release
          interval: 15m
        # one entry per project
    volumes:
      - /var/run/docker.sock:/var/run/docker.sock
      - data:/data
      - ./secrets:/secrets:ro      # one env file per project, never in git
    healthcheck:
      start_period: 15s
      interval: 30s
      timeout: 5s
      retries: 3
volumes:
  data:
```

Copy this project's `config.env` to `secrets/econ-calculator.env` next to that file
([`.doco-cd.yml`](.doco-cd.yml) points the stack at it), then run `docker compose up -d`.
doco-cd deploys the current release within a minute and then checks every 15 minutes.
`docker logs -f doco-cd-doco-cd-1` shows what it does. If a stack started by hand with
`docker compose up` is running, stop it first with `docker compose down` (which keeps the
data).

Platform notes for the doco-cd host:

- **Linux:** nothing extra is needed with Docker Engine. It starts at boot if the `docker`
  service is enabled (`sudo systemctl enable docker`).
- **macOS and Windows (Docker Desktop):** enable *Start Docker Desktop when you sign in*.
  Docker then runs only while you're signed in, so use automatic sign-in on a machine that
  should serve the site unattended. On macOS, also enable *Settings → Advanced → Allow the
  default Docker socket to be used*. On Windows, use the WSL 2 backend with Linux
  containers (the default); the `/var/run/docker.sock` mount works as written.

**To ship a change:** push it, then publish a GitHub release (e.g. tag `v0.9.0`).

### Data build options

`python build_econ_dataset.py --help` lists every option. The useful ones:

- `--derive-only`: rebuild the derived tables from the last `econ_long.csv`, with no
  network (~2 min).
- `--refresh`: ignore the download cache.
- `--reference my_refs.csv`: override curated reference values.
- `--profile`: cProfile's top 25.

Two free API keys add data:

- `CENSUS_API_KEY` adds ACS rents and the US job-market figures (CPS microdata). Without
  it, the US rent comes from `reference_values.csv` and US unemployment by degree from
  OECD tables.
- `FRED_API_KEY` ([fred.stlouisfed.org/docs/api/api_key.html](https://fred.stlouisfed.org/docs/api/api_key.html))
  reads the US series through FRED's API. Without it, they come from FRED's CSV endpoint.

The build exits with:

- **1** if any country would end up without earnings or tax data (the app could not offer
  it). The previous tables are left untouched.
- **2** when only some sources failed and fell back to cached or reference values.
- **0** otherwise.

A complete build stamps `econ_data/.data-version`. `python run.py` rebuilds whenever that
stamp is missing or older than `DATA_VERSION` in `econdata/version.py`; bump it when old
tables must be rebuilt.

## How it works

```
official statistics ──► econdata/ ──► econ_data/*.csv ──► econsim/ ──► ui/ + app.py
(Eurostat, OECD, FRED,   download,     tidy tables:        the year-by-  the page: inputs,
 BLS, Census, StatCan,   cache, parse, earnings, taxes,    year model,   charts, tables,
 ONS, ECB, World Bank)   derive        budgets, history…   backtests     share links
                          + econsim/params/*.csv (curated rules: lending, cars, leave, …)
```

1. **Data.** `build_econ_dataset.py` (the `econdata` package) downloads every series once
   into a 30-day cache. It turns each one into tidy rows (country, measure, age band,
   category, year, value, unit, source, comparability note), then derives the tables the
   model reads. Things no statistics API publishes comparably (lending rules, car costs,
   parental leave, US state taxes, ...) are curated in `econsim/params/*.csv`, each value
   with a source and a quality grade.
2. **Country data.** `econsim.data.DataStore` builds one `CountryData` per country or US
   state. Every number in it is a `Sourced` value: value, unit, source, year, estimate
   flag.
3. **Plan.** The sidebar's choices become a `Plan` (`econsim.model`). `econsim.inputs.resolve`
   fills every input the plan leaves open with the country's default, with its source.
   The Sources tab lists them all.
4. **Simulation.** `econsim.engine.simulate` runs the household one year at a time, in
   nominal local currency (stages below). `to_display` converts the result to today's
   money, USD or international dollars.

### One simulated year

| Stage | What happens |
|---|---|
| Prices and returns | Prices, wages, rents and home prices move along their paths. Investments earn the 10-year yield plus the share in stocks × a 3.5% equity premium, minus fees and the tax drag. The share in stocks falls to half over the 15 years before retirement. |
| Pay | Each partner's gross pay: their career situation and pay level, the generation's lasting gap, economy-wide real wage growth. A stated current pay fades toward the chosen percentile slowly: 3% of the gap a year (ranks correlate ~0.74 over 10 years; the persistent part of earnings is close to a random walk: Storesletten, Telmer & Yaron 2004, Guvenen 2009). |
| Family | Births start the country's parental leave. Afterwards, the main parent works the country's typical employment rate × hours of mothers, until the youngest is 18. |
| Taxes | The local average tax-rate curve with joint taxation where it exists (DE/LU/PT/PL splitting, FR quotient familial), youth exemptions (PL, HU, HR, PT, GR), compulsory occupational pensions (CH, NL, DK, IS, LI). US: federal + state + local, FICA, CTC, EITC, Medicaid / CHIP. |
| Job loss and risk | A simulated job loss replaces pay with benefits at the OECD replacement rates. Otherwise, the expected cost of unemployment for each partner's age and degree is deducted. |
| Spending | A life-cycle plan (below): each year the household spends what is best for it given its savings, what it expects to earn and to have to pay later (rent or mortgage, childcare, taxes, the home it plans to buy), the real return it expects and the risk of losing income. Nothing is tuned per country: the same patience everywhere, estimated on the historical backtests, with risk aversion 2. What it spends is split across the survey basket (raised to national accounts) in its usual shares. The home a buyer can afford (^0.75) and cars (^0.25) follow income. Children add per-person spending (OECD-modified scale) and childcare until free pre-school. "A typical household's budget" spends the survey basket scaled to income instead (^1.0 below the survey couple's, ^0.4 above). |
| Renting | You stay in your home, and its rent rises with the rent index less the tenure discount (US 1.5% a year). Each year, the share of renting couples your age who move (US: 35% under 25, 19% at 30-34, 10% after 45; scaled by each country's renters' moves) take a new lease. It costs what a couple with your income (US ^0.4; each country's own) and children (+7% / +16% or the country's ratio) pays now. If the rent passes 60% of net income and a cheaper place is found, you move. The rent shown is the expected one, so it rises smoothly rather than at one guessed moving date. |
| Housing | Renters buy once the down payment, taxes and fees are saved (keeping 2 months' spending as a buffer; 6 with the typical budget) and the loan fits the country's limits; if the planned home is out of reach, a home 10-30% cheaper is tried. The plan is redone when the purchase is delayed. The mortgage follows the country's fixation and term. US and Danish owners refinance when new loans cost a point less. Owned homes follow the repeat-sales price index. |
| Shortfalls | The life-cycle plan does not count on unsecured borrowing, so it spends less when savings run out. With the typical budget: if money runs short (savings used up), discretionary spending is cut first, by up to half. Then a little is borrowed (unsecured, up to a quarter of a year's income), then all living costs are cut, by up to 30%. With "Cut optional spending before using savings", the cuts start as soon as a working year's income falls short of the regular bills. Retired owners borrow against the home, and the state's minimum income for older people covers the rest. |
| Balances | The emergency fund (6 months) is kept in cash. Savings above it are split between deposits and investments as typical households (the bottom 70% by wealth) hold theirs, moving toward the whole household sector's mix as savings grow (halfway at a year's income). Employer pension contributions build a retirement account (backtests: in the years its jobs have a workplace pension, as often as the SCF finds). |
| Retirement | From the retirement age for today's young workers, less how much earlier people actually stop working today than the official age (OECD effective exit age), each partner gets a pension: career-average pay relative to the average wage × the OECD net replacement rate, × the share of a full career worked (from the usual age of starting work by degree), indexed to prices. Savings are drawn down over the years left, until the projected lifespan (the longer-living partner's). |

The behaviour (patience, risk aversion, the income risks the plan expects, the typical
budget's elasticities, borrowing limits, how far spending is cut) is in one place:
`econsim/assumptions.py`.

**The life-cycle plan** (`econsim/consumption.py`) is the standard buffer-stock model of
consumption (Deaton 1991, Carroll 1997, Gourinchas & Parker 2002), solved by the
endogenous-grid method. The household knows its expected income, the costs it cannot
easily cut and its household size year by year, from a run of the model under what it can
expect at the start (in backtests: the trends of the previous 10 years, and that year's
rates; no hindsight). It faces lasting and passing shocks to its income (10% each a year)
and the chance of losing its job at the country's rate. It weighs a year of spending later
against one now by its patience, and does not plan to borrow unsecured. Saving therefore
differs between countries because their pay, prices, pensions, rates, housing and risks
differ, not because a parameter is set per country. In backtests the plan is redone every
5 years and whenever the planned home purchase is delayed, and expected income follows
what was actually earned.

### Careers: today's job market, not full-time averages

Full-time median pay overstates what people starting out now earn. Among US bachelor's
holders aged 20-24 who work or look for work (students excluded), only about half are in
full-time graduate-level jobs. So every partner, in every country, is in one of four
situations each year: full time in a job that needs a degree, full time in another job,
part time, or looking for work.

| Piece | United States | Other countries |
|---|---|---|
| Today's mix by age and degree | CPS basic monthly microdata, last 12 months | Unemployment by age and degree (labour_market.csv); part-time share by age and education (Eurostat LFS `lfsa_epgaed`; under 25, the 25-49 share raised as in the US, where students are left out); graduates in lower-level jobs (LFS over-qualification) |
| Pay in each situation | CPS usual weekly earnings at the partner's percentile | The country's own full-time pay by age, percentile and degree, split with the US ratios of non-graduate and part-time to graduate full-time pay (so its full-time average is the country's) |
| How fast a stated situation moves back to the typical mix | The same CPS households a year apart. Switches between graduate and other full-time jobs are scaled to measured persistence: 73% of graduates who start underemployed still are 10 years later (Strada / Burning Glass, *Talent Disrupted*, 2024) | The US moves (no country publishes matched panels) |
| Pay growth | The generation's full-time year-round pay (CPS ASEC) | The country's full-time pay by age × the generation gap (SES) |
| Job market ahead | "Stays as now", or "keeps changing": the last year's change in the mix continues for 5 years | Stays as now |

Starting from the typical mix, the expected mix at each age is today's mix at that age.
The surveys show no lasting generation gaps in unemployment or full-time work.

### Generations: your cohort, not today's older brackets

Today's 35-year-olds are not a forecast of today's 33-year-olds in two years. If the
33-year-olds have been doing worse than the 35-year-olds did at the same age, survey after
survey, they will most likely still be behind at 35. `econsim/cohort.py` measures this for
every statistic it has a long series for:

- the level at each age in each survey year, relative to all 25-64-year-olds that year
  (so economy-wide growth and the business cycle drop out);
- each cohort's **gap** to the cohort h years older at the same ages, averaged over its
  last three surveys (a one-off bad year is not a lasting gap);
- how much of such gaps **lasted** h years later in past surveys (`phi`, least squares
  over every age and year where the outcome is known; only horizons where the gap and the
  outcome do not share survey respondents);
- the forecast: today's level at the older age + `phi` × the gap. In the first years
  everyone moves as people moving up today's age brackets; later, by as much of their
  generation's gap as history says lasts. "The whole gap lasts" and "none" are options.

| Statistic | Survey | Share of a gap still there after 5 / 10 years |
|---|---|---|
| Full-time year-round pay (US) | CPS ASEC, every year since 2003 | ~25% / ~45% |
| Household income (US) | CPS ASEC | ~23% / ~25% |
| Home ownership (US) | CPS ASEC; SCF | ~15% / ~22% |
| Financial assets (US) | SCF, every 3 years since 1989 | 35% after 9 years, ~70% after 15 |
| Unemployment, full-time share (US, Europe) | CPS ASEC; Eurostat LFS since 2000 | ~0: they follow age and the cycle, not the birth year |
| Pay (Europe) | Eurostat SES 2006-2022 by age band | Measured gaps; persistence from the US estimate (four waves of 10-year bands cannot measure it) |

`python -m econsim.validate` estimates these on surveys up to 2014 or 2016 and compares
them with what the cohorts then did. The estimates beat "you'll be where today's older
bracket is" in most cases, modestly: generation gaps are real but mostly small, except in
wealth.

The same command checks every starting age from 20 to 64. Pay in the first three years
moves within ~1% of today's age brackets (median), and the careers' unemployment agrees
with the March supplement.

**Starting point by age.** Starting savings and retirement accounts default to the median
of couples whose head is that age, with that degree, renting or owning (Fed SCF 2025). In
the euro area, they default to the median of households whose reference person is that
age (ECB HFCS 2021, by age only, interpolated between its 10-year bands). Elsewhere they
start at 0, so enter yours. From the planned buying age, a household starts as an owner
with the median home and mortgage of owner couples that age, the 20-year average mortgage
rate, and the term left implied by the balance.

### The years ahead: today's conditions, not today's retirees

The forecast describes a couple starting out now, under today's markets and legislated
rules. It does not describe what people of each age look like today, because their
careers ran under different conditions.

| Input | Default | Source |
|---|---|---|
| Retirement age | The normal age for someone entering the labour market now (e.g. Denmark 74, Italy and Sweden 70, US 67), with legislated links to life expectancy | OECD Pensions at a Glance `DF_PAG` (FRPLF22) |
| Pension | Career-average pay ÷ average wage → net replacement rate at 0.5 / 1 / 2 × the average wage (mandatory schemes, full career, legislated rules); indexed to prices | OECD `DF_PRR` (NPRR50/100/200) |
| Plan until | Women's life expectancy at 65 in the year each partner turns 65 (today → 2065 projection) + 2 years for the longer-living partner | OECD `DF_PAG` (UN World Population Prospects) |
| How savings are held | How typical households (the bottom 70% by wealth) split free financial savings between deposits and investments, and investments between shares and bonds (e.g. deposits US 26%, sector 16%; Germany 62%; Poland 94%). Or invest everything, or a custom split | ECB Distributional Wealth Accounts, Fed SCF 2025; elsewhere OECD `DF_T720R_A` moved by the median typical-vs-sector gap |
| Investment return | 10-year government yield (latest 3 months) + the households' share in shares × 3.5% equity premium − 0.2% fees | OECD `DF_FINMARK`, Eurostat `irt_lt_mcby_m` |
| Emergency fund / deposits | What banks pay households now: overnight deposits; deposits = overnight and fixed-term weighted by households' holdings. Elsewhere, the 3-month rate × the median pass-through | ECB MIR (households), FDIC national rates via FRED |
| Rate after the fixed period | Today's mortgage rate + (10-year yield − 0.5 term premium − 3-month rate): the move in short rates the market expects | As above, + ECB MIR, SSB, SNB, BoE, FRED |
| Inflation | US: what bond markets expect (the 5-year breakeven for the next 5 years, then the 5-year-forward rate). Elsewhere, the central-bank target | FRED T5YIE, T5YIFR; statutory |
| Costs | Each budget line's price trend relative to all prices over the last 10 years continues for 10 years. Costs that already rise with wages (childcare, health premiums, cars) take only the part beyond. Or all rise with prices | Eurostat HICP by COICOP; BLS CPI components |
| Wage growth | The last 20 years' real trend (default), or official long-run projections | OECD / Eurostat average wages; EC Ageing Report / OBR / CBO / PBO |
| House prices and rents | The last 20 years' real trend for 10 years, then with incomes (default); or with incomes throughout | Eurostat HPI and HICP rents, BIS (incl. US), FRED |
| University (optional) | Household payments to tertiary institutions per full-time student | OECD Education at a Glance `DF_UOE_FIN_INDIC_SOURCE_NATURE` |
| Student debt | Borrowers' average by degree (US, UK, Canada); amount, rate and term editable. Rate: US 6.52% (2026-27 federal undergraduate), England RPI (Plan 5, 9% above GBP 25,000), Canada 0% (federal), elsewhere the 10-year yield | `params/student_debt.csv`: College Board, Student Loans Company, StatCan NGS; FSA |

In retirement, spending follows the pension plus savings ÷ years left (as US required
minimum distributions, which most withdrawals track), or the pension only, leaving
savings to heirs. Optional (off by default): family gifts and inheritances, paying part of
children's university, a lasting hourly-pay penalty for the main parent (Kleven, Landais &
Søgaard 2019), and years of paid long-term care.

### What things cost: your own inflation

The CPI measures a national basket, and counts owners' housing as the rent their home
would fetch, not home prices or mortgage interest. In the US, what households pay rose
~6%/yr over the last 5 years, against ~4% for the CPI. That comes from
`price_outlook.csv`'s household cost index: the CPI less shelter, plus rents, plus home
prices × mortgage rates averaged over 7 years, with BLS weights. It is in the spirit of
the UK's Household Costs Indices and Bolhuis, Cramer, Schulz & Summers (2024).

The simulation does not add that gap on top. It prices the household's own costs
directly: rent at the market trend, home prices and mortgage rates, and every budget line
at its own price trend. Each run reports **your own inflation** next to the CPI (a chained
index of the household's own spending, in which a fixed-rate mortgage does not rise).
"Today's money" can be shown by either.

### Renting: staying put, and what a move costs

Renters mostly stay where they are, and a sitting tenant's rent rises more slowly than
new leases (the "tenure discount"). When they move, they take what a household with their
income and children rents now. The model follows that, with figures measured on US
microdata (`python -m tools.rent_research`, Census ACS PUMS 2013-2023 and CPS ASEC
2023-2025, married couples who rent, compared within the same area):

| | Measured | Model |
|---|---|---|
| Couples who move each year | 35% under 25, 28% at 25-29, 19% at 30-34, 16% at 35-39, ~10% after 40 (CPS ASEC) | The same, by partner 1's age; other countries scaled (below) |
| Why they move | Job 27%, a better or bigger home or area 26%, family 21%, a cheaper home 10% | A move takes a new lease at today's market for the household |
| Sitting tenants vs new leases | −7 to −8% after 2-4 years, −13 to −17% after 5-9 (same size of home, area and income) | Their rent rises 1.5%/yr less than the rent index (Knell 2025); each country's own discount below |
| Rent vs income (new leases) | 0.41-0.43 with permanent income (education × age as instruments; 0.2 on one year's income). Studies: renters 0.3-0.5 (Mayo 1981; Goodman & Kawai) | ^0.4 in the US (before v0.9.2: ^0.75, every year); other countries below |
| Children (new leases, same income) | +5-8% with one, +11-16% with two | +7% / +16% (US); each country's own below |
| Unaffordable rent | | Above 60% of net income (HUD's "severe" burden is half of gross), the household moves somewhere cheaper |

**Every other country** (`econsim/params/renting.csv`, `python -m tools.rent_research
--write`):

- **Rent vs income.** The OECD Affordable Housing Database (HC1.2.A2) gives tenants'
  median rent burden by income quintile, computed from each country's household survey
  (EU-SILC; the ACS for the US). Eurostat (`ilc_di01`) gives each quintile's share of
  income, and the ACS gives the same for the US. Together they show how rent rises from
  the 2nd to the top quintile (2015-2024 pooled). That spread also reflects richer
  households living in dearer places (the US shows 0.56 on it, against 0.4 within the
  same area), so each country is scaled by the US: 0.4 × country ÷ US.
- **How often renters move.** The share of tenants at market rent who moved in the last
  five years (EU-SILC 2012, `ilc_hcmp05`; the US from the ACS 2013, 73%), turned into a
  yearly hazard relative to the US, scales the US rates by age.
- **What children add.** Eurostat's tenant housing costs of couples with one and two
  children against couples under 65 without (`ilc_mded03`, 2015 on), less the part due
  to those families' different incomes (`ilc_di04`, at the country's slope of rent on
  income). The same method on US microdata gives +8% / +13%, against +7% / +16% measured
  directly at the same income and in the same area. The tables also count tenants at a
  reduced rent, who are more often families (`ilc_lvho02`), so each ratio is corrected for
  that; the cost of a reduced-rent home (0.44 × market) is estimated as the value at which
  the corrected ratios no longer depend on how many more families than couples rent at a
  reduced rent. Countries with small samples are pulled toward the European average, and a
  family renting at market rent pays at least what a couple does.
- **The sitting-tenant discount.** Germany (Mikrozensus 2022: tenants who moved in from
  2019 pay 9.1 €/m² against 8.0 for all) and Austria (Mikrozensus Wohnen 2024: contracts
  under 2 years 9.3 €/m² against 7.4) publish rent by when the tenancy began. A
  cross-section overstates the discount, because long tenancies are in cheaper homes (on
  US microdata it implies about 3 times Knell's 1.5%). So each country's gap per year of
  tenure is set against the US gap measured the same way (ACS 2023): Germany 0.7%/yr,
  Austria 1.1%/yr. Elsewhere the discount follows how often renters move, at the power
  fitted on those two (0.53): Italy 0.6%, France 1.1%, the UK 1.6%.
- Countries with too few tenants in the upper quintiles take the European median (0.31);
  Canada takes the US values, and Liechtenstein Switzerland's moves.

Europe's household survey microdata (EU-SILC) are released only to research institutions
on application (as are the ECB's HFCS, LIS and the national surveys). Eurostat's free
public-use files are synthetic: tested against the OECD's tables from the real survey,
they reproduce rent levels by income quintile (correlation 0.94 in logs) but not how rent
varies with income (rent burden falling 1.4 log points from the 2nd quintile to the top,
against 0.5 in the real data), so they are not used.

Elasticity / moves vs the US:

Austria 0.29 / 0.40; Belgium 0.28 / 0.50; Bulgaria 0.31 / 0.30; Croatia 0.31 / 0.41; Cyprus 0.31 / 1.28; Czechia 0.31 / 0.17; Denmark 0.22 / 0.60; Estonia 0.31 / 0.80; Finland 0.27 / 0.75; France 0.47 / 0.56; Germany 0.36 / 0.33; Greece 0.29 / 0.32; Hungary 0.31 / 0.51; Ireland 0.56 / 0.68; Italy 0.28 / 0.20; Latvia 0.31 / 0.28; Lithuania 0.31 / 0.97; Luxembourg 0.31 / 0.51; Malta 0.31 / 0.43; Netherlands 0.26 / 0.30; Poland 0.52 / 0.48; Portugal 0.55 / 0.36; Romania 0.31 / 0.29; Slovakia 0.31 / 0.15; Slovenia 0.31 / 0.31; Spain 0.40 / 0.55; Sweden 0.22 / 0.67; Iceland 0.31 / 1.58; Liechtenstein 0.31 / 0.44; Norway 0.31 / 1.05; Switzerland 0.38 / 0.44; United Kingdom 0.36 / 1.12; Canada 0.40 / 1.00.

Rent follows income least where regulated or social renting is large (Sweden and Denmark
0.22, the Netherlands 0.26) and most in France, Poland, Ireland and Portugal (0.47-0.56).
Renters move least in Slovakia, Czechia and Italy (0.15-0.20 × the US) and as often as in
the US in the UK, Norway, Lithuania, Cyprus and Iceland. With each country's own values,
the euro-area backtest is the same as with the US values everywhere (+0.33 / 0.89).

The default rents are new leases already, so a household starts at today's market and
then falls behind it while it stays. They are what tenants agreed to pay where statistics
publish it (the US: ACS rents of recent movers; Germany, Italy, Spain, Portugal, Ireland,
Finland, France, Austria, the UK, Iceland, Sweden, Norway, Switzerland, Canada, Belgium
from Flanders, Malta).
National averages over all tenancies are raised to a new lease by the country's
sitting-tenant discount. Elsewhere only listing portals publish rents. Their asking rents
are scaled by 0.73, the ratio of agreed to asking rents where both are measured (Germany
0.82, Spain 0.57, Italy 0.59, Switzerland 0.88, Canada 0.74, Belgium 0.82; same year).
The rent shown is the expected one, averaged over the chance of moving each year, so it
rises smoothly instead of at one guessed moving date.

Checked on history with the same birth years (ACS 2013 → 2018 → 2023), rent against the
rent index grew by this share of each cohort's income growth over the 10 years. The model
was run through the same years:

| Aged in 2013 | Survey | Model | Before v0.9.2 |
|---|---|---|---|
| 22-26 | 0.62 | 0.50-0.52 | 1.31-1.33 |
| 25-29 | 0.60 | 0.60-0.62 | 1.42-1.43 |
| 30-34 | 0.38 | 0.33-0.39 | 0.80-0.83 |

(The survey cohorts lose their higher earners to buying, and 2021-23 new leases outran
the index, so the survey's ratio is if anything high.) The wealth backtests are unchanged
in the US and slightly better in the euro area; the euro area's ownership is 0.6 points
further off.

### Job market by age and degree

The Context tab and the unemployment cost use `econ_data/labour_market.csv`. It covers
ages 20-24, 25-29, 30-34 and 25-64 and six education levels (not specified, below upper
secondary, upper secondary, associate's/short tertiary, bachelor's, master's+), on one
definition everywhere:

- **Unemployment:** the ILO headline rate.
  - Europe: Eurostat `lfsa_urgaed` (tertiary split into degree levels with OECD EAG ratios
    at 25-34).
  - US: computed from CPS basic monthly microdata (Census API, composite weights; the
    current year is year-to-date). Every month of the last two years; before that, one
    month a quarter back to 2015 for the history charts.
  - Canada/UK: OECD EAG (25-34, 25-64) and the OECD 15-24 rate × the education gap.
- **Functional unemployment** (like the US U-6): the unemployed, plus part-timers who want
  and can work more hours, plus people who want a job and could start but have stopped
  looking. It is a percentage of the labour force plus that last group.
  - Europe: Eurostat slack (`lfsi_sla_a`, `lfsa_sup_edu`) without "seeking but not
    available" (as in U-6).
  - US: CPS (part-timers wanting full-time, marginally attached).
  - Canada: OECD involuntary part-time + StatCan R6−R4.
  - UK: OECD involuntary part-time + ONS discouraged workers. This is a narrow definition,
    so the UK is understated.
  - For ages 20-24, the extra slack is the 25-29 value × (20-24 / 25-29 unemployment),
    because 15-24 slack data are dominated by students.
  - Eurostat publishes slack by age only from 2021 (the survey reform). Earlier years
    take the 2021 value and move it with the all-ages slack, which goes back to 2010
    (marked as estimates).
- **Over-qualification** (degree holders): employed graduates in jobs that do not usually
  need a degree, ISCO 4-9 (Eurostat `lfsa_eoqgan`).
  - US: occupations outside the management, business, financial and professional groups,
    except the sales/office jobs that ISCO puts in groups 2-3.
  - Not available for Canada and the UK on a comparable basis.
- **Underemployment** (the ILO's two measurable kinds), as a percentage of the employed:
  people working fewer hours than they want (part-timers who want and can work more),
  plus, for graduates, those in a job that does not need their degree (over-qualified).
  - US: counted person by person in the CPS, so nobody is counted twice.
  - Elsewhere: the part-timers come from the slack data above. For graduates they are
    combined with over-qualification as if the two were independent, because the
    surveys publish no overlap.
  - Being paid less than one's skills would earn (the ILO's income-related kind) has no
    comparable measure and is left out.

Youth (15-24) headline rates differ across countries mostly because of who is in the
youth labour force. A full-time student looking for a part-time job counts as unemployed:
about 60% of unemployed 15-24-year-olds in Sweden are students, and 30% in the US. The
rate also divides by a small youth labour force where few teenagers work.

## Validation

The model is tuned only on history: real households are started in a past survey and run
through what actually happened, then compared with the **same birth years** in later
surveys, never with another generation. Forecasts from today are not tuned to look
plausible.

### Households: the US since 1963, Italy since 1989

`python -m econsim.backtest` starts real households from past wealth surveys - couples and
people living alone, heads aged 25-60 - and runs each through what actually happened in
its country, year by year:

- **US:** the Fed's 1962 Survey of Financial Characteristics of Consumers (as "1963"),
  the 1983 SCF and every SCF from 1989 to 2025.
- **Italy:** the Bank of Italy's Survey on Household Income and Wealth (SHIW), 1989-2022.
  Net pay is grossed up with the model's own Italian tax curve.

Each household starts from its own ages, degree, children, wages, savings, retirement
accounts, home, mortgage and debts. It then lives through its country's history:
- prices of each cost, wages, rents and home prices;
- mortgage rates, market returns and deposit rates;
- unemployment;
- the tax of the time: in the US, each year's own federal income tax (brackets,
  exemptions, standard deduction or zero bracket amount, child credit, EITC from 1975);
  elsewhere, and for contributions, today's rules scaled by the average rate of the
  time against today's;
- the age people of its generation actually stopped working (OECD).

It plans its spending only with what it could see at the time: the trends of the
previous ten years and that year's rates. Its pay follows its own generation's median in
later waves, plus its own distance from that median, its own lasting and passing luck,
and years out of work. Those years come at the national rate times how often people of
its education level and age are out of work against everyone (CPS; Europe: the
Eurostat labour force survey). The plan does not foresee any of this. It expects its pay
then to rise as the pay of its older peers in work did in that survey (drifting toward
theirs as pay ranks do), with the real wage growth of the decade before; the luck that
comes is met as it comes. Its jobs pay into a workplace pension (the US employer's
contribution, 4.5% of pay, into a retirement account) only as often as households like
it have one: the SCF's share with a retirement account, by year, household type,
education and age (in 2001, 46% of singles and 68% of couples aged 25-64; singles
without a high-school diploma 10%, couples with a degree 83%). A household with an
account at the start has one then; who has one later follows the shares of the time. It may receive an inheritance or a large gift
at the chance and size the 2022 SCF reports for its age and degree. A renter's family
pays half of a first home's up-front costs with a chance of 22% (NAR 2025: 22% of
first-time buyers used a gift or loan from relatives or friends; Engelhardt and Mayer
1998: the gift covers over half the down payment), scaled elsewhere by what older
households own. Self-employment and farm income count as pay. Working-age households
that run out of savings and credit get the safety net's income support; debts that
nothing can repay are written off (bankruptcy), not counted as income. It is then compared
with the same birth years, degree and household type in every later wave: median wealth
in years of the cohort's median wages, the spread, and the share owning their home.

**Families form and part.**
- **Young adults living with their parents start too.** They are aged 25-34, from the
  CPS (US) and the SHIW (Italy), with their own pay and nothing saved. Each weighs every
  year whether to move out: the rent it saves at home against a home of its own (the
  value of independence, below). Once it heads a household, it counts in its cohort's
  cells. `python -m econsim.leaving` checks the pace on its own, against the share of
  each cohort still at home in every later survey.
- **Singles pair up** as often as their cohort's singles did, wave to wave (same birth
  years and degree), allowing for the couples that parted on the way. The partner has
  the same age and degree and earns what the cohort's couples earn beyond its singles.
  Savings and debts double: two like singles become one couple.
- **Singles plan for the family they expect.** A single expects a partner at the age by
  which half its remaining chance of one has come. That chance is read from what it
  could see in its own survey year: how much more often its elders lived as couples
  then. Until a partner comes, it plans for its own share of the couple (half the
  couple's income, costs, savings and size), and for the children it expects with them.
- **New couples have children** at the chance their cohort's couples come to have one
  (the most of them with children at home), on average 4.5 years after moving in
  (GGS-II, Compans, Trimarchi and Beaujouan 2026: 3.7-5.3 years), and a second at the
  share of parents with two.
- **Couples part** by a death (life tables by education) or a divorce: each year's
  national divorce chance, scaled for the couple's education so the national rate is
  kept. US: Martin 2006 and McErlean 2021, so couples with a degree born around 1982 part
  at 0.46 times the average. Italy: Bastianelli et al. 2024, where graduates born around
  1948 parted at 1.87 times the average and those born around 1977 at 0.85.
- **Homes from family.** In Italy, the SHIW's repeat interviews give how often a
  household comes to own a home it was handed (inherited or given). That chance depends
  on whether it lives rent-free in a home family lends it, rents or owns, and on its
  age. The same interviews give how often a lent home is taken back, and the survey how
  many young heads live in one (17-27% of those aged 18-29). An owner handed a home
  sells it; others move in, mortgage-free. Elsewhere in Europe, Italy's chances are
  scaled by the country's share of households living in a home they inherited or were
  given (ECB WP 1690, Mathä et al. 2014; Cohen Raviv and Lewin-Epstein 2021; Kunovac
  2020 for Croatia). The shares run from 0.4% in the Netherlands to 29% in Greece and
  Croatia. The US survey does not ask, so US inheritances stay cash.

**Wealth** is what the model can hold: net worth (financial assets, homes, other real
estate and businesses, less all debts) less durables, which the model counts as
spending: in the US, vehicles net of their loans and collectibles; in Italy, valuables.
The 1962 survey is read in full (businesses, other property, loans and debts by their
codebook items), and the 1983 survey's net worth is its own (B3323; its land contracts
were once wrongly subtracted as a debt).

**Survival.** A household plans as if it may not be there in a later year. Each year
counts by the chance that someone in it is still alive (Hubbard, Skinner and Zeldes
1995; Gourinchas and Parker 2002). The life tables are scaled by education. Each
education group's yearly chance of dying is the table's times a factor, solved so the
table gives the life expectancy published for that group:
- the US: Case and Deaton 2023, at 25, for 1992 and 2019;
- Europe: Eurostat, at 25, by education level, against the country's total.

In the US a man with a degree died at 0.65 times the table's rate in 1992 and 0.42 in
2019; men without one at about 1.08. Partings by death in the backtests use the same
factors.

The model has four preferences, estimated once for every country (`python -m
econsim.estimate`; 300 households per wave and type):
- **patience**;
- what owning a home is **worth beyond the money** (a share of the home's rent a year:
  security of tenure, a payment that does not follow rents, control of the home);
- how much **more it is worth while children live at home** (no forced moves, the same
  school, room of their own);
- the **value of independence**: how much less what a young adult spends is worth while
  it lives with its parents (privacy, a life of its own).

Three sources count equally: the US and Italian household backtests and the euro-area
tables (below). The loss adds, for each, the absolute errors of median wealth and of the
share owning. In the household backtests it also adds how much more households with
children own than those without in the same cells (surveys: US +10.6 points, Italy
+5.3), and the share of each cohort's young adults still at their parents'. Each error
is divided by how much the survey cells themselves differ.

The search starts from a coarse grid of the two values of owning, then goes along one
preference at a time, three more times with half the steps (60 full backtests).

| Patience | Worth beyond the money | More with children | Independence | Loss | Wealth bias (US / Italy / tables) | Ownership bias (US / Italy / tables) | Children's ownership gap (US / Italy) | At their parents' (US / Italy) |
|---|---|---|---|---|---|---|---|---|
| **0.9694** | **0.07** | **6.32** | **0.113** | **1.509** | **+0.80 / −0.40 / +0.11** | **−2.4 / −3.6 / −1.7 pts** | **+10.4 / +5.2** | **−0.4 / +5.4 pts** |
| 0.9669 | 0.07 | 6.32 | 0.113 | 1.534 | +0.69 / −0.47 / +0.08 | −2.6 / −3.7 / −1.9 pts | +10.6 / +5.8 | −0.3 / +6.0 pts |
| 0.9707 | 0.07 | 6.32 | 0.113 | 1.515 | +0.86 / −0.36 / +0.12 | −2.4 / −3.5 / −1.5 pts | +10.3 / +5.0 | −0.4 / +5.3 pts |
| 0.9682 | 0.023 | 6.32 | 0.113 | 1.573 | +0.73 / −0.44 / +0.10 | −3.0 / −3.9 / −1.8 pts | +11.5 / +6.1 | −0.3 / +5.9 pts |
| 0.9682 | 0.117 | 6.32 | 0.113 | 1.552 | +0.75 / −0.43 / +0.09 | −2.3 / −3.3 / −1.6 pts | +9.9 / +4.4 | −0.4 / +5.7 pts |
| 0.9682 | 0.07 | 7.5 | 0.05 | 1.537 | +0.75 / −0.38 / +0.10 | −2.4 / −3.4 / −1.8 pts | +10.7 / +5.5 | −0.2 / +8.7 pts |
| 0.9682 | 0.07 | 7.5 | 0.2 | 1.675 | +0.75 / −0.58 / +0.06 | −2.4 / −5.2 / −1.5 pts | +10.3 / +8.9 | −1.8 / −3.6 pts |
| 0.968 | 0.75 | 6 | 0.2 | 2.007 | +0.86 / −0.56 / +0.05 | +1.0 / −2.3 / −0.6 pts | +0.6 / +2.6 | −5.4 / −4.4 pts |

Wealth is in years of the cohort's median wages. What the search found:

- **Owning is worth a little to everyone and much more to families.** A general value
  of 0.07 of a year's rent closes part of the ownership gap. At 0.75, US ownership comes
  out right, yet families own 0.6 points more than others, against 10.6 in the survey.
  The part for children gets both gaps right. The loss is nearly flat in it from about
  4.5: past that, every family that can buy does, and the rest lack the money. So the
  backtests fix a floor for it, not the value.
- **Independence is worth about a tenth of what a young adult spends.** Higher values
  bring Italy's young adults out of their parents' homes on time, but those who leave
  early then save less: Italian ownership falls (−5.2 points at 0.2) and families' gap
  grows. Italy's young adults stay home 5 points more than the census shows at the best
  point; the US is right.
- **Ownership is 2-4 points short** in every source, half the gap of v0.12.
- **Patience is 0.969.** The US saves too much at any patience that suits Italy and the
  euro-area tables (Known limitations).

**Buying a home.** Renters decide for themselves whether and when to buy
(`home_buying="when_it_pays"`; `econsim.tenure`). Owning, less what owning is worth to the
household beyond the money (above), must cost less a year than renting the same home.
The cost of owning (the user cost) counts:

- interest on the loan and on the household's own money tied up in the home (after tax
  and fees);
- upkeep, property tax, insurance and mortgage insurance, less interest relief (in the
  US, the income tax that itemising saves, beyond that year's standard deduction);
- the yearly chance that owners of that age move again, times the costs of selling,
  buying and moving;
- this purchase's own costs, spread over the years left;
- less the rise in prices the household expects (the last ten years' trend, for ten
  years).

The home is the one the household wants for the family it expects. Owners stay put as
the family grows, so a buyer takes room for the most children it expects at home over
its expected stay: US owners with one child have 5.8% more home than couples without
at the same income, age and degree, 15.1% with two or more (Italy 6.9% and 9.7%;
`tools/owner_child_factors.py`, SCF 1963-2025 and SHIW 1989-2022).

The plan must also expect to live better buying in that year than in any other, or than
renting for good. It saves the down payment, taxes, fees and lenders' reserve by the
end of the year before. Where lenders would not lend enough for the home it wants, it
expects to settle for one 10-30% cheaper, as first-time buyers do. A home's value is
drawn on in retirement, and the spending plan each path is valued with counts it: a
buyer does not save for a retirement the home will pay for. (Before v0.12 it did, then
spent the home on top: buying looked worse than it is, by enough that a German couple
without children rented for good though owning cost them half as much as renting.)
Purchases are weighed at any age: older buyers borrow on their
pensions or pay from savings. Lenders and savings must allow it: minimum down payments
are each country's legal or usual minimum (the US: FHA's 3.5%, with its 1.75% upfront
premium), and special schemes for young buyers only from the year they began (Italy
2021, Spain 2023, Portugal 2024).

Households change tenure only in a year they move: renters' yearly chances of moving
(CPS by age, scaled by each country's renter mobility) add up, and each whole move is a
chance to buy. A renter that planned no purchase weighs buying again then, with what it
can see that year: its savings, and in backtests that year's rates, prices and trends
(forecasts: the same outlook, from where it now stands). German, Italian and
Dutch renters move a third as often as American ones, and buy that much more slowly.

What this shows:

- **Wealth** comes out right on average across three decades of Italian start years,
  with the same preferences for 1989 and 2022 households: the saving differences between
  eras come from rates, taxes, prices and pay. Across six decades of US start years it
  is about 1.2 years of wages too high (Known limitations).
- **Ownership is about 5 points low in the US and 4 in Italy** (12 and 6 without the
  value of owning). Families own more than other households, by as much as in the
  surveys.

### Euro area: the HFCS tables

The euro area's wealth survey (ECB HFCS, waves 2010, 2014, 2017 and 2021, in 15-22
countries) publishes no household records without an application, and its tables by age
only as PDFs. `tools/hfcs_tables.py` compiles all four waves' tables into
`reference/hfcs_tables.csv`: net wealth, ownership, home value, financial assets, debt and
gross income, by 10-year age band of the reference person, plus each country's fieldwork
dates. The build converts non-euro countries to their currency.

Two countries' own surveys reach further back, and replace their HFCS rows in the same
layout:

- **Spain:** the Bank of Spain's Survey of Household Finances (EFF), every wave from
  2002 to 2024. Its 2011-2020 waves are Spain's HFCS waves. The bank publishes them in
  2024 euros; the build puts them back in each wave's money with Spain's CPI.
- **Finland:** Statistics Finland's household wealth survey, 1987 to 2023 (ten waves).
  Its youngest band is 16-34, used for 25-34. It publishes disposable income only, grossed
  up with the model's Finnish tax curve at that year's tax level.

`python -m econsim.backtest_eu` then starts a small synthetic population of couples in
every country and wave, where the survey found households aged 30, 40 and 50:

- **Incomes and wealth.** Five income levels around the median household income of that
  age. Owners and renters come in the survey's proportion (more owners at higher incomes),
  owners with the median home value and debt. Financial assets are scaled so the
  population's median net wealth is the survey's.
- **Buying.** Renters decide whether and when to buy, as in the household backtest (above).
  Each renter couple is run twice, without and with family help toward the first home,
  weighted 78 / 22.
- **History.** The couples live through their country's history (`eu_history.csv`: the
  HICP and each budget line's index, average wages, house prices, rents, ECB rates on new
  mortgages, bond and money-market rates, deposit rates, unemployment, and European stock
  returns in local currency). They earn what their cohort's households earned in the later
  waves.
- **Young adults at home.** Where Eurostat finds young adults living with their parents
  (ilc_lvps08), they start a few years before the cohort's first wave: at 27 for the
  cohorts starting at 30, and at 32 for those starting at 40. Each is single, at the
  cohort's five income levels, with nothing saved. It pairs up as its cohort's adults
  did in the 2001, 2011 and 2021 censuses (the share living in a couple by age). It may
  have a home family lends it, as often as Italy's young heads do, scaled by country
  (above), and it decides for itself when to leave. Those still at home in the first
  wave who have left by a later one join the cohort's households there. One who left
  alone is a new household. One who left with a partner counts by the chance the
  partner was at home too, over two, since joining a partner with a home of their own
  makes no new household. Five years after 27, the model has 48% of them still at home;
  Eurostat's cohorts have 43%.
- **Comparison.** They are compared with the same birth years in each later wave, on net
  wealth without occupational pensions (as the HFCS measures it).

The same method, run on the SCF laid out as HFCS tables (`scf_tables.csv`), checks its own
error, because the US household backtest gives the answer it should reproduce:

- Wealth: +0.33 (households: +1.22), with a mean absolute error of 0.86. The tables
  count all net wealth, businesses and other real estate included; the household
  backtest's survey side leaves them out (Known limitations).
- Ownership: +4.6 points (households: −4.9). The table method reads US ownership about
  9 points higher than the household backtest does.

Result for 22 countries, 516 cells (start waves 1987-2019, 2-36 years later), at the
estimated preferences:

| | Bias | Mean absolute error |
|---|---|---|
| Wealth (years of the cohort's median income) | +0.10 (without the value of owning: −0.16) | 0.89 (0.91) |
| Home ownership (percentage points) | −4.8 (−9.5) | 10.2 (12.4) |

Ownership comes out of each renter's own decision. It is low nearly everywhere, less in
the west and north than in the east and south (Luxembourg 0, France, Finland and Cyprus
−1, Belgium, Germany and Croatia −2, Spain −5, the Netherlands −6, Italy −8, Portugal
−10, Greece −11, Slovenia −12, Ireland and Malta −13, Estonia −14, Poland, Hungary and
Lithuania −15 to −18), likely because there many more homes came from
privatisation after 1990 or by inheritance than were bought. By country (mean error, in years of income):

- **Too much wealth:** Croatia (+2.1), Greece (+0.9), France, the Netherlands and
  Portugal (+0.8), Estonia and Slovenia (+0.7).
- **Too little:** Finland (−0.8), Malta (−0.8), Italy (−0.2), Germany (−0.1).
- Most others are within ±0.6, Spain (+0.45) among them across its 2008-2014 crash.

### Same model in every country

| | All countries | Where the data differ |
|---|---|---|
| Careers | Four situations, the same rules | US: CPS microdata; elsewhere national LFS shares, US pay ratios and moves |
| Generation gaps | Today's brackets + the part of the gap that lasts | US: CPS ASEC, SCF; Europe: SES earnings (persistence from the US), LFS unemployment |
| Spending | The life-cycle plan with one patience for every country; the basket it is spread over: the survey basket raised to national accounts | Each country's own pay, prices, taxes, pensions, rates, housing and risks |
| Starting wealth by age | The median of households that age, owners and renters | US: SCF couples by degree; euro area: HFCS, all households by age; elsewhere enter yours |
| Backtests | The same model and behaviour, started in past surveys | US: SFCC 1962, SCF 1983-2025 households; Italy: SHIW 1989-2022 households; euro area: HFCS tables (checked on the SCF) |
| Savings | Typical households' deposit and stock shares | ECB DWA (euro area), SCF (US); elsewhere the sector moved by the median gap |
| Homes | Follow the price index and income, and the lending rules | Refinancing only where loans can be repaid without penalty (US, DK) |
| Means-tested help | OECD tax-benefit curves outside the US | US: EITC, CTC, Medicaid / CHIP |

`python -m econsim.calibrate` prints each country's population saving rate against its
national accounts: a check, not a fit (nothing is fitted per country).
`python -m econsim.estimate` estimates the four preferences (patience, what owning is
worth, more with children, and independence) on the backtests. With `--evaluations FILE` it writes each
evaluation to the file as it goes, and a search stopped part way resumes where it was
(the runs are deterministic; the file must come from the same code, data and sample).

## Data

Everything comes from official APIs, except what no API publishes comparably (curated in
`econsim/params/`, below). The main tables in `econ_data/`:

| Table | What | Source |
|---|---|---|
| `earnings_profile.csv`, `education_pay.csv` | Gross earnings by age and percentile; pay by degree | Eurostat SES (nowcast with national-accounts salaries), ONS ASHE, BLS CPS, StatCan LFS; OECD Education at a Glance |
| `tax_curve.csv` | Income tax and social contributions by multiple of the average wage | OECD Taxing Wages, Eurostat |
| `couple_budget.csv`, `budget_coverage.csv` | The survey couple's spending by category; national-accounts consumption ÷ survey spending per category | Eurostat HBS, BLS CE, StatCan SHS, ONS Family Spending; Eurostat `nama_10_co3_p3`, BEA PCE |
| `life_events.csv` | Home prices, down payments, transfer taxes, mortgage rates, rents, childcare, children's costs, emergencies | Eurostat, OECD, NAR, Census ACS, CMHC, reference values |
| `labour_market.csv`, `us_career.csv`, `part_time.csv` | Unemployment, slack, over-qualification by age and degree; US situations, pay, moves and raises; part-time shares | Eurostat LFS, CPS basic monthly microdata (Census API), OECD, StatCan, ONS |
| `cohort.csv` | Statistics by single year of age × survey year × degree, for following cohorts | Census CPS ASEC 2003-2026, Fed SCF 1989-2025, Eurostat LFS 2000-2025, SES 2006-2022 |
| `us_history.csv`, `eu_history.csv` | What happened year by year: prices and each cost category, wages, home prices, rents, rates, returns, unemployment | FRED, BLS, Kenneth French data library; Eurostat, ECB, OECD, BIS |
| `scf_households.csv`, `scf_tables.csv`, `hfcs_tables.csv` | The backtests' starting points and targets | Fed SCF summary extracts; ECB HFCS statistical tables |
| `start_wealth.csv` | What US couples of each age and degree hold now | Fed SCF 2025 |
| `family.csv` | Mothers' employment × hours vs women without children; average age of leaving home | Eurostat LFS, CPS microdata, StatCan |
| `pensions.csv` | Net replacement rates, future retirement ages, life expectancy at 65 | OECD Pensions at a Glance |
| `rates.csv`, `mortgage_longrun.csv`, `portfolio.csv` | Yields, short rates, deposit and mortgage rates; how households hold their savings | OECD, Eurostat, ECB MIR and DWA, FDIC, BoE, SSB, SNB, Freddie Mac |
| `price_outlook.csv`, `market_index.csv` | Each budget line's price trend; US inflation expectations and household cost index; home-price, rent and fuel indices | Eurostat HICP, BLS CPI, FRED, BIS, NAR, EIA |
| `spending_level.csv` | Each country's calibrated spending level and the saving rate it reproduces | `econsim.calibrate` |
| `econ_long.csv` | Every observation, tidy, with its source and comparability note | All of the above |

Survey-based saving rates (Eurostat's experimental `icw_sr_*`, 30-50% in most countries)
are not used: they pair surveyed incomes with surveyed spending, which surveys
under-record.

### Curated parameters (`econsim/params/`)

These are things no statistics API publishes comparably. Every value has a source and a
quality grade (A statutory/official, B official but approximated, C estimate), and the
app's Sources tab lists them. They ship with the code, so changing one needs no data
rebuild.

| File | Contents |
|---|---|
| `housing.csv` | New-lease market rents (~70 m², excl. utilities); existing-home prices (national median per m² × 85 m², or per home) |
| `lending.csv` | Minimum down payment (and for young buyers), payment-to-income / loan-to-income caps and stress rates, typical term, rate-fixation period and 2005-2025 average rate, transfer tax and closing costs, property tax, home insurance, mortgage-interest relief, borrower insurance |
| `household.csv` (+ `household_sources.csv`) | Cars (price, insurance, tax, fuel, km, maintenance, tolls, transit pass), health premiums and out-of-pocket costs, parental leave (months, replacement, caps), free pre-school and school ages, compulsory occupational pension contributions, pension replacement rate, employer match, investment tax drag, wealth tax, typical wedding cost, long-run real wage growth |
| `student_debt.csv` | Typical student debt by degree (US, UK, Canada) |
| `us_states.csv` | Health-premium and car-insurance factors and state paid family leave (curated). The ACS columns (recent-mover rents, home values, property taxes, full-time earnings) and BEA price parities are refreshed from the Census and FRED APIs by the build; the CSV values are the fallback |
| `us_state_tax.csv` | 2026 state income tax brackets, deductions and exemptions (Tax Foundation), local income tax, state payroll taxes |
| `mortality_education.csv` | Death rates by education against the life table, solved to published life expectancy by education (US: Case and Deaton 2023; Europe: Eurostat): `tools/mortality_education.py` |
| `divorce_education.csv` | Divorce by education against the married average, by birth cohort (US: Martin 2006, McErlean 2021; Italy: Bastianelli et al. 2024): `tools/divorce_education.py` |
| `home_transfers_country.csv` | Share of households living in a home they inherited or were given, by country (ECB WP 1690; Cohen Raviv and Lewin-Epstein 2021; Kunovac 2020) |
| `with_parents_eu.csv`, `couples_census_eu.csv` | Young adults living with their parents by age and year (Eurostat ilc_lvps08), and adults living in a couple by age in the 2001, 2011 and 2021 censuses (Eurostat census hub): `tools/with_parents.py` |

## Project layout

| Path | What |
|---|---|
| `run.py` | Setup and start (standard library only): venv, packages, data, tests, the app |
| `build_econ_dataset.py` | Runs the dataset builder (`econdata.build`) |
| `econdata/build.py` | The builder's command line: every source, the derived tables, writing, the summary |
| `econdata/fetch.py`, `clients.py`, `tidy.py` | HTTP with a disk cache and retries; clients for Eurostat, OECD, FRED, World Bank and StatCan; the tidy row layout |
| `econdata/config.py`, `version.py`, `references.py` | Countries, currencies and comparability notes; `DATA_VERSION`; hand-curated reference values |
| `econdata/sources/` | One function per source, grouped by topic (income, labour, cohorts, history, saving, prices, spending, housing, energy and health, life events, uncertainty, wellbeing, public finance, hiring, consumption) |
| `econdata/derive/` | The derived tables, grouped by topic (earnings, budget, life events, tax, labour, wealth, macro, history, snapshot) |
| `econsim/model.py` | `Sourced` (value + provenance), `CountryData`, `Plan` |
| `econsim/data.py`, `params.py`, `params/*.csv` | Builds `CountryData` from the tables and the curated parameters (+ US state) |
| `econsim/inputs.py` | Every input of a run resolved with its source; starting wealth; the horizon |
| `econsim/engine.py` | `simulate()`: one household, year by year; `to_display()` for real/nominal and currency |
| `econsim/household.py`, `money.py`, `assumptions.py` | The parts of a year (prices, pay, leave, costs, loans, cuts, summary); money arithmetic; the model's calibrated behaviour and fixed rules |
| `econsim/tax.py`, `career.py`, `cohort.py` | Taxes (local, US residents, US citizens abroad); careers; generation gaps |
| `econsim/history.py`, `backtest.py`, `backtest_eu.py`, `calibrate.py`, `validate.py` | What actually happened; the backtests; the spending levels; the cohort checks |
| `app.py` | The Streamlit page: sidebar → plan → simulation → header and tabs |
| `ui/sidebar.py`, `plan.py`, `header.py` | The sidebar (one function per section), the `Plan` it describes, the headline numbers |
| `ui/tab_*.py` | One module per tab; each `render(page)` draws from the run's results |
| `ui/settings.py`, `names.py`, `share.py` | Settings kept in the browser; their fixed names and migration; the share link |
| `ui/charts.py`, `common.py` | Chart style (palette, layout, event markers) and labels for sourced values |
| `components/settings_store/` | A tiny Streamlit component (plain HTML/JS) that keeps the settings in the browser |
| `reference/hfcs_tables.csv`, `tools/hfcs_tables.py` | The ECB HFCS statistical tables (PDF only), compiled into one table, and the script that does it |
| `tools/golden.py`, `app_golden.py`, `build_golden.py` | Exact-results checks for refactoring (below) |
| `tools/rent_research.py`, `econsim/params/renting.csv` | The data behind the renting assumptions (US: Census ACS PUMS, CPS ASEC; every country: OECD, EU-SILC) and the table it writes |
| `tests/` | Engine (synthetic country), life events, curated rules, every country's invariants, careers, cohorts, backtests, the builder's parsers, settings, and the app (Streamlit AppTest) |

## Development

```
.venv/bin/pip install -r requirements-dev.txt     # ruff, vulture, pylint (in the venv only)
.venv/bin/python -m pytest -q                      # tests (UI and backtest tests need the data)
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

**Speed.** The backtests and the estimation spend nearly all their time in each
household's spending plan. [numba](https://numba.pydata.org/) (in `requirements.txt`)
compiles that step about ten times faster, with the same results to 1e-13; where numba
cannot be installed, the same code runs as plain numpy. Countries and histories
are built once and shared with the worker processes (on Linux and macOS, which fork). The
estimation draws its households, plans and survey cells once and reuses them at every
set of preferences; the comparison with the surveys works on arrays. One evaluation (the
three sources, 300 households per wave and type, 18 workers) takes about 6 minutes, with
the workers busy over 90% of the time, against about 50 minutes before v0.12: a whole
estimation (about 30 evaluations, the starting grid included) takes about 3.5 hours. None
of this changes a result: the backtests' outputs are identical to the last bit.

Code style: [STYLE.md](STYLE.md) (names, units, numbers, docstrings, which names are
contracts). `tests/test_style.py` checks every name against `tests/vocabulary.txt`.

CI runs the linter, the formatter check and the tests on every push. On a release, it
runs the full suite on the built data (above). `FRED_SMOKE=1 pytest tests/test_fred.py`
checks the live FRED endpoints.

**Changing code without changing results.** Record every result first, then check after
each step. All three checks must report everything identical:

```
.venv/bin/python -m tools.golden save         # ~200 plans: every country, US states, careers,
.venv/bin/python -m tools.app_golden save     #   owners, the backtests' history path; the app's pages
.venv/bin/python -m tools.build_golden save   # the whole data build, offline from the download cache
... edit ...
.venv/bin/python -m tools.golden check
.venv/bin/python -m tools.app_golden check
.venv/bin/python -m tools.build_golden check  # run on the same day as `save`
```

The recordings are kept next to the data (`econ_data/golden*/`), because they depend on it.
Save them again after a deliberate change to the model.

**Changing the model.** Judge a change of behaviour on the backtests
(`python -m econsim.backtest`, `python -m econsim.backtest_eu`), not on whether today's
forecast looks plausible. Then refit the spending levels (`python -m econsim.calibrate`,
or rebuild the data).

**Settings.** Every setting has a fixed name (`ui/names.py`), such as `w:p1_age` or
`k:rent@USA-CA` (per place). Those names are what the browser saves and what share links
carry, so they must not change. A renamed setting gets an entry in `migrate` instead:
version 1 links (v0.8) are migrated, and links made by a newer version than the one
opening them are refused rather than half-applied. Settings whose default depends on
others (e.g. the marriage age on partner 1's age) follow their default until you change
them.

## Known limitations

- **Careers outside the US.** Only the US has matched panels. Elsewhere, careers use the
  US pay ratios between situations and the US pace of moves, with each country's own mix.
  The CPS pools both sexes and parents with non-parents (the child-penalty module adjusts
  the main parent).
- **Europe's backtest** rests on the HFCS tables, not on households: all households
  (singles too) by 10-year age band, with the couples rebuilt from medians. On the US,
  this method reads wealth about 0.2 years of income lower than the household backtest
  does, and ownership about 6 points higher. The UK, the Nordic countries outside the HFCS, Switzerland and Canada have no
  wealth backtest.
- **Workplace pensions.** Defined-contribution pensions outside the US (UK auto-enrolment,
  NL, CH) are not separate accounts: the OECD replacement rate covers mandatory schemes
  only.
- **Tight budgets.** With realistic spending, many couples with children live pay cheque
  to pay cheque. For them, more rent means less other spending, not less wealth.
- **Starting wealth by age** is available for the US (SCF, couples by degree) and the euro
  area (HFCS 2021, all households by age only); elsewhere, enter yours.
- **Generation gaps for Europe** rest on four SES waves in 10-year bands, and borrow from
  the US how long gaps last.
- **Singles** are simulated (one adult, with or without children, one car, a smaller
  home). In forecasts a single stays single. In the backtests, singles pair up and
  couples part (above), but those who part do not pair up again.
- **Homes from family** are measured in Italy only. Elsewhere in Europe the Italian
  pattern by age is scaled by each country's share of homes inherited or given; Czechia,
  Lithuania and Latvia publish no such share, and the US survey does not ask.
- **Home ownership** is about 2.4 points low in the US backtest and 3.6 in Italy, with
  the value of owning estimated (above). What owning is worth to families comes out
  large (6.3 times a year's rent, every year children live at home, though the backtests
  fix only a floor of about 4.5): it may also stand in for
  what the model leaves out, such as help from family beyond the down payment and
  homes inherited. One value serves every country, whatever its tenant protection. Owners sell and rent at the measured
  rates (FHFA, JCHS) and couples part, but no one moves in with family.
- **Rents.** Seventeen countries use what tenants agreed to pay (official statistics).
  Sixteen others publish no rent levels, only listing portals: their asking rents are
  scaled by one ratio of agreed to asking rents (0.73), measured in six countries where
  the ratio ranges from 0.57 to 0.88 (quality C in `params/housing.csv`).
- **Lending rules in the past.** US backtests use each year's average loan-to-price
  and term (FHFA MIRS, 1963-2018) and Italy's 50% loan-to-value cap before 1995.
  Payment-to-income limits are today's (the US: FHA's 31% of gross for the mortgage
  payment, taxes and insurance, tighter than conventional loans' limit on all debts),
  and other countries use today's rules. Most European caps on loans and payments date
  from 2015-2019, so buyers earlier in the euro-area backtest meet limits they did not,
  and fewer young households there buy than did. Only
  schemes for young buyers apply from the year they began (Italy 2021, Spain 2023,
  Portugal 2024, Estonia 2000, Latvia 2015; Cyprus's start year is not known: every
  year).
- **US wealth** comes out about 0.8 years of the cohort's median wages too high in its
  backtest, at any patience that suits Italy (−0.4) and the euro-area tables (+0.1).
  Survey wealth now counts businesses, other real estate and other debts, as the model
  holds wealth, and the plan allows for the chance of not being there to spend it; what
  is left may be US households' spending on things the model does not see (health
  costs in old age, help to grown children).
- **Renting outside the US.** Every renting value is measured from published tables
  (OECD, Eurostat, national statistics) and checked on US microdata, not computed from
  each country's own microdata (available only to research institutions). The moves are
  from 2012. The sitting-tenant discount is measured in Germany and Austria only;
  elsewhere it follows how often renters move. Child factors at 1.00 (Ireland, Poland,
  Portugal, Romania) mean the tables show no extra rent for families once income and
  reduced rents are allowed for, more likely a limit of the tables than of families.
- **Young buyers.** Forward from today, two graduates at 25 who have children at 32 and
  34 buy at 35 in the US and Italy, 30 in Germany, 36 in France, 34 in the UK and 53 in
  Spain. Without children, the same couple buys at 34 in the UK, 35 in Italy, 52 in
  France and 53 in Germany and Spain (German renters rarely move, and buy only when
  they do). In the US it rents for good: at today's mortgage rates (7.2%, and 7.6% in the
  market's outlook), owning the same home costs 1.1-1.4 times its rent for as long as the
  forecast holds those rates. This is a prediction, not something tuned.
- **Regional job markets.** Labour-market rates are national: US states use the national
  rates (pay follows each state's full-time earnings).
- **Field of study.** Pay by degree is a national average gap; field of study, which
  matters as much, is not modelled.
- **Estimates.** Several rents, home prices, car costs and wedding costs are estimates
  (quality C). Edit `econsim/params/*.csv` if you know better values.
- **No budget survey** here for Switzerland, Iceland and Liechtenstein: they use a
  neighbouring country's quantities at local prices, scaled to local incomes.
- **Family help and inheritances** are an input in forecasts, not predicted (the sidebar's
  share of the first home's up-front costs that family pays). Backtests
  draw them at the US chances (SCF 2022), with amounts scaled by what each country's
  older households own (HFCS median net wealth at 75+, in years of the average wage,
  against the US). Who inherits is the US pattern everywhere.
- **Retirement.** In forecasts neither partner dies before the horizon; in backtests a
  widow or widower draws a survivor pension (the US: the larger of the two; Italy 60%,
  Germany 55%, France 54%, Spain 52%, Portugal 60% of the late partner's; elsewhere 50%,
  unsourced), without income tests. Pension-pot withdrawals are not taxed separately (the OECD net rates tax the
  mandatory pension only). Basic/minimum pensions for people with short careers are
  covered only by the safety net.
- **Savings.** The savings mix starts as typical households' (bottom 70% by wealth) and
  moves toward the whole household sector's as savings grow. Interest on deposits is not
  taxed.
- **The top of each generation's wealth distribution** is still too low. In the US, the
  median of the best-paid third is about 2.9 years of wages short (2010 and 2016
  starts), while the median of everyone is 0.8 too high: the model spreads wealth too
  evenly across earners. Since v0.13 survey wealth counts businesses, other real estate
  and other debts, which the best-paid hold most of, and own businesses and returns
  above the market's are not modelled. Europe's
  backtest checks medians only, because the HFCS tables give no spread by age.
- **Shocks.** In forecasts, divorce, disability and health shocks are not modelled; use
  the job-loss scenario for an income shock. Backtests draw divorces: savings and debts
  split in two, the home sold or (half the time) kept with half its equity paid out,
  from savings first and the rest added to the mortgage. Forecast couples never part.
- **Spending at very low incomes.** The least a household spends is a share of its
  expected income, not an absolute minimum, so a household with almost no income plans
  to spend almost nothing beyond what the safety net pays.
- **Euro-area couples' children.** The HFCS tables give household size, not children, so
  the table backtest gives every couple children at 32 and 34, and the couples its young
  adults form two children after moving in. Under a large value of owning for families,
  that raises ownership in the tables.
- **Also not modelled:**
  - means-tested health subsidies (CH premium reductions, NL zorgtoeslag);
  - Hungarian Babaváró loans;
  - child benefits that vary with the child's age;
  - part-time work after children (use the leave slider or career growth);
  - US expat state tax;
  - PFIC and NIIT.

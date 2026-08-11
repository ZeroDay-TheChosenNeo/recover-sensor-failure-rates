# recover-sensor-failure-rates

A hard, programmatically verified task for evaluating coding agents.

Everything the solver sees is `task/instruction.md` and `task/environment/data/`. This README
is the design record: it explains the estimand, construction, traps, hidden truth and empirical
calibration.

```bash
scripts/run_task.sh task oracle   # reference solution -> reward 1
scripts/run_task.sh task nop      # no solver          -> reward 0
```

## The task

An industrial maintenance archive contains 405,005 inspected at-risk unit-months from 85,404
units and four sensor models. The procurement question is each model's probability of failure
before 60 months in one common operating-environment mix, followed by the reliability ranking.

This is not a cohort table. A unit may enter the archive years after commissioning, conditional
on having survived that long. Its interval is inspected with a probability that depends on model,
service age, archive epoch and a pre-period warning signal. The historical environment and entry-
age mixes also differ sharply across models. The exact interval inclusion probability, original
age since commissioning and the desired fleet mix are shipped, so the requested quantity is
identified without reconstructing the inspection policy.

## Why the obvious answer is confidently backwards

The raw event rate per inspection is monotone in exactly the wrong direction:

| model | true standardised failure by 60 months | failure per inspected interval |
| --- | ---: | ---: |
| aster-4 | **0.67872** | 0.04635 |
| brim-7 | **0.77702** | 0.03674 |
| calder-x | **0.84575** | 0.01851 |
| doria-pro | **0.89745** | 0.00991 |

Thus raw inspection rates crown the truly worst model and place the truly best last. This is
stable rather than sampling noise: the archive schedule preferentially inspects aster at old
service ages, and doria at young ages, while warning-triggered inspection enriches every model's
observed rows for impending failure. The raw statistic mixes those schedules instead of comparing
reliability.

A Kaplan-Meier-style calculation with time zero reset to archive entry is more sophisticated and
more misleading. Delayed entry is not commissioning: an aster unit entering at month 38 has
already survived 38 months. Treating it as newborn moves the four estimated rates to 0.962,
0.962, 0.917 and 0.878 and reverses the ranking. A historical environment standardisation answers
a third, different question. The data deliberately make that route a near miss (6.70% error),
which is outside the 5% band.

## Identification and reference method

For an inspected interval with inclusion probability `p`, the row represents `1/p` at-risk
intervals in the source archive. The reference fits a marginal discrete-time hazard over these
Horvitz-Thompson weighted risk sets, retaining separate model and environment effects and a cubic
curve in the original `age_month`. Smooth age is used only to stabilise finite-sample sparse cells;
the inclusion weights perform the selection correction.

For model `m` and environment `e`, monthly hazards are converted to cumulative failure as

`F_m,e(60) = 1 - product(age=0..59) (1 - h_m,e(age))`.

Those four environment-specific curves are then averaged with `standard_fleet.csv`. Weighting
historical rows by their own environment counts, treating each inspection as a unit, resetting age
at entry, or multiplying by the inclusion probability all estimate different quantities.

Positive support is visible in the design: the inspection probability is bounded below by 0.025,
and a commissioning-entry component exists for every model/environment combination. The maximum
inverse intensity is 40. This keeps the task conceptual while still requiring careful
implementation.

## Data generation and hidden truth

`task/build/generate.py` holds the full world in one `CFG` dictionary. It generates 96,000
installed units from commissioning, service-age hazards with model, environment, nonlinear age
and transient warning effects, model-specific delayed archive entry, administrative censoring and
four inspection epochs. Inspection is sampled after the warning is observed but before that
interval's Bernoulli failure outcome is realised. Failed units leave the risk set.

The hidden truth is not an estimate from the shipped inspections. For every model, environment
and service age, the generator integrates the exact logistic failure surface over the independent
warning distribution using 36-point Gauss-Hermite quadrature, multiplies the resulting monthly
survivals, then applies the published target environment weights. It writes only four final rates
to `task/tests/truth/failure_rates.npz`. Tests are copied into the running container only after the
solver phase.

Re-running the generator with its fixed seed reproduces the shipped CSV and gzip bytes, including
a gzip header with fixed timestamp.

## Verification

The solver must write `/app/failure_rates.json`. The verifier parses only that JSON; it never
imports solver code. It runs pytest from a new temporary directory under `PYTHONSAFEPATH=1`, then
checks schema, all four rates at 5% relative tolerance, and the complete ranking exactly. An empty
run has no artifact and scores zero.

The reference's largest error is 2.13%, leaving more than a factor of two to the band. The smallest
adjacent truth gap is 6.1 percentage points (calder versus doria), while the accepted intervals do
not determine the ranking automatically; ranking is therefore an intentional independent check.

## Calibration

`python3 task/build/calibrate.py` regenerates this table from the shipped log and the real hidden
truth. Correct smooth-IPW conventions pass. Each deliberately wrong identification route fails;
the closest is historical-mix weighting at 6.70%, just outside the band.

| route | aster-4 | brim-7 | calder-x | doria-pro | max rel err | ranks correctly | verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| IPW smooth marginal hazard, cubic (reference) | 0.66425 | 0.77362 | 0.83121 | 0.89224 | 2.13% | yes | **pass** |
| IPW smooth marginal hazard, quadratic | 0.66200 | 0.77168 | 0.83000 | 0.89121 | 2.46% | yes | **pass** |
| IPW smooth marginal hazard, quartic | 0.66407 | 0.77344 | 0.83117 | 0.89217 | 2.16% | yes | **pass** |
| IPW, weights clipped at 20 | 0.66695 | 0.78133 | 0.85088 | 0.90375 | 1.73% | yes | **pass** |
| unweighted smooth hazard | 0.73904 | 0.84265 | 0.90364 | 0.94137 | 8.89% | yes | fail |
| inclusion probability used as weight | 0.78117 | 0.88310 | 0.93890 | 0.96610 | 15.09% | yes | fail |
| IPW, age reset at archive entry | 0.96205 | 0.96196 | 0.91687 | 0.87763 | 41.75% | **no** | fail |
| IPW, historical environment mixes | 0.72417 | 0.78822 | 0.81860 | 0.85664 | 6.70% | yes | fail |
| raw failures per inspected interval | 0.94202 | 0.89414 | 0.67400 | 0.44971 | 49.89% | **no** | fail |
| failures per unit ever inspected | 0.22316 | 0.14740 | 0.07445 | 0.05952 | 93.37% | **no** | fail |

The four correct conventions occupy a 0.73 percentage-point error range. The nearest wrong route
is 1.34 times the tolerance, and the central traps miss by 8.89% to 93.37%. This calibration is
against the exact same verifier truth and data that ship.

## Reproduce

```bash
cd task
python3 build/generate.py /tmp/sensor-data /tmp/sensor-truth
python3 build/calibrate.py
cd ..
scripts/run_task.sh task oracle
scripts/run_task.sh task nop
```

## License

MIT, see `LICENSE`.

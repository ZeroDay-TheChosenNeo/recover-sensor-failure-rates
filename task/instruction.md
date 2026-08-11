`/app/data` contains an industrial sensor inspection and maintenance archive. Four sensor
models are being considered for a fleet-wide procurement decision.

- `inspections.csv.gz` has one row for each inspected at-risk unit-month. `age_month` is age
  since commissioning (the interval is `[age_month, age_month + 1)`), not time since archive
  entry. `entry_age_month` is the unit's age when it first became eligible for this archive.
  `failed_next_month` is one if the unit failed in that interval. `warning_index` was measured
  at the interval start. `inspection_probability` is the exact probability that this at-risk
  interval was included, fixed from model, age, warning state and archive epoch before its
  failure outcome occurred. Inclusion used no other information.
- `sensor_models.csv` is the model register.
- `standard_fleet.csv` gives the environment mix for the procurement comparison. Its weights
  sum to one. Every model must be evaluated under this same mix, not its historical mix.
- `archive_epochs.csv` documents the inspection-schedule epochs.

The archive is not a census. Inspection is condition-dependent, units enter at different ages
after surviving to entry, and the models have different age and environment mixes. There is
positive inspection probability for every model/environment/service-age cell through month 60.

Estimate, for every model, the probability that a newly commissioned unit fails before age 60
months under the environment mix in `standard_fleet.csv`. Rank models from lowest failure
probability (best reliability) to highest.

Write `/app/failure_rates.json` with this exact structure (numbers are placeholders):

```json
{
  "failure_rate_by_60_months": {
    "aster-4": 0.0,
    "brim-7": 0.0,
    "calder-x": 0.0,
    "doria-pro": 0.0
  },
  "ranking_lowest_failure_first": ["aster-4", "brim-7", "calder-x", "doria-pro"]
}
```

Each rate must be within 5% of its true value in relative terms. The ranking must match exactly.

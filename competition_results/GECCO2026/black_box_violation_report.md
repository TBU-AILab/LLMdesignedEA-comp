# Black-Box Rule Violation Report - GECCO 2026

This report summarizes strong violations of the black-box benchmark rule found during the source-code audit of submissions in `algorithms/GECCO2026`. Function-evaluation budget risks are intentionally excluded from this report.

## Rule Interpretation

The competition rules require that the GNBG benchmark is treated strictly as a black box. Under a black-box setting, an algorithm may query candidate solutions through the objective or fitness function and may use generic interface information such as dimensionality, variable bounds, and the allowed evaluation budget.

However, the algorithm must not inspect or exploit benchmark-internal parameters such as component structure, landscape-generation parameters, rotation matrices, optimum values, optimum positions, or other hidden GNBG instance metadata.

Using such information allows the algorithm to specialize its behavior to known properties of each benchmark instance, which is incompatible with black-box optimization and creates an unfair advantage.

## Affected Submissions

### MCE-SHADE

The submitted algorithm explicitly requires and uses internal GNBG fields including `Lambda`, `Omega`, and `OptimumValue`. It computes quantities such as `lambda_sum`, `lambda_mean`, `omega_sum`, and component-count-derived pressure measures, then uses them to select initialization strategies, crossover behavior, restart logic, seed choices, and route selection.

Evidence observed in `algorithm3.py` includes:

- requiring `Lambda`, `Omega`, and `OptimumValue` as GNBG-compatible attributes;
- passing `GNBG.Lambda` and `GNBG.Omega` into the optimizer;
- computing landscape-specific pressure values from `lambda` and `omega`;
- changing the effective seed based on hidden GNBG parameters;
- using `GNBG.OptimumValue` as a fitness threshold.

Representative code locations:

- `algorithm3.py:1231-1233`
- `algorithm3.py:1311-1337`
- `algorithm3.py:1355`
- `algorithm3.py:357-365`
- `algorithm3.py:1248-1289`

This is not black-box behavior. The optimizer is not merely observing fitness responses; it is using hidden GNBG landscape descriptors to specialize the search strategy.

### ARES-LSHADE

The submitted `lshade.py` stores and uses `problem['lambda_']` and `problem['omega_']`, which are derived from GNBG-internal parameters. The algorithm branches on sums of these arrays to select different initialization and restart behavior.

Evidence observed in `lshade.py` includes:

- storing `self.lambda_` and `self.omega_`;
- selecting crossover behavior based on `np.sum(self.omega_.flatten())`;
- selecting initialization and restart routes based on `np.sum(self.lambda_.flatten())`.

Representative code locations:

- `lshade.py:73-74`
- `lshade.py:170`
- `lshade.py:200`
- `lshade.py:206-222`

These parameters reveal information about the generated benchmark landscape and are not available to a legitimate black-box optimizer. Using them to choose algorithmic behavior violates the black-box requirement.

### LLM-SHADE-MIXED

The submitted `lshade.py` accesses `lambda_`, `omega_`, and `mu_` from the problem object. It computes problem-specific summaries through `_problem_sums()` and uses those values to select optimization routes.

Evidence observed in `lshade.py` includes:

- storing `self.lambda_`, `self.omega_`, and `self.mu_`;
- computing `lambda_sum`, `omega_sum`, and `mu_sum`;
- selecting route tuples based on thresholds over those hidden values;
- using these routes to choose initialization, mutation, crossover, selection, and population-change behavior.

Representative code locations:

- `lshade.py:76-79`
- `lshade.py:207-214`
- `lshade.py:494-516`

This is a direct use of benchmark-internal landscape-generation parameters for algorithm selection and therefore violates the black-box rule.

### MISA-LSRTDE

The submitted `best_program.py` loads GNBG internals from the `.mat` files and uses `CompNum` together with `Dimension` to compute a problem-complexity measure:

```text
complexity = Dimension * sqrt(CompNum)
```

This complexity value is then used to adjust routing, population sizes, migration frequency, and hyperparameters. The code also uses `CompNum` inside adaptive parameter logic.

Evidence observed in `best_program.py` includes:

- loading `CompNum` from the GNBG `.mat` file;
- computing `complexity` from `Dimension` and `CompNum`;
- changing `pb`, `F`, routing, population scaling, and migration settings based on this hidden complexity measure.

Representative code locations:

- `best_program.py:42`
- `best_program.py:182-207`
- `best_program.py:770-778`
- `best_program.py:791-793`

While dimensionality and bounds may be acceptable interface information, `CompNum` is an internal GNBG landscape parameter describing the benchmark instance structure. Using it to tune the algorithm gives privileged information about the problem landscape and is incompatible with black-box optimization.

## Conclusion

The submissions listed above do not treat the GNBG benchmark as a black box. They inspect or receive hidden benchmark-instance parameters and use them to adapt the optimization process. This constitutes a material violation of the competition rules and provides grounds for disqualification.

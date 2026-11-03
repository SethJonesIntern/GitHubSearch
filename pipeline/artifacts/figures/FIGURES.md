# Findings — one question, one figure, one table

Observed population: **644 applications** in which a framework LLM call site was detected. Raw provider-SDK calls are excluded.

Regenerate with `py -3.14 Applications/make_figures.py`.

## F1. Do these applications use an LLM evaluation framework?

**38 of 644 (5.9%) call one. ragas and deepeval account for 37 of them; giskard and phoenix appear in none.**

![F1](figures/F1_eval_adoption.png)

Table: [`F1_eval_adoption.csv`](figures/F1_eval_adoption.csv)

## F2. Do LLM calls set the parameters that control non-determinism?

**23,814 of 24,077 call sites (98.9%) set none of the eight. The most often set is `top_k` (152 call sites, 44 of them passed as a variable); `seed` is set at no call site.**

![F2](figures/F2_determinism_parameters.png)

Table: [`F2_determinism_parameters.csv`](figures/F2_determinism_parameters.csv)

## F3. Which frameworks do these applications actually call?

**langchain leads at 60% of 644 applications. Measured from detected call sites, not from the search token, so a framework is credited only where it is actually invoked.**

![F3](figures/F3_frameworks_called.png)

Table: [`F3_frameworks_called.csv`](figures/F3_frameworks_called.csv)

## F4. How many of the methods that call an LLM are tested?

**262 of 18,911 LLM methods (1.4%, in 110 of 644 applications) are the focal method of some test — 558 tests in all; 22 methods (0.1%) are the focal method of a test that itself calls the model. The other 98.6% of the methods that call an LLM are targeted by no test.**

![F4](figures/F4_focal_mapping.png)

Table: [`F4_focal_mapping.csv`](figures/F4_focal_mapping.csv)

## F5. Does focal mapping reach the code that calls the LLM?

**pyMethods2Test resolves a focal method for 14.1% of tests (171,902 of 1,217,210). Of the 18,911 LLM methods, 1.39% (262, in 110 applications) are what a test targets — an order of magnitude below the tool's own hit rate, so the gap is coverage, not only tooling.**

![F5](figures/F5_mapping_rates.png)

Table: [`F5_mapping_rates.csv`](figures/F5_mapping_rates.csv)

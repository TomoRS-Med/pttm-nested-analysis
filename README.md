# PTTM outcome analysis and discriminant plot

Code-only reproduction of the nested ridge-logistic analysis and the fixed-feature score plot shown at the 2026 presentation. The nested fitting, feature selection, and exact label-permutation algorithm are ported to Python and NumPy. No C++ compiler is needed. Input paths, case labels and index-case measurements are not hard-coded.

## Run locally

```sh
python -m pip install -r requirements.txt
python run_analysis.py /private/path/cohort.csv
python plot_scores.py /private/path/cohort.csv --output /private/path/figure.png
# Optional exact permutation: all 1,716 allocations with complete re-selection.
# This takes substantially longer than the observed analysis.
OPENBLAS_NUM_THREADS=1 python run_analysis.py /private/path/cohort.csv --mode nested-permutation --workers 4
```

The 13-row input is already curated for the original analysis, in its original row order. It has an explicit binary `death` column (0 for the analysis survival label, 1 for the analysis death label), plus the 14 columns in `schema.csv`. Preserve those definitions; a later or competing-cause death is not automatically interchangeable with the outcome label. Use blank fields for missing values and raw values in the header units. For display only, an optional `case_label` column can be supplied. Neither the original cohort CSV nor a clinical figure is included.

The figure optionally accepts `--index /private/path/index.csv`. This is a separate, local, one-row CSV with the same feature columns and no outcome. It adds an open diamond only when supplied, and does not change training, feature selection, reported accuracy or permutation. Do not commit input data, index calculations or generated outputs.

## How to read the analyses

- **Nested**: hold out one report per outcome externally. Search all nonempty subsets of 14 features on the remaining reports using inner leave-pair-out; break ties by number of inner pairs both correct, then smaller subset size, then original feature bit-mask order. Refit only on the outer training rows.
- **Fixed plot**: independently fits the most frequently co-selected six variables (respiratory rate, heart rate, mPAP, platelet count, room-air PaO₂ and D-dimer). The plotted margin is the held-out model score minus its own threshold, not an absolute probability. Points show mean; bars show ±1 sample standard deviation across applicable splits.
- Transform LDH, platelets, BNP, NT-proBNP and D-dimer using natural log. Keep features with at least three observed training values and non-negligible training SD; scale by the observed training population SD. Impute missing standardized entries to zero. Fit ridge logistic regression with C = 0.25; choose a threshold maximizing training sensitivity plus specificity, with ties closest to zero.
- This is exploratory internal validation on case reports. Repeated classifications are not independent people. The fixed figure is post hoc and is not the nested performance estimate. This is not a clinical decision tool.

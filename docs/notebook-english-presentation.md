# English notebook presentation

The active notebooks 01–12 and the two auxiliary viewers use English explanations and rendered labels. Informal references to instructor instructions have been replaced with project objectives, methodological explanations and references to the starting implementations.

This is a presentation revision. Dataset selection, splits, experiment configurations, model implementations and numerical results are unchanged. Existing execution counts are retained; the notebooks were not re-executed for this revision. Notebooks 10–12 remain explicitly marked as plans.

Figures in 01–04 and 07 were redrawn from saved manifests, histories, predictions, weights and existing plotted activation frequencies. No models were fitted, no forward passes were performed and neither CLIP nor feature extraction was run. Existing English figures in 05–06 and 08–09 were retained. ETSIT blue/orange, table formatting and numerical precision were preserved.

`src/visualization/notebook_english.py` translates rendered labels without renaming dataframe columns, changing stored artifacts or altering experiment APIs. The original internal keys remain compatible with saved results. The historical auxiliary viewer reads immutable copies of its original 25-class figures, distinct from the current 23-class results.

Validation checked notebook schemas and code syntax, unchanged experimental statements, execution counts, all numeric HTML table cells and embedded photographs. The presentation hooks were checked independently. Saved notebook outputs contain no errors. No full notebook or training execution was needed.

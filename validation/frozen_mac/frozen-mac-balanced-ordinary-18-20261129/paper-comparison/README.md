# Ordinary inference and the published Titans curve

Our balanced frozen-Qwen MAC run scores 100%, 88.9%, 66.7%, 77.8% and 50% on
the same 18 QA1 stories at 0K, 2K, 4K, 16K and 64K. The plotted counts come from
`../result.json` and agree with `../independent-prediction-audit.json`.

The published fine-tuned Titans MAC curve is approximately 99% at 2K, 4K and
16K, and 97% at 64K. These are rounded readings from Figure 9b on page 36 of
the [NeurIPS 2025 paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=36).
They are not raw results supplied by the authors. `paper-reference.json`
records the source PDF hash, embedded figure and pixel calibration. The paper
has no 0K point in this figure, so none is inferred.

The reported curve is substantially above our measured scores. At 64K the
descriptive difference is about 47 percentage points. This comparison does not
isolate the cause: our model is a frozen Qwen2.5-1.5B-Instruct retrofit with a
trained MAC module, and our test contains only 18 QA1 story groups. The paper
fine-tunes Titans MAC and says it follows the original BABILong setup. Its
Figure 9b does not supply a matching 18-story QA1 evaluation or identify its
per-point denominator and task breakdown. We therefore cannot treat the lines
as a controlled reproduction or attribute their difference to one architecture
component. Our whole-answer scoring also has not been established as equivalent
to the paper's scoring.

The error bars are pointwise 95% Wilson binomial intervals for our results.
They illustrate the small denominator; they do not establish that these selected
stories represent the full benchmark. The same groups recur across lengths, so
the five points are paired rather than five independent datasets. No uncertainty
interval is supplied for the paper curve. The x-axis uses categorical context
labels, not proportional distance.

The graph is saved as PNG and SVG, and `comparison.csv` contains the plotted
values. Reproduce it with a Python environment containing Matplotlib:

```sh
python plot.py
```

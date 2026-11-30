"""Plot measured ordinary inference and approximate published MAC reference values."""

import csv
import json
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute a pointwise binomial Wilson interval on a percentage scale.

    Args:
        correct: Number of fully correct answers, from zero through total.
        total: Positive denominator at one context length.
        z: Normal critical value; the default gives a 95% interval.

    Returns:
        Lower and upper percentage bounds. These illustrate small-sample
        uncertainty and do not establish representativeness of this QA1 subset.
    """
    if not 0 <= correct <= total or total <= 0:
        raise ValueError('Expected a positive denominator and valid correct count')
    proportion = correct/total
    denominator = 1+z*z/total
    center = (proportion+z*z/(2*total))/denominator
    radius = z*sqrt(proportion*(1-proportion)/total+z*z/(4*total*total))/denominator
    return max(0., 100*(center-radius)), min(100., 100*(center+radius))


def main() -> None:
    """Read audited scores, render the comparison, and save its numeric source table.

    One invocation loads the completed run and its independent audit, requires
    agreement on every count, and reads the separately documented paper values.
    It writes PNG and SVG plots plus a CSV beside this script. Context labels
    occupy categorical positions; the paper has no inferred 0K point. Its curve
    is explicitly a reference from a different experimental setup.
    """
    root = Path(__file__).resolve().parent
    report = json.loads((root.parent/'result.json').read_text())
    audit = json.loads((root.parent/'independent-prediction-audit.json').read_text())
    reference = json.loads((root/'paper-reference.json').read_text())
    if report['ordinary'] != audit['ordinary']:
        raise ValueError('Report counts disagree with the independent audit')
    lengths = ['0k', '2k', '4k', '16k', '64k']
    counts = [report['ordinary'][length] for length in lengths]
    if any(item['n'] != 18 for item in counts):
        raise ValueError('Expected the fixed 18-story denominator at every length')
    accuracy = [100*item['correct']/item['n'] for item in counts]
    intervals = [wilson_interval(item['correct'], item['n']) for item in counts]
    lower = [value-bounds[0] for value, bounds in zip(accuracy, intervals, strict=True)]
    upper = [bounds[1]-value for value, bounds in zip(accuracy, intervals, strict=True)]
    paper = [reference['approximate_accuracy_percent'][length] for length in lengths[1:]]

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none'})
    fig, axis = plt.subplots(figsize=(11.5, 7.2), dpi=180)
    fig.subplots_adjust(left=.085, right=.96, bottom=.28, top=.80)
    fig.text(.085, .946, 'Ordinary inference vs. the Titans paper', fontsize=21, weight='bold', color='#182536')
    fig.text(.085, .901, 'Our run: frozen Qwen + MAC, the same 18 QA1 stories at every length',
             fontsize=12, color='#4b5b6b')
    fig.text(.085, .859, 'Paper curve is a reference: different model, training and evaluation set',
             fontsize=11, color='#9b4d11')
    blue, orange = '#2364c6', '#c46b20'
    axis.set_axisbelow(True)
    axis.grid(axis='y', color='#dfe5eb', linewidth=.8)
    axis.spines['left'].set_color('#9ba7b4')
    axis.spines['bottom'].set_color('#9ba7b4')
    axis.errorbar(range(5), accuracy, yerr=[lower, upper], fmt='none',
                  ecolor='#9dbce8', elinewidth=2.3, capsize=5, capthick=1.5, zorder=2)
    axis.plot(range(5), accuracy, color=blue, linewidth=2.5, marker='o', markersize=8, zorder=3)
    axis.plot(range(1, 5), paper, color=orange, linewidth=2, linestyle='--',
              marker='s', markersize=6, zorder=3)
    for index, (value, count) in enumerate(zip(accuracy, counts, strict=True)):
        offset = (0, -35) if index == 1 else (0, 11)
        axis.annotate(f"{value:.1f}%\n{count['correct']}/18", (index, value),
                      xytext=offset, textcoords='offset points', ha='center',
                      color=blue, fontsize=11, weight='bold', linespacing=1.4,
                      bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .87, 'pad': 1})
    for index, value in enumerate(paper, start=1):
        axis.annotate(f'~{value}%', (index, value), xytext=(0, 10),
                      textcoords='offset points', ha='center', color=orange, fontsize=11)
    axis.set_ylim(0, 112)
    axis.set_xlim(-.35, 4.35)
    axis.set_yticks(range(0, 101, 20))
    axis.set_ylabel('Answer accuracy (%)', labelpad=10)
    axis.set_xticks(range(5), ['0K\nshort stories', '2K', '4K', '16K', '64K'])
    axis.set_xlabel('BABILong context label (categorical spacing)', labelpad=12)
    axis.legend(handles=[
        Line2D([0], [0], color=blue, marker='o', linewidth=2.5, label='Our measured ordinary inference'),
        Line2D([0], [0], color=orange, marker='s', linestyle='--', linewidth=2,
               label='Paper: Titans MAC, fine-tuned (approx.)')],
        loc='lower left', frameon=True, framealpha=1, edgecolor='#e3e8ef', fontsize=10)
    fig.text(.085, .123, 'Error bars: pointwise 95% Wilson intervals for our 18 answers; no paper uncertainty is supplied.',
             fontsize=9.5, color='#526171')
    fig.text(.085, .085, 'Paper values read approximately from Figure 9b, Titans, NeurIPS 2025, p. 36. No paper 0K value is inferred.',
             fontsize=9.5, color='#526171')
    fig.text(.085, .047, 'Our scores use whole-answer matching with memory reads/writes enabled and running context preserved.',
             fontsize=9.5, color='#526171')
    fig.savefig(root/'ordinary-vs-titans-paper.png', facecolor='white')
    fig.savefig(root/'ordinary-vs-titans-paper.svg', facecolor='white')
    plt.close(fig)

    with (root/'comparison.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['context_label', 'our_correct', 'our_n', 'our_accuracy_percent',
                         'our_wilson95_lower', 'our_wilson95_upper', 'paper_mac_ft_approx_percent'])
        for index, length in enumerate(lengths):
            writer.writerow([length, counts[index]['correct'], 18, accuracy[index],
                             *intervals[index], reference['approximate_accuracy_percent'].get(length, '')])
    print(root/'ordinary-vs-titans-paper.png')


if __name__ == '__main__':
    main()

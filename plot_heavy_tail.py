#!/usr/bin/env python3
"""Draw the supplementary weight-distribution comparison from released CSVs."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

import main as baseline


def make_pilot_plots(folder):
    folder = Path(folder)
    summary = pd.read_csv(folder/'summary_results.csv')
    config = json.loads((folder/'config.json').read_text())
    titles = ['Uniform(0, 1)', r'Pareto ($\alpha=1.5$)', r'Pareto ($\alpha=2.5$)']
    models = config['models']
    distributions = config['distributions']
    styles = {'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'DejaVu Sans'],
              'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
              'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
              'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'ps.fonttype': 42,
              'svg.fonttype': 'none', 'axes.spines.top': False,
              'axes.spines.right': False, 'axes.linewidth': .7,
              'xtick.major.width': .7, 'ytick.major.width': .7}
    with plt.rc_context(styles):
        fig, axes = plt.subplots(len(models), len(distributions), figsize=(7, 4.4),
                                 sharex=True, sharey='row', squeeze=False)
        handles = {}
        for row, model in enumerate(models):
            for col, distribution in enumerate(distributions):
                ax = axes[row, col]
                data = summary[(summary.model == model) & (summary.distribution == distribution)]
                if data.empty:
                    raise ValueError(f'Missing results: {model}/{distribution}')
                for algorithm in baseline.ordered_algorithms(data, model):
                    values = data[data.algorithm == algorithm].sort_values('replacement_rate')
                    x, y, sd = (values[name].to_numpy(float)
                                for name in ('replacement_rate', 'mean', 'std'))
                    lam = baseline.algorithm_lambda(algorithm)
                    line, = ax.plot(x, y, color=baseline.curve_color(algorithm, lam),
                                    linestyle=baseline.algorithm_line_style(algorithm),
                                    linewidth=1.0)
                    ax.fill_between(x, y-sd, y+sd, color=baseline.band_color(algorithm, lam),
                                    alpha=.10, linewidth=0)
                    handles.setdefault(algorithm, line)
                panel = chr(ord('a') + row*len(distributions)+col)
                ax.set_title(f'({panel}) {titles[col]}', loc='left', pad=6)
                ax.set_xlim(0, 1)
                ax.set_xticks([0, .25, .5, .75, 1])
                ax.xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
                ax.grid(axis='y', alpha=.2, linewidth=.5)
                ax.set_axisbelow(True)
                if col == 0:
                    model_name = 'Bipartite' if model == 'bipartite' else 'General'
                    ax.set_ylabel(model_name+'\nMean $\\log_{10}(\\mathrm{ALG}/\\mathrm{OPT})$')
                if row == len(models)-1:
                    ax.set_xlabel(r'Replacement rate $\eta$')
        labels = []
        for algorithm in handles:
            if algorithm.startswith('LA('):
                labels.append(r'LA-B / LA-G ($\lambda='+f'{baseline.algorithm_lambda(algorithm):g}'+r'$)')
            elif algorithm.startswith('PDLA('):
                labels.append(r'PDLA ($\lambda='+f'{baseline.algorithm_lambda(algorithm):g}'+r'$)')
            else:
                labels.append(algorithm)
        fig.legend(list(handles.values()), labels, loc='upper center', bbox_to_anchor=(.52, .995),
                   ncol=3, frameon=False, handlelength=3.3, columnspacing=1.4)
        fig.subplots_adjust(left=.10, right=.985, bottom=.09, top=.79, hspace=.38, wspace=.10)
        for extension in ('pdf', 'svg', 'png'):
            fig.savefig(folder/f'heavy_tail.{extension}', dpi=400, facecolor='white')
        plt.close(fig)
    metadata = {'source_csv_sha256': hashlib.sha256((folder/'summary_results.csv').read_bytes()).hexdigest(),
                'plot_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'configuration_sha256': config['config_sha256'],
                'statistic': 'Mean log10(ALG/OPT)', 'uncertainty': 'One sample standard deviation',
                'trial_count': config['trials'], 'figure_inches': [7, 4.4],
                'note': 'Bands are untruncated standard-deviation summaries, not confidence intervals.'}
    (folder/'figure_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')


def make_plots(folder):
    """Use the original experiment's plotting function for every distribution."""
    folder = Path(folder)
    config = json.loads((folder/'config.json').read_text())
    if config.get('protocol') != 'published-uniform-paired-weights-v2':
        return make_pilot_plots(folder)
    outputs = {}
    original_save = baseline.save_figure
    current = {}
    def save_with_metadata(figure, output, stem, bbox_inches=None):
        current[stem] = {'x_limits':[list(axis.get_xlim()) for axis in figure.axes],
                         'y_limits':[list(axis.get_ylim()) for axis in figure.axes],
                         'axis_label':[text.get_text() for text in figure.findobj(match=baseline.Text)
                                       if text.get_text() == 'LACR'],
                         'font_family':list(plt.rcParams['font.family']),
                         'math_fontset':plt.rcParams['mathtext.fontset'],
                         'panels':[{'title':axis.get_title(),
                             'title_fontsize':axis.title.get_fontsize(),
                             'tick_fontsizes':sorted(set(text.get_fontsize() for text in
                                 axis.get_xticklabels()+axis.get_yticklabels())),
                             'spines':{name:{'visible':spine.get_visible(),'linewidth':spine.get_linewidth()}
                                       for name,spine in axis.spines.items()},
                             'curves':[{'method':line.get_label(),'color':line.get_color(),
                                        'linewidth':line.get_linewidth(),'linestyle':line.get_linestyle()}
                                       for line in axis.lines]} for axis in figure.axes]}
        return original_save(figure, output, stem, bbox_inches)
    baseline.save_figure = save_with_metadata
    try:
        for distribution in config['distributions']:
            current = {}
            path = folder/distribution
            summary = pd.read_csv(path/'summary_results.csv')
            baseline.plots(summary, path)
            outputs[distribution] = {'summary_sha256':hashlib.sha256((path/'summary_results.csv').read_bytes()).hexdigest(),
                                     'figures':current}
    finally:
        baseline.save_figure = original_save
    (folder/'figure_metadata.json').write_text(json.dumps({
        'plotting_function':'main.plots; identical to the original uniform-weight figures',
        'plot_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'baseline_code_sha256':hashlib.sha256(Path(baseline.__file__).read_bytes()).hexdigest(),
        'statistic':'Mean log10(ALG/OPT)',
        'uncertainty':'One sample standard deviation, with the displayed lower band truncated at zero as in the original figures',
        'outputs':outputs},indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=Path('results/heavy_tail_parallel'))
    make_plots(parser.parse_args().out_dir)

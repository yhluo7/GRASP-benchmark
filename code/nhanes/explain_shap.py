

def main():
    import os
    from pathlib import Path
    import json


    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'clinical'))

    from clinical_config import ROOT, load_config, resolve
    import argparse
    shap_parser = argparse.ArgumentParser(description='Explain the fixed all-training-feature XGBoost teacher.')
    shap_parser.add_argument('--config')
    shap_parser.add_argument('--teacher-jobs', type=int)
    shap_parser.add_argument('--teacher-seed', type=int)
    shap_parser.add_argument('--check-only', action='store_true')
    shap_args = shap_parser.parse_args()
    clinical_config = load_config(shap_args.config)

    if shap_args.teacher_jobs is not None and shap_args.teacher_jobs < 1:
        shap_parser.error('--teacher-jobs must be a positive integer')
    if shap_args.teacher_seed is not None and (not 0 <= shap_args.teacher_seed < 2 ** 32):
        shap_parser.error('--teacher-seed must be a valid nonnegative random seed')

    import random
    import numpy as np
    import pandas as pd
    from xgboost import XGBClassifier
    import shap






















    input_folder = resolve(clinical_config, 'nhanes')
    folder = str(resolve(clinical_config, 'shap_output'))
    dictionary = resolve(clinical_config, 'visual_dictionary')
    if input_folder == Path(folder) or input_folder in Path(folder).parents or Path(folder) in input_folder.parents:
        raise ValueError('Keep SHAP outputs separate from input data')
    X_train_raw = pd.read_csv(input_folder / 'X_train_raw5.csv')
    y_train = pd.read_csv(input_folder / 'y_train5.csv').iloc[:, 0]
    feature_list = pd.read_excel(dictionary)
    results_file = ROOT / 'configs/teacher_parameters.json'
    params = json.loads(results_file.read_text(encoding='utf-8'))
    if shap_args.teacher_jobs is not None:
        params['n_jobs'] = shap_args.teacher_jobs
    if shap_args.teacher_seed is not None:
        params['random_state'] = shap_args.teacher_seed
    classifier = XGBClassifier(**params)









    if (X_train_raw.columns.duplicated().any() or len(X_train_raw) != len(y_train)
            or not np.isfinite(X_train_raw.to_numpy(dtype=float)).all() or not y_train.isin([0, 1]).all()):
        raise ValueError('Training features and binary outcomes must be aligned and finite')
    if not {'Feature', 'Display_Name'} <= set(feature_list.columns):
        raise ValueError('The display dictionary needs Feature and Display_Name columns')
    if shap_args.check_only:
        print(f'SHAP inputs checked: {len(X_train_raw)} participants, {X_train_raw.shape[1]} columns')
        return
    if Path(folder).exists() and any(Path(folder).iterdir()):
        raise FileExistsError('Choose an unused SHAP output directory: ' + folder)
    os.makedirs(os.path.join(folder, 'figure'), exist_ok=True)
    classifier.fit(X_train_raw, y_train)

    if len(X_train_raw) >= 10000:
        back_data = pd.DataFrame(X_train_raw).sample(n=10000, random_state=428)
    else:
        back_data = pd.DataFrame(X_train_raw)



    if len(X_train_raw) >= 5000:
        fore_data = pd.DataFrame(X_train_raw).sample(n=5000, random_state=528)
        fore_data_label = pd.DataFrame(y_train).loc[fore_data.index]
    else:


        fore_data = pd.DataFrame(X_train_raw)
        fore_data_label = pd.DataFrame(y_train)
    np.random.seed(42)
    random.seed(42)
    explainer = shap.TreeExplainer(classifier, data=back_data)

    shap_df = explainer.shap_values(fore_data, check_additivity=False)
    if np.asarray(shap_df).shape != fore_data.shape or not np.isfinite(shap_df).all():
        raise ValueError('SHAP values must be finite and match the explanation matrix shape')
    if not fore_data.index.equals(fore_data_label.index) or not fore_data.columns.equals(back_data.columns):
        raise ValueError('SHAP explanation rows, labels or background columns do not align')
    importance_df_raw = pd.DataFrame(shap_df, columns=back_data.columns, index=fore_data.index)
    importance_df_abs = importance_df_raw.abs()
    mean_values = importance_df_abs.mean()
    mean_values.index = mean_values.index.str.split('__').str[-1]
    mean_values = pd.DataFrame(mean_values)
    mean_values.to_csv(folder + '/feature_shap_result.csv')
    fore_data_shap = fore_data.copy()
    fore_data_shap.columns = [col.split('__')[-1] for col in fore_data_shap.columns]


    feature_to_display_name = dict(zip(feature_list['Feature'], feature_list['Display_Name']))
    feature_to_display_name.update({v['nhanes_raw']: v['display_name'] for n,
        v in clinical_config['variables'].items() if n in clinical_config['predictors']})






    col_dict = {name: feature_to_display_name.get(name, name) for name in fore_data_shap.columns}
    fore_data_shap = fore_data_shap.rename(columns=col_dict)
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from matplotlib import font_manager
    FONT_FAMILY = 'Times New Roman'
    font_manager.findfont(font_manager.FontProperties(family=FONT_FAMILY), fallback_to_default=False)
    fontsize = 11
    FIGURE_WIDTH_MM = 180
    mpl.rcParams.update({'font.family': FONT_FAMILY, 'font.size': fontsize, 'pdf.fonttype': 42})

    def save_shap_figure(fig, base, dpi):
        from matplotlib.text import Text
        for artist in fig.findobj(Text):
            artist.set_fontfamily(FONT_FAMILY)
            artist.set_fontsize(fontsize)
        fig.canvas.draw()
        for extension in ['png', 'pdf']:
            fig.savefig(os.path.join(folder, 'figure', base + '.' + extension),
                format=extension,
                dpi=dpi,
                bbox_inches=None)
    fig, ax1 = plt.subplots(figsize=(FIGURE_WIDTH_MM / 25.4, 110 / 25.4), dpi=150)
    shap.summary_plot(shap_df, fore_data_shap, feature_names=fore_data_shap.columns, show=False, plot_size=None)
    ax1 = plt.gca()
    colorbar_ax = next((axis for axis in fig.axes if axis is not ax1))
    ax2 = ax1.twiny()
    shap.summary_plot(shap_df,
        fore_data_shap,
        feature_names=fore_data_shap.columns,
        plot_type='bar',
        show=False,
        plot_size=None)
    for axis in [ax1, ax2]:
        axis.set_position([0.425, 0.065, 0.48, 0.775])
        axis.set_ylim(-0.5, min(20, shap_df.shape[1]) - 0.5)
        axis.tick_params(axis='both', labelsize=fontsize, pad=1)
    colorbar_ax.set_position([0.925, 0.065, 0.012, 0.775])
    colorbar_ax.tick_params(labelsize=fontsize, pad=1)
    ax1.set_xlabel('')
    ax1.set_ylabel('')
    ax1.set_title('')
    ax2.set_xlabel('mean(|SHAP value|)\n(average impact on model output magnitude)', labelpad=5)
    ax2.xaxis.label.set_linespacing(1.35)
    ax2.xaxis.set_label_position('top')
    ax2.xaxis.tick_top()
    ax2.axhline(y=9, color='gray', linestyle='-', linewidth=1)
    for bar in ax2.patches:
        bar.set_alpha(0.2)
    save_shap_figure(fig, 'fig_pubu', 600)
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    else:
        plt.close()

    def process_column_names(df):
        new_columns = []
        for col in df.columns:
            if col.count('_') == 2:
                new_col = col.split('__', 1)[1]
            elif col.count('_') == 3:
                parts = col.split('__')
                new_col = parts[1].split('_')[0]
            else:
                new_col = col
            new_columns.append(new_col)
        df.columns = new_columns
        return df
    importance_df = process_column_names(importance_df_raw)
    fore_data_df = process_column_names(fore_data)

    def cut_review_row(name, variable, values, crossings, outcomes=None, diagnostics=None):
        summary = values.describe(percentiles=[0.25, 0.5, 0.75])
        roots, candidates = ([], [])
        notes = list(diagnostics or [])
        if outcomes is not None and (len(values) != len(outcomes) or not values.index.equals(outcomes.index)):
            raise ValueError('Cutpoint count rows do not align with outcomes')
        for crossing in crossings:
            root = float(crossing)
            left = values <= root
            right = values > root
            valid = bool(left.any() and right.any())
            candidate = dict(value=root,
                status='candidate' if valid else 'invalid_empty_group',
                left_n=int(left.sum()),
                right_n=int(right.sum()),
                left_events=None if outcomes is None else int(outcomes[left].sum()),
                right_events=None if outcomes is None else int(outcomes[right].sum()))
            candidates.append(candidate)
            if valid:
                roots.append(root)
            else:
                notes.append(dict(reason='empty_group', value=root))
        if len(roots) == 1:
            next((c for c in candidates if c['status'] == 'candidate'))['status'] = 'suggested'
        return dict(predictor=name,
            nhanes_raw=variable['nhanes_raw'],
            nhanes_encoded=variable['nhanes_encoded'],
            explained_n=len(values),
            minimum=float(summary['min']),
            q25=float(summary['25%']),
            median=float(summary['50%']),
            q75=float(summary['75%']),
            maximum=float(summary['max']),
            mean=float(summary['mean']),
            sd=float(summary['std']),
            lowess_zero_crossings=json.dumps(roots),
            n_zero_crossings=len(roots),
            zero_crossing_status='no_zero' if not roots else 'single_zero' if len(roots) == 1 else 'multiple_zeros',
            reference_cuts=json.dumps(variable['cuts'][1:-1]),
            explain_split='train',
            candidate_details=json.dumps(candidates, ensure_ascii=False),
            zero_crossing_notes=json.dumps(notes, ensure_ascii=False))
    cut_review_rows = []
    lowess_curve_rows = []
    Important_feature_df = pd.DataFrame([clinical_config['variables'][n]['nhanes_raw'] for n in clinical_config['predictors'] if clinical_config['variables'][n]['type'] == 'continuous'],
        columns=['feature'])
    if not Important_feature_df.empty:
        columns_to_select = Important_feature_df['feature'].tolist()
        main_effects_df = importance_df[columns_to_select]
        fore_data_rename = fore_data_df[columns_to_select]
        display_col = []
        feature_to_display_name = dict(zip(feature_list['Feature'], feature_list['Display_Name']))
        feature_to_display_name.update({v['nhanes_raw']: v['display_name'] for n,
            v in clinical_config['variables'].items() if n in clinical_config['predictors']})
        for col in main_effects_df.columns:
            if col in feature_to_display_name:
                display_col.append(feature_to_display_name[col])
            else:
                display_col.append(col)
        col_dict = dict(zip(main_effects_df.columns, display_col))
        main_effects_df = main_effects_df.rename(columns=col_dict)
        col_dict = dict(zip(fore_data_rename.columns, display_col))
        fore_data_rename = fore_data_rename.rename(columns=col_dict)
        main_effects_df
        import numpy as np
        import matplotlib.pyplot as plt
        import seaborn as sns
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        from matplotlib.ticker import MaxNLocator
        features = sorted(main_effects_df.columns, key=lambda name: name.lower())
        num_cols = min(4, len(features))
        num_rows = (len(features) + num_cols - 1) // num_cols
        fig = plt.figure(figsize=(FIGURE_WIDTH_MM / 25.4, 46 * num_rows / 25.4), dpi=150)
        grid = fig.add_gridspec(num_rows,
            2 * num_cols,
            left=0.075,
            right=0.985,
            bottom=0.13,
            top=0.9,
            hspace=0.65,
            wspace=1.6)
        axes = []
        for index in range(len(features)):
            row, column = divmod(index, num_cols)
            count = min(num_cols, len(features) - row * num_cols)
            offset = num_cols - count
            axes.append(fig.add_subplot(grid[row, offset + 2 * column:offset + 2 * column + 2]))

        def find_zero_crossings(x_fit, y_fit, return_diagnostics=False):
            x_fit, y_fit = (np.asarray(x_fit, dtype=float), np.asarray(y_fit, dtype=float))
            if (
                (x_fit.ndim != 1)
                or (y_fit.ndim != 1)
                or (len(x_fit) != len(y_fit))
                or (not np.isfinite(x_fit).all())
                or (not np.isfinite(y_fit).all())
                or (np.any(np.diff(x_fit) < 0))
            ):
                raise ValueError('LOWESS curve must be finite and sorted before interpolation')
            xs, starts, counts = np.unique(x_fit, return_index=True, return_counts=True)
            ys = np.full(len(xs), np.nan)
            notes, crossings = ([], [])
            for i, (start, count) in enumerate(zip(starts, counts)):
                group = y_fit[start:start + count]
                if np.all(group == group[0]):
                    ys[i] = group[0]
                else:
                    notes.append(dict(reason='conflicting_duplicate_x', x=float(xs[i]), y_values=group.tolist()))
            zero = ys == 0
            platform = np.zeros(len(xs), dtype=bool)
            for i in range(1, len(xs)):
                if zero[i - 1] and zero[i]:
                    platform[i - 1:i + 1] = True
                    notes.append(dict(reason='zero_plateau', lower=float(xs[i - 1]), upper=float(xs[i])))
            crossings.extend(xs[zero & ~platform].tolist())
            for i in range(1, len(xs)):
                y0, y1 = (ys[i - 1], ys[i])
                if np.isfinite([y0, y1]).all() and y0 != 0 and (y1 != 0) and (np.signbit(y0) != np.signbit(y1)):
                    root = xs[i - 1] - y0 * (xs[i] - xs[i - 1]) / (y1 - y0)
                    crossings.append(float(root))
            roots = np.unique(crossings)
            return (roots, notes) if return_diagnostics else roots
        for i, feature in enumerate(features):
            ax_main = axes[i]
            divider = make_axes_locatable(ax_main)
            ax_hist = divider.append_axes('bottom', size='25%', pad=0.08, sharex=ax_main)
            sns.regplot(x=fore_data_rename[feature],
                y=main_effects_df[feature],
                scatter=True,
                scatter_kws={'s': 8, 'alpha': 0.5, 'color': 'skyblue'},
                line_kws={'color': 'crimson', 'linewidth': 1.5},
                lowess=True,
                ax=ax_main)
            line = ax_main.lines[-1]
            x_fit, y_fit = (line.get_xdata(), line.get_ydata())
            x_intercepts, diagnostics = find_zero_crossings(x_fit, y_fit, return_diagnostics=True)
            name = next((n for n in clinical_config['predictors'] if clinical_config['variables'][n]['type'] == 'continuous' and clinical_config['variables'][n]['display_name'] == feature))
            review_row = cut_review_row(name,
                clinical_config['variables'][name],
                fore_data_rename[feature],
                x_intercepts,
                fore_data_label.iloc[:, 0],
                diagnostics)
            cut_review_rows.append(review_row)
            lowess_curve_rows.extend((dict(predictor=name, point_index=k, x=float(x), shap_lowess=float(y)) for k,
                (x, y) in enumerate(zip(x_fit, y_fit))))
            x_intercepts = json.loads(review_row['lowess_zero_crossings'])
            for k, xc in enumerate(x_intercepts):
                ax_main.axvline(x=xc, color='darkgreen', ls='--', lw=1, alpha=0.8)
                ax_main.annotate(f'{xc:.2f}',
                    xy=(xc, 1),
                    xycoords=('data', 'axes fraction'),
                    xytext=(0, 3 + 14 * k),
                    textcoords='offset points',
                    fontsize=fontsize,
                    color='black',
                    ha='center',
                    va='bottom',
                    annotation_clip=False)
            ax_main.axhline(0, color='black', ls=':', lw=1, alpha=0.7)
            ax_main.tick_params(axis='both', labelsize=fontsize, pad=1.5)
            ax_main.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax_main.spines[['top', 'right']].set_visible(False)
            ax_main.set_ylabel('')
            ax_main.tick_params(labelbottom=False)
            ax_main.set_xlabel('')
            sns.histplot(fore_data_rename[feature],
                ax=ax_hist,
                color='skyblue',
                edgecolor='none',
                kde=True,
                line_kws={'color': 'navy', 'linewidth': 1},
                bins=30,
                alpha=0.8)
            ax_hist.tick_params(axis='x', labelsize=8)
            ax_hist.set_yticks([])
            ax_hist.spines[['left', 'top', 'right']].set_visible(False)
            ax_hist.tick_params(axis='x', labelsize=fontsize)
            ax_hist.set_ylabel('')
            ax_hist.set_xlabel(feature, fontsize=fontsize, labelpad=4)
            ax_hist.tick_params(axis='x', pad=1.5)
            ax_hist.xaxis.set_major_locator(MaxNLocator(nbins=3))
        save_shap_figure(fig, 'fig_maineffect', 600)
        if 'agg' not in plt.get_backend().lower():
            plt.show()
        else:
            plt.close()
    Important_cat_feature_df = pd.DataFrame([clinical_config['variables'][n]['nhanes_raw'] for n in clinical_config['predictors'] if clinical_config['variables'][n]['type'] == 'binary'],
        columns=['feature'])
    if not Important_cat_feature_df.empty:
        columns_to_select = Important_cat_feature_df['feature'].tolist()
        main_effects_df = importance_df[columns_to_select]
        xcolumns_to_select = [clinical_config['variables'][n]['nhanes_encoded'] for n in clinical_config['predictors'] if clinical_config['variables'][n]['type'] == 'binary']

        X_test_rename = X_train_raw.loc[fore_data_df.index, xcolumns_to_select]
        display_col = []
        feature_to_display_name = dict(zip(feature_list['Feature'], feature_list['Display_Name']))
        feature_to_display_name.update({v['nhanes_raw']: v['display_name'] for n,
            v in clinical_config['variables'].items() if n in clinical_config['predictors']})
        for col in main_effects_df.columns:
            if col in feature_to_display_name:
                display_col.append(feature_to_display_name[col])
            else:
                display_col.append(col)
        col_dict = dict(zip(main_effects_df.columns, display_col))
        main_effects_df = main_effects_df.rename(columns=col_dict)
        col_dict = dict(zip(X_test_rename.columns, display_col))
        X_test_rename = X_test_rename.rename(columns=col_dict)
        main_effects_df
        fontsize = 11
        plt.rcParams['font.size'] = fontsize
        columns = X_test_rename.columns
        num_cols = min(3, max(1, len(columns)))
        num_rows = max(1, (len(columns) + num_cols - 1) // num_cols)
        fig, axes = plt.subplots(num_rows,
            num_cols,
            figsize=(FIGURE_WIDTH_MM / 25.4, 43 * num_rows / 25.4),
            dpi=150,
            gridspec_kw={'left': 0.11, 'right': 0.985, 'bottom': 0.28, 'top': 0.77, 'wspace': 0.65, 'hspace': 1.0})
        axes = np.atleast_1d(axes).reshape(-1)
        for i, col in enumerate(columns):
            if i >= len(axes):
                break
            x2_categories = X_test_rename[col].reset_index(drop=True)
            shap_x2_values = main_effects_df[col].reset_index(drop=True)
            plot_data = pd.DataFrame({'Category': x2_categories,
                'SHAP Value': shap_x2_values,
                'y': fore_data_label.iloc[:, 0].reset_index(drop=True)})
            variable = next((v for n,
                v in clinical_config['variables'].items() if n in clinical_config['predictors'] and v['type'] == 'binary' and (feature_to_display_name.get(v['nhanes_raw'], v['nhanes_raw']) == col)))
            labels = {int(k): v for k, v in variable['encoded_labels'].items()}
            plot_data['Category'] = plot_data['Category'].map(labels)
            order = list(labels.values())
            plot_data['Color'] = plot_data['y'].map({0: '#FCDABA', 1: '#C39398'})
            sns.boxplot(data=plot_data,
                x='Category',
                y='SHAP Value',
                showfliers=False,
                order=order,
                color='skyblue',
                width=0.6,
                linewidth=1.5,
                boxprops=dict(edgecolor='black'),
                whiskerprops=dict(color='black', linewidth=1.5),
                capprops=dict(color='black', linewidth=1.5),
                medianprops=dict(color='black', linewidth=1.5),
                ax=axes[i])
            for y_value, group_data in plot_data.groupby('y'):
                sns.stripplot(data=group_data,
                    x='Category',
                    y='SHAP Value',
                    color=group_data['Color'].iloc[0],
                    jitter=False,
                    size=4,
                    edgecolor='black',
                    linewidth=0.35,
                    ax=axes[i])
            axes[i].axhline(y=0, color='gray', linestyle='--', linewidth=1)
            axes[i].set_title('', fontsize=fontsize)
            axes[i].set_ylabel('Shapley Value', fontsize=fontsize)
            axes[i].set_xlabel(col, fontsize=fontsize, labelpad=1)
            from matplotlib.ticker import MaxNLocator
            axes[i].yaxis.set_major_locator(MaxNLocator(nbins=3))
            axes[i].tick_params(axis='both', labelsize=fontsize, pad=1.5)
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])
        custom_legend = [plt.Line2D([0], [0], color='#C39398', marker='o', linestyle='', markersize=5, label='Non-survivors'),
            plt.Line2D([0], [0], color='#FCDABA', marker='o', linestyle='', markersize=5, label='Survivors')]
        fig.legend(handles=custom_legend,
            title='',
            loc='upper center',
            bbox_to_anchor=(0.5, 0.995),
            ncol=2,
            borderaxespad=0.1,
            frameon=False)
        save_shap_figure(fig, 'fig_maineffect_cat', 1200)
        if 'agg' not in plt.get_backend().lower():
            plt.show()
        else:
            plt.close()
    review_columns = ['predictor',
        'nhanes_raw',
        'nhanes_encoded',
        'explained_n',
        'minimum',
        'q25',
        'median',
        'q75',
        'maximum',
        'mean',
        'sd',
        'lowess_zero_crossings',
        'n_zero_crossings',
        'zero_crossing_status',
        'reference_cuts',
        'explain_split']
    review_columns += ['candidate_details', 'zero_crossing_notes']
    review = pd.DataFrame(cut_review_rows, columns=review_columns)
    continuous_names = [n for n in clinical_config['predictors'] if clinical_config['variables'][n]['type'] == 'continuous']

    if continuous_names:
        review = review.set_index('predictor').loc[continuous_names].reset_index()
    review.to_csv(os.path.join(folder, 'feature_shap_cut_review.csv'), index=False)
    pd.DataFrame(lowess_curve_rows,
        columns=['predictor', 'point_index', 'x', 'shap_lowess']).to_csv(os.path.join(folder, 'feature_shap_lowess.csv'),
        index=False,
        float_format='%.17g')























if __name__ == '__main__':
    main()

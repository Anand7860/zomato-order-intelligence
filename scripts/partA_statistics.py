"""Part A: reproducible training-set statistics and data quality audit."""
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
from typing import Any
from src.cleaning import parse_timestamps

REPORT = Path('reports/partA_data_audit.md')
SEED = 42
ALPHA = 0.05
CITIES = ['Bengaluru', 'Mumbai', 'Delhi', 'Hyderabad', 'Pune']
WEATHER = ['clear', 'rain', 'heavy_rain']

# Section 1: Markdown helper
def markdown_table(df):
    headers = [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(headers) + ' |',
             '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for row in df.itertuples(index=False, name=None):
        values = [f'{v:.6f}' if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append('| ' + ' | '.join(values) + ' |')
    return '\n'.join(lines) + '\n\n'

# Section 2: Pandas analysis
def pandas_analysis(train):
    restaurants = pd.read_csv('data/restaurants.csv')
    customers = pd.read_csv('data/customers.csv')
    # Preserve order city if reference tables also contain city.
    merged = train.merge(restaurants.drop(columns=['city'], errors='ignore'),
                         on='restaurant_id', how='left', indicator='_merge_restaurant',
                         validate='many_to_one')
    merged = merged.merge(customers.drop(columns=['city'], errors='ignore'),
                          on='customer_id', how='left', indicator='_merge_customer',
                          validate='many_to_one')
    assert merged['_merge_restaurant'].eq('both').all()
    assert merged['_merge_customer'].eq('both').all()
    assert len(merged) == len(train)
    city_weather = merged.groupby(['city', 'weather']).agg(
        mean_delivery_time=('delivery_time_min', 'mean'),
        order_count=('order_id', 'count'), cancellation_rate=('cancelled', 'mean')).reset_index()
    merged['above_60'] = merged['delivery_time_min'].gt(60).astype(int)
    city_late = merged.groupby('city')['above_60'].mean().mul(100).rename('above_60_pct').reset_index()
    print('Both merge assertions passed!')
    print(city_weather.to_string(index=False))
    print(city_late.to_string(index=False))
    report = '\n## 5. Pandas Merging and Aggregation\n\n'
    report += f'Both left joins passed; no unmatched rows. Merged records: {len(merged)}.\n\n'
    report += '### City and weather performance\n\n' + markdown_table(city_weather)
    report += '### Percentage above 60 minutes\n\n' + markdown_table(city_late)
    return merged, city_weather, city_late, report

# Section 3: NumPy vectorisation
def numpy_analysis(merged, city_weather, city_late):
    delivery = merged['delivery_time_min'].to_numpy(dtype=float)
    city = merged['city'].to_numpy()
    weather = merged['weather'].to_numpy()
    city_mask = city[:, None] == np.array(CITIES)[None, :]
    weather_mask = weather[:, None] == np.array(WEATHER)[None, :]
    numpy_late = (city_mask & (delivery > 60)[:, None]).sum(axis=0) / city_mask.sum(axis=0) * 100
    combined = city_mask[:, :, None] & weather_mask[:, None, :]
    counts = combined.sum(axis=0)
    assert (counts > 0).all(), 'Empty city-weather group'
    numpy_matrix = (combined * delivery[:, None, None]).sum(axis=0) / counts
    pandas_late = city_late.set_index('city').reindex(CITIES)['above_60_pct'].to_numpy()
    pandas_matrix = city_weather.pivot(index='city', columns='weather', values='mean_delivery_time').reindex(index=CITIES, columns=WEATHER).to_numpy()
    late_diff = np.max(np.abs(numpy_late - pandas_late))
    matrix_diff = np.max(np.abs(numpy_matrix - pandas_matrix))
    np.testing.assert_allclose(numpy_late, pandas_late, atol=1e-6, rtol=0)
    np.testing.assert_allclose(numpy_matrix, pandas_matrix, atol=1e-6, rtol=0)
    matrix = pd.DataFrame(numpy_matrix, index=pd.Index(CITIES, name='city'), columns=WEATHER).reset_index()
    late = pd.DataFrame({'city': CITIES, 'above_60_pct': numpy_late})
    print(matrix.to_string(index=False))
    print('Maximum differences:', late_diff, matrix_diff)
    print('NumPy and Pandas assertions passed!')
    return ('\n## 6. NumPy Vectorised Analysis\n\n' + markdown_table(late) + markdown_table(matrix)
            + f'Maximum percentage difference: {late_diff:.12e}.\n\nMaximum matrix difference: {matrix_diff:.12e}.\n\nBoth passed tolerance 1e-6; no row loops used.\n')

# Section 4: Exploratory analysis
def exploratory_analysis(train):
    skew = pd.DataFrame([{'Feature': col, 'Original skewness': train[col].skew(),
                          'Log transformed skewness': np.log1p(train[col]).skew()}
                         for col in ['delivery_time_min', 'order_value_inr']])
    excluded = ['order_id', 'customer_id', 'restaurant_id', 'delivery_time_min', 'cancelled', 'refund_issued']
    numeric = train.select_dtypes(include=np.number).drop(columns=excluded, errors='ignore')
    corr = numeric.corrwith(train['delivery_time_min']).dropna()
    top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
    table = top.rename('Pearson correlation').rename_axis('Feature').reset_index()
    print(skew.to_string(index=False))
    print(table.to_string(index=False))
    return ('\n## 7. Exploratory Data Analysis\n\n### Skewness before and after log1p\n\n'
            + markdown_table(skew) + '### Top three Pearson correlations\n\n' + markdown_table(table)
            + 'Ranked by absolute correlation; identifiers and outcome variables excluded. Correlation is not causation. Log transformation is for analysis only.\n')

# Section 5: Data quality
def data_quality_analysis():
    raw = pd.read_csv('data/orders.csv', keep_default_na=False, na_values=['']).drop_duplicates()
    accuracy = raw['items'].le(0) | raw['distance_km'].lt(0)
    completeness = raw[['distance_km', 'prep_time_min', 'rider_load', 'weather']].isna().any(axis=1) | raw['weather'].eq('NA')
    consistency = (~raw['city'].isin(CITIES) | raw['order_ts'].str.contains('/', na=False)
                   | (pd.to_numeric(raw['order_value_inr'], errors='coerce').isna() & raw['order_value_inr'].notna()))
    parsed = parse_timestamps(raw['order_ts'])
    timeliness = ~parsed.between('2026-01-01 00:00', '2026-04-30 23:59') | (parsed > pd.Timestamp.now())
    table = pd.DataFrame([
        ['Accuracy', 'Zero items or negative distance', int(accuracy.sum()), 'Cleaning step 4'],
        ['Completeness', 'Missing cells or weather NA', int(completeness.sum()), 'Step 2 and train-only imputation'],
        ['Consistency', 'City variants, alternate dates or formatted values', int(consistency.sum()), 'Cleaning steps 2 and 3'],
        ['Timeliness', 'Timestamp outside window or future', int(timeliness.sum()), 'Timestamp validation; investigate failures']
    ], columns=['Dimension', 'Defect', 'Affected rows', 'Resolution'])
    print(table.to_string(index=False))
    return '\n## 8. Data Quality Assessment\n\nCounts use deduplicated raw orders, once per row per dimension.\n\n' + markdown_table(table)

# Section 6: Statistical tests
def hypothesis_testing(train):
    report = '\n## 9. Hypothesis Testing\n\nAll tests use imputed training data; alpha = 0.05.\n\n'
    clear = train.loc[train['weather'].eq('clear'), 'delivery_time_min']
    rain = train.loc[train['weather'].eq('rain'), 'delivery_time_min']
    normality = []
    for name, group in [('clear', clear), ('rain', rain)]:
        result: Any = stats.shapiro(group.sample(n=500, random_state=SEED).to_numpy())
        normality.append({'Weather': name, 'Sample size': 500, 'Shapiro W': float(result.statistic),
                          'p-value': float(result.pvalue), 'Decision': 'Reject H0' if float(result.pvalue) < ALPHA else 'Fail to reject H0'})
    normality_table = pd.DataFrame(normality)
    report += '### Test 1A: Shapiro-Wilk\n\nH0: Delivery times are normally distributed. H1: They are not normally distributed.\n\n'
    # Preserve small p-values in scientific notation in the report.
    display_table = normality_table.copy()
    display_table['p-value'] = display_table['p-value'].map(lambda p: f'{p:.6e}')
    report += markdown_table(display_table)
    both_normal = all(row['Decision'] == 'Fail to reject H0' for row in normality)
    if both_normal:
        weather_result: Any = stats.ttest_ind(clear.to_numpy(), rain.to_numpy(), equal_var=False)
        weather_test = 'Welch independent t-test'
        h0, h1 = 'Equal means', 'Different means'
        reason = 'Neither Shapiro-Wilk test rejected normality.'
    else:
        weather_result = stats.mannwhitneyu(clear.to_numpy(), rain.to_numpy(), alternative='two-sided')
        weather_test = 'Mann-Whitney U test'
        h0, h1 = 'Equal distributions', 'Different distributions'
        reason = 'At least one Shapiro-Wilk test rejected normality.'
    weather_stat, weather_p = float(weather_result.statistic), float(weather_result.pvalue)
    report += f'### Test 1B: Weather and delivery time\n\n- Test: {weather_test}\n- H0: {h0}\n- H1: {h1}\n- Statistic: {weather_stat:.6f}\n- p-value: {weather_p:.6e}\n- Alpha: {ALPHA}\n- Selection: {reason}\n- Clear mean: {clear.mean():.4f}\n- Rain mean: {rain.mean():.4f}\n'
    report += ('- Reject H0: Consider weather in ETA planning.\n' if weather_p < ALPHA else '- Fail to reject H0: Insufficient evidence for a weather-specific intervention from this test alone.\n')
    groups = [train.loc[train['city'].eq(city), 'delivery_time_min'].to_numpy() for city in CITIES]
    if both_normal:
        city_result: Any = stats.f_oneway(*groups)
        city_test = 'One-way ANOVA'
        h0, h1 = 'All city means equal', 'At least one city mean differs'
        reason = 'Prior normality checks did not reject normality; city-level normality and equal variances remain assumptions.'
    else:
        city_result = stats.kruskal(*groups)
        city_test = 'Kruskal-Wallis'
        h0, h1 = 'All city distributions equal', 'At least one city distribution differs'
        reason = 'Prior normality checks argue against the parametric approach.'
    city_stat, city_p = float(city_result.statistic), float(city_result.pvalue)
    report += f'\n### Test 2: City and delivery time\n\n- Test: {city_test}\n- H0: {h0}\n- H1: {h1}\n- Statistic: {city_stat:.6f}\n- p-value: {city_p:.6e}\n- Alpha: {ALPHA}\n- Selection: {reason}\n'
    report += ('- Reject H0: Investigate city-specific operational performance.\n' if city_p < ALPHA else '- Fail to reject H0: Insufficient evidence of city differences.\n')
    observed = pd.crosstab(train['payment_mode'], train['cancelled'])
    chi_result: Any = stats.chi2_contingency(observed.to_numpy())
    chi2, chi_p, dof = float(chi_result.statistic), float(chi_result.pvalue), int(chi_result.dof)
    expected = np.asarray(chi_result.expected_freq, dtype=float)
    expected_table = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
    report += f'\n### Test 3: Chi-square independence\n\n- H0: Payment mode and cancellation are independent.\n- H1: They are associated.\n- Statistic: {chi2:.6f}\n- p-value: {chi_p:.6e}\n- Degrees of freedom: {dof}\n- Alpha: {ALPHA}\n\n'
    report += '#### Observed frequencies\n\n' + markdown_table(observed.reset_index())
    report += '#### Expected frequencies\n\n' + markdown_table(expected_table.reset_index())
    report += f'Minimum expected frequency: {expected.min():.4f}.\n\n'
    report += ('Reject H0: Investigate payment-specific cancellation patterns.\n' if chi_p < ALPHA else 'Fail to reject H0: No payment-specific intervention justified by this test alone.\n')
    report += '\nAssociation does not establish causation.\n'
    delivery = train['delivery_time_min']
    n = len(delivery)
    mean, std = float(delivery.mean()), float(delivery.std(ddof=1))
    se = std / np.sqrt(n)
    lower, upper = mean - 1.96 * se, mean + 1.96 * se
    report += '\n### Test 4: 95% confidence interval\n\n'
    report += markdown_table(pd.DataFrame([{'Sample size': n, 'Mean': mean, 'SD': std, 'SE': se, 'Lower 95%': lower, 'Upper 95%': upper}]))
    report += 'Formula: sample mean +/- 1.96 * SE. In repeated sampling, approximately 95% of intervals constructed this way would contain the true population mean. No hypothesis or p-value is required for this interval.\n'
    report += '\n### Type I and Type II errors\n\n- Type I: Concluding clear and rainy delivery times differ when H0 is true.\n- Type II: Failing to detect a real difference.\n'
    print(display_table.to_string(index=False))
    print(f'{weather_test}: statistic={weather_stat:.6f}, p={weather_p:.6e}')
    print(f'{city_test}: statistic={city_stat:.6f}, p={city_p:.6e}')
    print(f'Chi-square: statistic={chi2:.6f}, p={chi_p:.6e}')
    print(observed, expected_table, sep='\n')
    print(f'95% confidence interval: ({lower:.4f}, {upper:.4f})')
    print('All statistical tests completed successfully!')
    return report

# Section 7: Main execution
def main():
    train = pd.read_csv('data/train_imputed.csv')
    assert train.isna().sum().sum() == 0
    print('Training records:', len(train))
    merged, city_weather, city_late, pandas_report = pandas_analysis(train)
    numpy_report = numpy_analysis(merged, city_weather, city_late)
    eda_report = exploratory_analysis(train)
    quality_report = data_quality_analysis()
    hypothesis_report = hypothesis_testing(train)
    existing = REPORT.read_text(encoding='utf-8').split('\n## 5. Pandas Merging and Aggregation')[0]
    REPORT.write_text(existing + pandas_report + numpy_report + eda_report + quality_report + hypothesis_report, encoding='utf-8')
    print('Report saved:', REPORT)
    print('PART A STATISTICAL ANALYSIS COMPLETED')

if __name__ == '__main__':
    main()

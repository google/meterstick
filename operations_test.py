# Copyright 2023 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for Operations."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import decimal
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
from meterstick import diversity
from meterstick import metrics
from meterstick import models
from meterstick import operations
from meterstick import utils
import numpy as np
import pandas as pd
from pandas import testing
from scipy import stats
from sklearn import linear_model


def spy_decorator(method_to_decorate):
  # Adapted from https://stackoverflow.com/a/41599695.
  m = mock.MagicMock()

  def wrapper(self, *args, **kwargs):
    m(*args, **kwargs)
    return method_to_decorate(self, *args, **kwargs)

  wrapper.mock = m
  return wrapper


def _make_panel_df(
    seed: int = 123,
    slices: tuple[str, ...] = ('S1', 'S2'),
    arms: tuple[tuple[str, float], ...] = (('A', 0.0), ('B', 3.0), ('C', 0.05)),
    n_units: int = 6,
) -> pd.DataFrame:
  rng = np.random.RandomState(seed)
  rows = []
  for s in slices:
    for grp, shift in arms:
      for unit in range(n_units):
        rows.append({
            'slice': s,
            'grp': grp,
            'unit': unit,
            'x': 10.0 + shift + 0.4 * rng.randn(),
            'y': 20.0 + 2.0 * shift + 0.6 * rng.randn(),
            'pre': 9.5 + 0.3 * rng.randn(),
            'pre2': 4.0 + 0.2 * rng.randn(),
        })
  return pd.DataFrame(rows)


class SimpleOperationTests(absltest.TestCase):
  df = pd.DataFrame({
      'x': [1, 1, 1, 5],
      'grp': ['B', 'B', 'A', 'A'],
      'grp2': [0, 1, 0, 1],
  })

  def test_distribution(self):
    output = operations.Distribution('grp', metrics.Sum('x')).compute_on(
        self.df
    )
    expected = pd.DataFrame(
        {'Distribution of sum(x)': [0.75, 0.25]}, index=['A', 'B']
    )
    expected.index.name = 'grp'
    testing.assert_frame_equal(output, expected)

  def test_normalize(self):
    self.assertEqual(operations.Distribution, operations.Normalize)

  def test_cumulative_distribution(self):
    output = operations.CumulativeDistribution(
        'grp', metrics.Sum('x')
    ).compute_on(self.df)
    expected = pd.DataFrame(
        {'Cumulative Distribution of sum(x)': [0.75, 1.0]}, index=['A', 'B']
    )
    expected.index.name = 'grp'
    testing.assert_frame_equal(output, expected)

  def test_cumulative_distribution_order(self):
    metric = operations.CumulativeDistribution(
        'grp', metrics.Sum('x'), ('B', 'A')
    )
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        {'Cumulative Distribution of sum(x)': [0.25, 1.0]}, index=['B', 'A']
    )
    expected.index.name = 'grp'
    testing.assert_frame_equal(output, expected)

  def test_cumulative_distribution_ascending(self):
    metric = operations.CumulativeDistribution(
        'grp', metrics.Sum('x'), ascending=False
    )
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        {'Cumulative Distribution of sum(x)': [0.25, 1.0]}, index=['B', 'A']
    )
    expected.index.name = 'grp'
    testing.assert_frame_equal(output, expected)

  def test_cumulative_distribution_order_descending(self):
    metric = operations.CumulativeDistribution(
        'grp', metrics.Sum('x'), ('B', 'A'), False
    )
    output = metric.compute_on(self.df)
    expected = operations.CumulativeDistribution(
        'grp', metrics.Sum('x'), ('A', 'B')
    ).compute_on(self.df)
    testing.assert_frame_equal(output, expected)

  def test_cumulative_distribution_sort_by_values(self):
    metric = operations.CumulativeDistribution(
        'grp', metrics.Sum('x'), sort_by_values=True
    )
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        {'Cumulative Distribution of sum(x)': [0.25, 1]}, index=['B', 'A']
    )
    expected.index.name = 'grp'
    testing.assert_frame_equal(output, expected)

  def test_cumulative_distribution_sort_by_values_order_descending(self):
    metric = operations.CumulativeDistribution(
        'grp', metrics.Sum('x'), sort_by_values=True, ascending=False
    )
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        {'Cumulative Distribution of sum(x)': [0.75, 1]}, index=['A', 'B']
    )
    expected.index.name = 'grp'
    testing.assert_frame_equal(output, expected)

  def test_cumulative_distribution_sort_by_values_and_order_raises(self):
    with self.assertRaises(ValueError) as cm:
      operations.CumulativeDistribution(
          'grp', metrics.Sum('x'), sort_by_values=True, order=('A', 'B')
      )
    self.assertEqual(
        str(cm.exception), 'Custom order is not allowed when sorting by values!'
    )

  def test_percent_change(self):
    metric = operations.PercentChange('grp', 'B', metrics.Sum('x'))
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        [[200.0]],
        columns=['sum(x) Percent Change'],
        index=['A'],
    )
    expected.index.name = 'grp'
    testing.assert_frame_equal(output, expected)

  def test_percent_change_include_baseline(self):
    metric = operations.PercentChange('grp', 'B', metrics.Sum('x'), True)
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        {'sum(x) Percent Change': [200.0, 0]},
        index=['A', 'B'],
    )
    expected.index.name = 'grp'
    testing.assert_frame_equal(output, expected)

  def test_percent_change_object_dtype_divide_by_zero(self):
    df = pd.DataFrame({'x': [0, 1], 'grp': [1, 2]}).astype(object)
    m = operations.PercentChange('grp', 1, metrics.Sum('x'))
    output = m.compute_on(df)
    expected = pd.DataFrame(
        {'sum(x) Percent Change': [np.inf]},
        index=[2],
    )
    expected.index.name = 'grp'
    testing.assert_frame_equal(output, expected)

  def test_absolute_change(self):
    metric = operations.AbsoluteChange('grp', 'B', metrics.Sum('x'))
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        [[4]],
        columns=['sum(x) Absolute Change'],
        index=['A'],
    )
    expected.index.name = 'grp'
    testing.assert_frame_equal(output, expected)

  def test_absolute_change_include_baseline(self):
    metric = operations.AbsoluteChange('grp', 'B', metrics.Sum('x'), True)
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        {'sum(x) Absolute Change': [4, 0]},
        index=['A', 'B'],
    )
    expected.index.name = 'grp'
    testing.assert_frame_equal(output, expected)

  def test_difference_in_differences(self):
    pct1 = operations.PercentChange(
        'grp', 'A', metrics.Sum('x'), where='grp2 == 0'
    )
    pct2 = operations.PercentChange(
        'grp', 'A', metrics.Sum('x'), where='grp2 == 1'
    )
    m = pct1 - pct2
    output = m.compute_on(self.df)
    expected = pct1.compute_on(self.df) - pct2.compute_on(self.df)
    expected.columns = output.columns
    testing.assert_frame_equal(output, expected)

  def test_chained_operation(self):
    m = (
        metrics.Sum('x')
        | operations.PercentChange('grp', 'A')
        | operations.AbsoluteChange('grp2', 0)
    )
    output = m.compute_on(self.df)
    expected = pd.DataFrame({
        'sum(x) Percent Change Absolute Change': [-80.0],
        'grp': ['B'],
        'grp2': [1],
    })
    expected.set_index(['grp2', 'grp'], inplace=True)
    testing.assert_frame_equal(output, expected)

  def test_hhi(self):
    output = diversity.HHI('grp', metrics.Sum('x')).compute_on(self.df)
    expected = pd.DataFrame({
        'HHI of sum(x)': [0.75 ** 2 + 0.25 ** 2],
    })
    testing.assert_frame_equal(output, expected)

  def test_entropy(self):
    output = diversity.Entropy('grp', metrics.Sum('x')).compute_on(self.df)
    expected = pd.DataFrame({
        'Entropy of sum(x)': [-(0.75 * np.log(0.75) + 0.25 * np.log(0.25))],
    })
    testing.assert_frame_equal(output, expected)

  def test_topk(self):
    s = metrics.Sum('x')
    output = metrics.MetricList(
        (diversity.TopK('grp', 1, s), diversity.TopK('grp', 2, s))
    ).compute_on(self.df)
    expected = pd.DataFrame(
        [[0.75, 1.0]],
        columns=["Top-1's share of sum(x)", "Top-2's share of sum(x)"],
    )
    testing.assert_frame_equal(output, expected)

  def test_nxx(self):
    s = metrics.Sum('x')
    output = metrics.MetricList(
        (diversity.Nxx('grp', 0.75, s), diversity.Nxx('grp', 0.751, s))
    ).compute_on(self.df)
    expected = pd.DataFrame(
        [[1, 2]], columns=['N(75) of sum(x)', 'N(75.1) of sum(x)']
    )
    testing.assert_frame_equal(output, expected)

  def test_get_extra_idx(self):
    mh = operations.MH('foo', 'f', 'bar', metrics.Ratio('a', 'b'))
    ab = operations.AbsoluteChange('foo', 'f', metrics.Sum('c'))
    m = operations.Jackknife('unit', metrics.MetricList((mh, ab)))
    self.assertEqual(m.get_extra_idx(), ('foo',))

  def test_get_extra_idx_return_superset(self):
    s = metrics.Sum('x')
    m = metrics.MetricList((
        operations.AbsoluteChange('g', 0, s),
        operations.AbsoluteChange('g2', 1, s),
    ))
    actual = m.get_extra_idx(True)
    self.assertEqual(set(actual), set(('g', 'g2')))

  def test_get_extra_idx_raises(self):
    mh = operations.MH('foo', 'f', 'bar', metrics.Ratio('a', 'b'))
    ab = operations.AbsoluteChange('baz', 'f', metrics.Sum('c'))
    m = operations.Jackknife('unit', metrics.MetricList((mh, ab)))
    with self.assertRaises(ValueError) as cm:
      m.get_extra_idx()
    self.assertEqual(str(cm.exception), 'Incompatible indexes!')

  def test_log_transform_ln(self):
    metric = operations.LogTransform(metrics.Sum('x'), base='ln')
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        {'Ln(sum(x))': [np.log(8)]}
    )
    testing.assert_frame_equal(output, expected)

  def test_log_transform_log10(self):
    metric = operations.LogTransform(metrics.Sum('x'), base='log10')
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        {'Log10(sum(x))': [np.log10(8)]}
    )
    testing.assert_frame_equal(output, expected)

  def test_exponential_transform(self):
    metric = operations.ExponentialTransform(metrics.Sum('x'))
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        {'Exp(sum(x))': [np.exp(8)]}
    )
    testing.assert_frame_equal(output, expected)

  def test_exponential_transform_log10(self):
    metric = operations.ExponentialTransform(metrics.Sum('x'), base='log10')
    output = metric.compute_on(self.df)
    expected = pd.DataFrame({'10^(sum(x))': [10**8]})
    testing.assert_frame_equal(output, expected)

  def test_exponential_transform_log10_round_trip(self):
    round_trip = (
        metrics.Sum('x')
        | operations.LogTransform(base='log10')
        | operations.ExponentialTransform(base='log10')
    ).compute_on(self.df)
    expected_round_trip = pd.DataFrame({'10^(Log10(sum(x)))': [8.0]})
    testing.assert_frame_equal(round_trip, expected_round_trip)

  def test_exponential_percent_transform_ln(self):
    metric = operations.ExponentialPercentTransform(metrics.Sum('x'), base='ln')
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        {'100 * Exp(sum(x)) - 1': [100 * (np.exp(8) - 1)]}
    )
    testing.assert_frame_equal(output, expected)

  def test_exponential_percent_transform_log10(self):
    metric = operations.ExponentialPercentTransform(
        metrics.Sum('x'),
        base='log10',
        )
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        {'100 * 10^(sum(x)) - 1': [100 * (10**8 - 1)]}
    )
    testing.assert_frame_equal(output, expected)

  def test_invalid_transform_base(self):
    with self.assertRaisesRegex(ValueError, "base must be 'ln' or 'log10'"):
      operations.LogTransform(metrics.Sum('x'), base='log2')

    with self.assertRaisesRegex(ValueError, "base must be 'ln' or 'log10'"):
      operations.ExponentialTransform(metrics.Sum('x'), base='log2')

    with self.assertRaisesRegex(ValueError, "base must be 'ln' or 'log10'"):
      operations.ExponentialPercentTransform(metrics.Sum('x'), base='log2')


class PrePostChangeTests(parameterized.TestCase):
  n = 40
  df = pd.DataFrame({
      'x': np.random.choice(range(20), n),
      'y': np.random.choice(range(20), n),
      'pre_x': np.random.choice(range(20), n),
      'cookie': np.random.choice(range(4), n),
      'condition': np.random.choice(range(2), n),
      'grp': np.random.choice(('A', 'B', 'C'), n),
  })
  sum_x = metrics.Sum('x')
  sum_prex = metrics.Sum('pre_x')
  df_agg = (
      df.groupby(['cookie', 'condition']).sum(numeric_only=True).reset_index()
  )
  df_agg.pre_x = df_agg.pre_x - df_agg.pre_x.mean()
  df_agg['interaction'] = df_agg.pre_x * df_agg.condition
  x = df_agg[['condition', 'pre_x', 'interaction']]
  y = df_agg['x']

  def test_basic(self):
    metric = operations.PrePostChange(
        'condition', 0, self.sum_x, self.sum_prex, 'cookie'
    )
    output = metric.compute_on(self.df)
    lm = linear_model.LinearRegression()
    lm.fit(self.x, self.y)
    expected = pd.DataFrame(
        [[100 * lm.coef_[0] / lm.intercept_]],
        columns=['sum(x) PrePost Percent Change'],
        index=[1],
    )
    expected.index.name = 'condition'
    testing.assert_frame_equal(output, expected)

  def test_include_base(self):
    metric = operations.PrePostChange(
        'condition', 0, self.sum_x, self.sum_prex, 'cookie', True
    )
    output = metric.compute_on(self.df)
    lm = linear_model.LinearRegression()
    lm.fit(self.x, self.y)
    expected = pd.DataFrame(
        [0, 100 * lm.coef_[0] / lm.intercept_],
        columns=['sum(x) PrePost Percent Change'],
        index=[0, 1],
    )
    expected.index.name = 'condition'
    testing.assert_frame_equal(output, expected)

  def test_multiple_conditions(self):
    metric = operations.PrePostChange(
        ['condition', 'grp'], (0, 'C'), self.sum_x, self.sum_prex, 'cookie'
    )
    output = metric.compute_on(self.df)
    df = self.df.copy()
    df['condition_and_grp'] = df[['condition', 'grp']].apply(tuple, 1)
    expected_metric = operations.PrePostChange(
        'condition_and_grp', (0, 'C'), self.sum_x, self.sum_prex, 'cookie'
    )
    expected = expected_metric.compute_on(df)
    expected = pd.DataFrame(
        expected.values, index=output.index, columns=output.columns
    )
    testing.assert_frame_equal(output, expected)

  def test_multiple_stratified_by(self):
    metric = operations.PrePostChange(
        'condition', 0, self.sum_x, self.sum_prex, ['cookie', 'grp']
    )
    output = metric.compute_on(self.df)
    df_agg = (
        self.df.groupby(['cookie', 'grp', 'condition'])
        .sum(numeric_only=True)
        .reset_index()
    )
    df_agg.pre_x = df_agg.pre_x - df_agg.pre_x.mean()
    df_agg['interaction'] = df_agg.pre_x * df_agg.condition
    lm = linear_model.LinearRegression()
    lm.fit(df_agg[['condition', 'pre_x', 'interaction']], df_agg['x'])
    expected = pd.DataFrame(
        [100 * lm.coef_[0] / lm.intercept_],
        columns=['sum(x) PrePost Percent Change'],
        index=[1],
    )
    expected.index.name = 'condition'
    testing.assert_frame_equal(output, expected)

  def test_multiple_metrics(self):
    metric = operations.PrePostChange(
        'condition',
        0,
        metrics.MetricList([self.sum_x, metrics.Sum('y')]),
        self.sum_prex,
        'cookie',
    )
    output = metric.compute_on(self.df)
    expected1 = operations.PrePostChange(
        'condition', 0, self.sum_x, self.sum_prex, 'cookie'
    ).compute_on(self.df)
    expected2 = operations.PrePostChange(
        'condition', 0, metrics.Sum('y'), self.sum_prex, 'cookie'
    ).compute_on(self.df)
    expected = pd.concat((expected1, expected2), axis=1)
    testing.assert_frame_equal(output, expected)

  def test_multiple_covariates(self):
    metric = operations.PrePostChange(
        'condition', 0, self.sum_x, [self.sum_prex, metrics.Sum('y')], 'cookie'
    )
    output = metric.compute_on(self.df)
    df = self.df.copy()
    df_agg = (
        df.groupby(['cookie', 'condition']).sum(numeric_only=True).reset_index()
    )
    df_agg.pre_x = df_agg.pre_x - df_agg.pre_x.mean()
    df_agg.y = df_agg.y - df_agg.y.mean()
    df_agg['interaction1'] = df_agg.pre_x * df_agg.condition
    df_agg['interaction2'] = df_agg.y * df_agg.condition
    lm = linear_model.LinearRegression()
    lm.fit(
        df_agg[['condition', 'pre_x', 'y', 'interaction1', 'interaction2']],
        df_agg['x'],
    )
    expected = pd.DataFrame(
        [100 * lm.coef_[0] / lm.intercept_],
        columns=['sum(x) PrePost Percent Change'],
        index=[1],
    )
    expected.index.name = 'condition'
    testing.assert_frame_equal(output, expected)

  def test_complex(self):
    n = 50
    df = pd.DataFrame({
        'x': np.random.choice(range(20), n),
        'y': np.random.choice(range(20), n),
        'pre_x': np.random.choice(range(20), n),
        'cookie': np.random.choice(range(5), n),
        'condition1': np.random.choice(('a', 'b'), n),
        'condition2': np.random.choice(('A', 'B', 'C'), n),
        'grp1': np.random.choice(('foo', 'bar', 'baz'), n),
        'grp2': np.random.choice(('US', 'non-US'), n),
        'grp3': np.random.choice(('desktop', 'mobile', 'tablet'), n),
    })
    post = [self.sum_x, self.sum_x**2]
    pre = [self.sum_prex, metrics.Sum('y')]
    metric = operations.PrePostChange(
        ['condition1', 'condition2'],
        ('b', 'C'),
        metrics.MetricList(post),
        pre,
        ['cookie', 'grp1'],
    )
    output = metric.compute_on(df, ['grp2', 'grp3'])
    df['condition'] = df[['condition1', 'condition2']].apply(tuple, 1)
    df['agg'] = df[['cookie', 'grp1']].apply(tuple, 1)

    expected = [
        operations.PrePostChange(
            'condition', ('b', 'C'), m, pre, 'agg'
        ).compute_on(df, ['grp2', 'grp3'])
        for m in post
    ]
    expected = pd.concat(expected, axis=1)
    expected = expected.reset_index('condition')
    expected[['condition1', 'condition2']] = expected.condition.to_list()
    expected = expected.set_index(['condition1', 'condition2'], append=True)
    expected = expected.drop(columns=['condition'])
    testing.assert_frame_equal(output, expected)


class CUPEDTests(parameterized.TestCase):
  n = 40
  df = pd.DataFrame({
      'x': np.random.choice(range(20), n),
      'y': np.random.choice(range(20), n),
      'pre_x': np.random.choice(range(20), n),
      'cookie': np.random.choice(range(4), n),
      'condition': np.random.choice(range(2), n),
      'grp': np.random.choice(('A', 'B', 'C'), n),
  })
  sum_x = metrics.Sum('x')
  sum_prex = metrics.Sum('pre_x')
  df_agg = (
      df.groupby(['cookie', 'condition']).sum(numeric_only=True).reset_index()
  )
  df_agg.pre_x = df_agg.pre_x - df_agg.pre_x.mean()
  df_agg.y = df_agg.y - df_agg.y.mean()

  def test_basic(self):
    metric = operations.CUPED(
        'condition', 0, self.sum_x, self.sum_prex, 'cookie'
    )
    output = metric.compute_on(self.df)
    theta = (
        self.df_agg[['x', 'pre_x']].cov().iloc[0, 1] / self.df_agg.pre_x.var()
    )
    adjusted = (
        self.df_agg.groupby('condition').x.mean()
        - theta * self.df_agg.groupby('condition').pre_x.mean()
    )
    expected = pd.DataFrame(
        [[adjusted[1] - adjusted[0]]],
        columns=['sum(x) CUPED Change'],
        index=[1],
    )
    expected.index.name = 'condition'
    testing.assert_frame_equal(output, expected)

  def test_include_base(self):
    metric = operations.CUPED(
        'condition', 0, self.sum_x, self.sum_prex, 'cookie', True
    )
    output = metric.compute_on(self.df)
    theta = (
        self.df_agg[['x', 'pre_x']].cov().iloc[0, 1] / self.df_agg.pre_x.var()
    )
    adjusted = (
        self.df_agg.groupby('condition').x.mean()
        - theta * self.df_agg.groupby('condition').pre_x.mean()
    )
    expected = pd.DataFrame(
        [0, adjusted[1] - adjusted[0]],
        columns=['sum(x) CUPED Change'],
        index=[0, 1],
    )
    expected.index.name = 'condition'
    testing.assert_frame_equal(output, expected)

  def test_multiple_conditions(self):
    metric = operations.CUPED(
        ['condition', 'grp'], (0, 'C'), self.sum_x, self.sum_prex, 'cookie'
    )
    output = metric.compute_on(self.df)
    df = self.df.copy()
    df['condition_and_grp'] = df[['condition', 'grp']].apply(tuple, 1)
    expected_metric = operations.CUPED(
        'condition_and_grp', (0, 'C'), self.sum_x, self.sum_prex, 'cookie'
    )
    expected = expected_metric.compute_on(df)
    expected = pd.DataFrame(
        expected.values, index=output.index, columns=output.columns
    )
    testing.assert_frame_equal(output, expected)

  def test_multiple_stratified_by(self):
    metric = operations.CUPED(
        'condition', 0, self.sum_x, self.sum_prex, ['cookie', 'grp']
    )
    output = metric.compute_on(self.df)
    df_agg = (
        self.df.groupby(['cookie', 'condition', 'grp'])
        .sum(numeric_only=True)
        .reset_index()
    )
    df_agg.pre_x = df_agg.pre_x - df_agg.pre_x.mean()
    df_agg.y = df_agg.y - df_agg.y.mean()
    theta = df_agg[['x', 'pre_x']].cov().iloc[0, 1] / df_agg.pre_x.var()
    adjusted = (
        df_agg.groupby('condition').x.mean()
        - theta * df_agg.groupby('condition').pre_x.mean()
    )
    expected = pd.DataFrame(
        [[adjusted[1] - adjusted[0]]],
        columns=['sum(x) CUPED Change'],
        index=[1],
    )
    expected.index.name = 'condition'
    testing.assert_frame_equal(output, expected)

  def test_multiple_metrics(self):
    metric = operations.CUPED(
        'condition',
        0,
        metrics.MetricList([self.sum_x, metrics.Sum('y')]),
        self.sum_prex,
        'cookie',
    )
    output = metric.compute_on(self.df)
    expected1 = operations.CUPED(
        'condition', 0, self.sum_x, self.sum_prex, 'cookie'
    ).compute_on(self.df)
    expected2 = operations.CUPED(
        'condition', 0, metrics.Sum('y'), self.sum_prex, 'cookie'
    ).compute_on(self.df)
    expected = pd.concat((expected1, expected2), axis=1)
    testing.assert_frame_equal(output, expected)

  def test_multiple_covariates(self):
    metric = operations.CUPED(
        'condition', 0, self.sum_x, [self.sum_prex, metrics.Sum('y')], 'cookie'
    )
    output = metric.compute_on(self.df)
    lm = linear_model.LinearRegression()
    lm.fit(self.df_agg[['pre_x', 'y']], self.df_agg['x'])
    theta = lm.coef_
    adjusted = (
        self.df_agg.groupby('condition').x.mean()
        - theta[0] * self.df_agg.groupby('condition').pre_x.mean()
        - theta[1] * self.df_agg.groupby('condition').y.mean()
    )
    expected = pd.DataFrame(
        adjusted[1] - adjusted[0], columns=['sum(x) CUPED Change'], index=[1]
    )
    expected.index.name = 'condition'
    testing.assert_frame_equal(output, expected)

  def test_complex(self):
    n = 50
    df = pd.DataFrame({
        'x': np.random.choice(range(20), n),
        'y': np.random.choice(range(20), n),
        'pre_x': np.random.choice(range(20), n),
        'cookie': np.random.choice(range(5), n),
        'condition1': np.random.choice(('a', 'b'), n),
        'condition2': np.random.choice(('A', 'B', 'C'), n),
        'grp1': np.random.choice(('foo', 'bar', 'baz'), n),
        'grp2': np.random.choice(('US', 'non-US'), n),
        'grp3': np.random.choice(('desktop', 'mobile', 'tablet'), n),
    })
    post = [self.sum_x, self.sum_x**2]
    pre = [self.sum_prex, metrics.Sum('y')]
    metric = operations.CUPED(
        ['condition1', 'condition2'],
        ('b', 'C'),
        metrics.MetricList(post),
        pre,
        ['cookie', 'grp1'],
    )
    output = metric.compute_on(df, ['grp2', 'grp3'])
    df['condition'] = df[['condition1', 'condition2']].apply(tuple, 1)
    df['agg'] = df[['cookie', 'grp1']].apply(tuple, 1)

    expected = [
        operations.CUPED('condition', ('b', 'C'), m, pre, 'agg').compute_on(
            df, ['grp2', 'grp3']
        )
        for m in post
    ]
    expected = pd.concat(expected, axis=1)
    expected = expected.reset_index('condition')
    expected[['condition1', 'condition2']] = expected.condition.to_list()
    expected = expected.set_index(['condition1', 'condition2'], append=True)
    expected = expected.drop(columns=['condition'])
    testing.assert_frame_equal(output, expected)


class MHTests(absltest.TestCase):
  df = pd.DataFrame({
      'x': [1, 3, 2, 3, 1, 2],
      'y': [1, 0, 1, 2, 1, 1],
      'Id': [1, 2, 3, 1, 2, 3],
      'Condition': [0, 0, 0, 1, 1, 1],
  })
  sum_x = metrics.Sum('x')
  sum_conv = metrics.Sum('y')
  cvr = metrics.Ratio('y', 'x', 'cvr')
  metric_lst = metrics.MetricList((sum_conv / sum_x, cvr))

  def test_mh(self):
    metric = operations.MH('Condition', 0, 'Id', self.cvr)
    output = metric.compute_on(self.df)
    expected = pd.DataFrame([[40.0]], columns=['cvr MH Ratio'], index=[1])
    expected.index.name = 'Condition'
    testing.assert_frame_equal(output, expected)

  def test_mh_include_baseline(self):
    metric = operations.MH('Condition', 0, 'Id', self.metric_lst, True)
    output = metric.compute_on(self.df)
    expected = pd.DataFrame(
        [[0.0, 0.0], [40.0, 40.0]],
        columns=['sum(y) / sum(x) MH Ratio', 'cvr MH Ratio'],
        index=[0, 1],
    )
    expected.index.name = 'Condition'
    testing.assert_frame_equal(output, expected)

  def test_mh_stratified_by_multiple(self):
    df = pd.DataFrame({
        'x': [1, 3, 2, 3, 1, 2, 12, 31, 22, 30, 15, 23],
        'y': [1, 0, 1, 2, 1, 1, 3, 2, 4, 6, 7, 1],
        'Id': [1, 2, 3, 1, 2, 3] * 2,
        'platform': ['Desktop'] * 6 + ['Mobile'] * 6,
        'Condition': [0, 0, 0, 1, 1, 1] * 2,
    })
    df['id_platform'] = df[['Id', 'platform']].apply(tuple, axis=1)
    cvr = metrics.Ratio('y', 'x', 'cvr')

    metric = operations.MH('Condition', 0, ['Id', 'platform'], cvr)
    output = metric.compute_on(df)
    expected = operations.MH('Condition', 0, 'id_platform', cvr).compute_on(df)
    testing.assert_frame_equal(output, expected)

  def test_mh_on_operations(self):
    df = pd.DataFrame({
        'x': np.random.random(24),
        'y': np.random.random(24),
        'Id': [1, 2, 1, 2] * 6,
        'Condition': [0, 0, 0, 1, 1, 1] * 4,
        'grp': list('AABBCCBC') * 3,
    })
    sum_x = metrics.Sum('x')
    ab = operations.AbsoluteChange('grp', 'A', sum_x)
    pct = operations.PercentChange('grp', 'A', sum_x)
    metric = operations.MH('Condition', 0, 'Id', ab / pct)
    output = metric.compute_on(df)
    d = (
        (metrics.MetricList((ab, pct)))
        .compute_on(df, ['Condition', 'Id'])
        .reset_index()
    )
    m = metric(metrics.Sum(ab.name) / metrics.Sum(pct.name))
    expected = m.compute_on(d, 'grp')
    expected.columns = output.columns
    expected = expected.reorder_levels(output.index.names)
    testing.assert_frame_equal(output, expected)

  def test_mh_fail_on_nonratio_metric(self):
    with self.assertRaisesRegex(
        ValueError, 'MH only makes sense on ratio Metrics.'
    ):
      operations.MH('Condition', 0, 'Id', self.sum_x).compute_on(self.df)


SIMPLE_OPERATIONS = [
    ('Distribution', operations.Distribution('grp')),
    ('CumulativeDistribution', operations.CumulativeDistribution('grp')),
    (
        'CumulativeDistribution sort by values',
        operations.CumulativeDistribution('grp', sort_by_values=True),
    ),
    (
        'CumulativeDistribution sort by values descending',
        operations.CumulativeDistribution(
            'grp', ascending=False, sort_by_values=True
        ),
    ),
    ('PercentChange', operations.PercentChange('grp', 0)),
    ('AbsoluteChange', operations.AbsoluteChange('grp', 0)),
    ('HHI', diversity.HHI('grp')),
    ('Entropy', diversity.Entropy('grp')),
    ('TopK', diversity.TopK('grp', 1)),
    ('Nxx', diversity.Nxx('grp', 0.4)),
    ('LogTransform ln', operations.LogTransform()),
    ('LogTransform log10', operations.LogTransform(base='log10')),
    ('ExponentialTransform ln', operations.ExponentialTransform()),
    (
        'ExponentialTransform log10',
        operations.ExponentialTransform(base='log10'),
    ),
    (
        'ExponentialPercentTransform ln',
        operations.ExponentialPercentTransform(),
    ),
    (
        'ExponentialPercentTransform log10',
        operations.ExponentialPercentTransform(base='log10'),
    ),
]
PRECOMPUTABLE_OPERATIONS = SIMPLE_OPERATIONS + [
    ('MH', operations.MH('grp', 0, 'cookie')),
    (
        'PrePostChange',
        operations.PrePostChange(
            'grp',
            0,
            [metrics.Sum('x'), metrics.Count('x')],
            [metrics.Sum('y'), metrics.Sum('y') ** 2],
            'cookie',
        ),
    ),
    (
        'CUPED',
        operations.CUPED(
            'grp',
            0,
            [metrics.Sum('x'), metrics.Count('x')],
            [metrics.Sum('y'), metrics.Sum('y') ** 2],
            'cookie',
        ),
    ),
    (
        'LinearRegression',
        models.LinearRegression(metrics.Sum('x'), metrics.Mean('y'), 'grp'),
    ),
    ('Ridge', models.Ridge(metrics.Sum('x'), metrics.Mean('y'), 'grp')),
    ('Lasso', models.Lasso(metrics.Sum('x'), metrics.Mean('y'), 'grp')),
    (
        'ElasticNet',
        models.ElasticNet(metrics.Sum('x'), metrics.Mean('y'), 'grp'),
    ),
]
PRECOMPUTABLE_METRICS_JK = [
    ('Sum', metrics.Sum('x')),
    ('Count', metrics.Count('x')),
    ('Mean', metrics.Mean('x')),
    ('Weighted Mean', metrics.Mean('x', 'y')),
    ('Dot', metrics.Dot('x', 'y')),
    ('Normalized Dot', metrics.Dot('x', 'y', True)),
    ('Variance', metrics.Variance('x', True)),
    ('Biased Variance', metrics.Variance('x', False)),
    ('Weighted Variance', metrics.Variance('x', True, 'y')),
    ('Biased Weighted Variance', metrics.Variance('x', False, 'y')),
    ('StandardDeviation', metrics.StandardDeviation('x', True)),
    ('Biased StandardDeviation', metrics.StandardDeviation('x', False)),
    ('Weighted StandardDeviation', metrics.StandardDeviation('x', True, 'y')),
    (
        'Biased Weighted StandardDeviation',
        metrics.StandardDeviation('x', False, 'y'),
    ),
    ('CV', metrics.CV('x', True)),
    ('Biased CV', metrics.CV('x', False)),
    ('Cov', metrics.Cov('x', 'y', False)),
    ('Biased Cov', metrics.Cov('x', 'y', True)),
    ('Cov ddof', metrics.Cov('x', 'y', False, 2)),
    ('Biased Cov ddof', metrics.Cov('x', 'y', True, 2)),
    ('Weighted Cov', metrics.Cov('x', 'y', False, weight='w')),
    ('Biased Weighted Cov', metrics.Cov('x', 'y', True, weight='w')),
    ('Weighted Cov ddof', metrics.Cov('x', 'y', False, 2, 'w')),
    ('Biased Weighted Cov ddof', metrics.Cov('x', 'y', True, 2, 'w')),
    ('Fweighted Cov', metrics.Cov('x', 'y', False, fweight='w2')),
    ('Biased Fweighted Cov', metrics.Cov('x', 'y', True, fweight='w2')),
    ('Fweighted Cov ddof', metrics.Cov('x', 'y', False, 2, fweight='w2')),
    ('Biased Fweighted Cov ddof', metrics.Cov('x', 'y', True, 2, fweight='w2')),
    (
        'Weighted and fweighted Cov',
        metrics.Cov('x', 'y', False, None, 'w', 'w2'),
    ),
    (
        'Biased Weighted and fweighted Cov',
        metrics.Cov('x', 'y', True, None, 'w', 'w2'),
    ),
    (
        'Weighted and fweighted Cov ddof',
        metrics.Cov('x', 'y', False, 2, 'w', 'w2'),
    ),
    (
        'Biased Weighted and fweighted Cov ddof',
        metrics.Cov('x', 'y', True, 2, 'w', 'w2'),
    ),
    ('Correlation', metrics.Correlation('x', 'y')),
    ('Weighted Correlation', metrics.Correlation('x', 'y', 'w')),
]
PRECOMPUTABLE_METRICS_BS = PRECOMPUTABLE_METRICS_JK + [
    ('Max', metrics.Max('x')),
    ('Min', metrics.Min('x')),
]


class JackknifeTests(parameterized.TestCase):
  count_x0 = metrics.Sum('x') / metrics.Mean('x')
  count_x1 = metrics.Count('x')
  dot1 = metrics.Dot('x', 'x')
  dot2 = metrics.Dot('x', 'x', True)
  metric = metrics.MetricList((count_x0, count_x1, dot1, dot2))
  change = operations.AbsoluteChange('grp', 'foo', metric)
  jk = operations.Jackknife('cookie', metric)
  jk_change = operations.Jackknife('cookie', change)

  def test_jackknife(self):
    df = pd.DataFrame({'x': np.arange(0, 3, 0.5), 'cookie': [1, 2, 2, 1, 2, 2]})
    unmelted = self.jk.compute_on(df)
    expected = pd.DataFrame(
        [
            [6.0, 1.0] * 2
            + [(df.x**2).sum(), 4.625, (df.x**2).mean(), 0.875]
        ],
        columns=pd.MultiIndex.from_product(
            [
                ['sum(x) / mean(x)', 'count(x)', 'sum(x * x)', 'mean(x * x)'],
                ['Value', 'Jackknife SE'],
            ],
            names=['Metric', None],
        ),
    )
    testing.assert_frame_equal(unmelted, expected)

    melted = self.jk.compute_on(df, melted=True)
    expected = utils.melt(expected)
    testing.assert_frame_equal(melted, expected)

  def test_jackknife_splitby_partial_overlap(self):
    df = pd.DataFrame({
        'x': range(1, 7),
        'cookie': [1, 2, 2, 1, 2, 3],
        'grp': ['B'] * 3 + ['A'] * 3,
    })
    unmelted = self.jk.compute_on(df, 'grp')
    expected = []
    for g in ['A', 'B']:
      expected.append(self.jk.compute_on(df[df.grp == g]))
    expected = pd.concat(expected, keys=['A', 'B'], names=['grp'])
    expected = expected.droplevel(-1)
    testing.assert_frame_equal(unmelted, expected)

    melted = self.jk.compute_on(df, 'grp', melted=True)
    testing.assert_frame_equal(melted, utils.melt(expected))

  def test_jackknife_unequal_slice_length_with_confidence(self):
    df = pd.DataFrame({
        'x': range(1, 7),
        'cookie': [1, 2, 2, 1, 2, 3],
        'grp': ['B'] * 3 + ['A'] * 3,
    })
    jk = operations.Jackknife('cookie', self.metric, 0.9)
    output = jk.compute_on(df, 'grp')
    expected = []
    for g in ['A', 'B']:
      expected.append(jk.compute_on(df[df.grp == g]))
    expected = pd.concat(expected, keys=['A', 'B'], names=['grp'])
    expected = expected.droplevel(-1)
    testing.assert_frame_equal(output, expected)

  def test_jackknife_splitby_partial_no_overlap(self):
    df = pd.DataFrame({
        'x': range(1, 7),
        'cookie': [1, 2, 2, 3, 3, 4],  # No slice has full levels.
        'grp': ['B'] * 3 + ['A'] * 3,
    })
    unmelted = self.jk.compute_on(df, 'grp')
    expected = []
    for g in ['A', 'B']:
      expected.append(self.jk.compute_on(df[df.grp == g]))
    expected = pd.concat(expected, keys=['A', 'B'], names=['grp'])
    expected = expected.droplevel(-1)
    testing.assert_frame_equal(unmelted, expected, check_dtype=False)

    melted = self.jk.compute_on(df, 'grp', melted=True)
    testing.assert_frame_equal(melted, utils.melt(expected), check_dtype=False)

  def test_jackknife_splitby_multiple(self):
    df = pd.DataFrame({
        'x': np.arange(0, 6, 0.5),
        'cookie': [1, 2, 2, 3, 3, 4, 1, 2, 2, 1, 2, 3],
        'grp': list('BBBAAA') * 2,
        'region': ['US'] * 6 + ['non-US'] * 6,
    })
    unmelted = self.jk.compute_on(df, ['grp', 'region'])
    expected = []
    for g in ['A', 'B']:
      expected.append(self.jk.compute_on(df[df.grp == g], 'region'))
    expected = pd.concat(expected, keys=['A', 'B'], names=['grp'])
    testing.assert_frame_equal(unmelted, expected)

    melted = self.jk.compute_on(df, ['grp', 'region'], melted=True)
    testing.assert_frame_equal(melted, utils.melt(expected))

  def test_jackknife_one_dof(self):
    df = pd.DataFrame({
        'x': range(2),
        'cookie': [0, 0],
    })
    jk = operations.Jackknife('cookie', metrics.Sum('x'))
    output = jk.compute_on(df)
    expected = pd.DataFrame(
        [[1.0, np.nan]],
        columns=pd.MultiIndex.from_product(
            [['sum(x)'], ['Value', 'Jackknife SE']], names=['Metric', None]
        ),
    )
    testing.assert_frame_equal(output, expected)

  def test_jackknife_log_transform_zero_unit_no_runtime_warning(self):
    df = pd.DataFrame({
        'x': [0.0, 2.0, 4.0, 6.0],
        'y': [1.0, 2.0, 2.0, 3.0],
        'cookie': [0, 1, 2, 3],
    })
    m = operations.LogTransform(metrics.Ratio('x', 'y'))
    opt = operations.Jackknife('cookie', m)
    no_opt = operations.Jackknife('cookie', m, enable_optimization=False)
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter('always', RuntimeWarning)
      output = opt.compute_on(df)
      expected = no_opt.compute_on(df)
    self.assertEmpty(w)
    testing.assert_frame_equal(output, expected)

  def test_jackknife_leaf_precompute_extra_split_by_and_where(self):
    df = pd.DataFrame({
        'x': [0.0, 2.0, 4.0, 6.0, 0.0, 3.0, 5.0, 7.0],
        'y': [1.0, 2.0, 2.0, 3.0, 1.0, 2.0, 2.0, 3.0],
        'cond': ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B'],
        'grp': ['g1', 'g1', 'g1', 'g1', 'g1', 'g1', 'g1', 'g1'],
        'cookie': [0, 1, 2, 3, 0, 1, 2, 3],
    })
    r = metrics.Ratio('x', 'y', where='y > 0')
    s = metrics.Sum('x')
    for op in (
        operations.LogTransform(operations.PercentChange('cond', 'A', r) + 100),
        operations.LogTransform(operations.Distribution('cond', r)),
        s
        * operations.LogTransform(
            operations.PercentChange('cond', 'A', r) + 100
        ),
    ):
      opt = operations.Jackknife('cookie', op)
      no_opt = operations.Jackknife('cookie', op, enable_optimization=False)
      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always', RuntimeWarning)
        output = opt.compute_on(df, split_by='grp')
        expected = no_opt.compute_on(df, split_by='grp')
      self.assertEmpty(w)
      testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*PRECOMPUTABLE_METRICS_JK)
  def test_optimization(self, m):
    opt = operations.Jackknife('cookie', m, 0.9)
    no_opt = operations.Jackknife('cookie', m, 0.9, enable_optimization=False)
    df = pd.DataFrame({
        'x': np.random.rand(10),
        'y': np.random.rand(10),
        'w': np.random.rand(10),
        'w2': np.random.randint(1, 10, size=10),
        'cookie': range(10),
    })
    original_df = df.copy()

    with mock.patch.object(
        m.__class__, 'compute_slices', spy_decorator(m.__class__.compute_slices)
    ) as mock_fn:
      output = opt.compute_on(df).display(return_formatted_df=True)
      if isinstance(m, (metrics.Sum, metrics.Count)):
        mock_fn.mock.assert_called_once()
      else:
        mock_fn.mock.assert_not_called()
      mock_fn.mock.reset_mock()
      expected = no_opt.compute_on(df).display(return_formatted_df=True)

    self.assertEqual(11, mock_fn.mock.call_count)
    testing.assert_frame_equal(output, expected)
    testing.assert_frame_equal(df, original_df)

  @parameterized.named_parameters(*PRECOMPUTABLE_METRICS_JK)
  def test_optimization_root_filter(self, m):
    opt = operations.Jackknife('cookie', m, 0.9, where='cookie > 0')
    no_opt = operations.Jackknife(
        'cookie', m, 0.9, enable_optimization=False, where='cookie > 0'
    )
    df = pd.DataFrame({
        'x': np.random.rand(10),
        'y': np.random.rand(10),
        'w': np.random.rand(10),
        'w2': np.random.randint(1, 10, size=10),
        'cookie': range(10),
    })
    original_df = df.copy()

    with mock.patch.object(
        m.__class__, 'compute_slices', spy_decorator(m.__class__.compute_slices)
    ) as mock_fn:
      output1 = opt.compute_on(df).display(return_formatted_df=True)
      if isinstance(m, (metrics.Sum, metrics.Count)):
        mock_fn.mock.assert_called_once()
      else:
        mock_fn.mock.assert_not_called()
      mock_fn.mock.reset_mock()
      output2 = no_opt.compute_on(df).display(return_formatted_df=True)
    expected = no_opt.compute_on(df[df.cookie > 0]).display(
        return_formatted_df=True
    )

    self.assertEqual(10, mock_fn.mock.call_count)
    testing.assert_frame_equal(output1, expected)
    testing.assert_frame_equal(output2, expected)
    testing.assert_frame_equal(df, original_df)

  @parameterized.named_parameters(*PRECOMPUTABLE_METRICS_JK)
  def test_optimization_leaf_filter(self, m):
    m = copy.deepcopy(m)
    m.where = 'cookie > 0'
    opt = operations.Jackknife('cookie', m, 0.9)
    no_opt = operations.Jackknife('cookie', m, 0.9, enable_optimization=False)
    df = pd.DataFrame({
        'x': np.random.rand(10),
        'y': np.random.rand(10),
        'w': np.random.rand(10),
        'w2': np.random.randint(1, 10, size=10),
        'cookie': range(10),
    })
    original_df = df.copy()

    with mock.patch.object(
        m.__class__, 'compute_slices', spy_decorator(m.__class__.compute_slices)
    ) as mock_fn:
      output = opt.compute_on(df).display(return_formatted_df=True)
      if isinstance(m, (metrics.Sum, metrics.Count)):
        mock_fn.mock.assert_called_once()
      else:
        mock_fn.mock.assert_not_called()
      mock_fn.mock.reset_mock()
      expected = no_opt.compute_on(df).display(return_formatted_df=True)

    self.assertEqual(11, mock_fn.mock.call_count)
    testing.assert_frame_equal(output, expected)
    testing.assert_frame_equal(df, original_df)

  @parameterized.named_parameters(*PRECOMPUTABLE_OPERATIONS)
  def test_optimization_on_operation_filter(self, m):
    m = copy.deepcopy(m)
    if not m.children:
      m = m(metrics.Ratio('x', 'y'))
    m.where = 'unit != 0'
    n = 40
    opt = operations.Jackknife('unit', m, 0.9)
    no_opt = operations.Jackknife('unit', m, 0.9, enable_optimization=False)
    df = pd.DataFrame({
        'x': np.random.rand(n),
        'y': np.random.rand(n),
        'w': np.random.rand(n),
        'w2': np.random.randint(1, 10, size=n),
        'unit': np.random.choice(range(4), n),
        'grp': np.random.choice(range(4), n),
        'cookie': np.random.choice(range(5), n),
    })
    original_df = df.copy()
    expected_call_ct = (
        3 if isinstance(m, (operations.PrePostChange, operations.CUPED)) else 2
    )
    with mock.patch.object(
        metrics.Sum, 'compute_slices', spy_decorator(metrics.Sum.compute_slices)
    ) as mock_fn:
      output = opt.compute_on(df).display(return_formatted_df=True)
      self.assertEqual(mock_fn.mock.call_count, expected_call_ct)
    expected = no_opt.compute_on(df).display(return_formatted_df=True)

    testing.assert_frame_equal(output, expected)
    testing.assert_frame_equal(df, original_df)

  @parameterized.named_parameters(*PRECOMPUTABLE_OPERATIONS)
  def test_optimization_on_operation_leaf_filter(self, m):
    m = copy.deepcopy(m)
    if not m.children:
      m = m(metrics.Ratio('x', 'y'))
    m.children[0].where = 'unit != 0'
    n = 40
    opt = operations.Jackknife('unit', m, 0.9)
    no_opt = operations.Jackknife('unit', m, 0.9, enable_optimization=False)
    df = pd.DataFrame({
        'x': np.random.rand(n),
        'y': np.random.rand(n),
        'w': np.random.rand(n),
        'w2': np.random.randint(1, 10, size=n),
        'unit': np.random.choice(range(4), n),
        'grp': np.random.choice(range(4), n),
        'cookie': np.random.choice(range(5), n),
    })
    original_df = df.copy()
    expected_call_ct = (
        3 if isinstance(m, (operations.PrePostChange, operations.CUPED)) else 2
    )
    with mock.patch.object(
        metrics.Sum, 'compute_slices', spy_decorator(metrics.Sum.compute_slices)
    ) as mock_fn:
      output = opt.compute_on(df).display(return_formatted_df=True)
      self.assertEqual(mock_fn.mock.call_count, expected_call_ct)
    expected = no_opt.compute_on(df).display(return_formatted_df=True)

    testing.assert_frame_equal(output, expected)
    testing.assert_frame_equal(df, original_df)

  @parameterized.named_parameters(*PRECOMPUTABLE_METRICS_JK)
  def test_split_by(self, m):
    opt = operations.Jackknife('cookie', m, 0.9)
    n = 20
    df = pd.DataFrame({
        'x': np.random.rand(n),
        'y': np.random.rand(n),
        'grp': ['a'] * 10 + ['b'] * 10,
        'w': np.random.random(n),
        'w2': np.random.randint(1, 10, size=n),
        'cookie': list(range(5)) * 4,
    })
    original_df = df.copy()
    with mock.patch.object(
        m.__class__, 'compute_slices', spy_decorator(m.__class__.compute_slices)
    ) as mock_fn:
      output = opt.compute_on(df, 'grp').display(return_formatted_df=True)
      if isinstance(m, (metrics.Sum, metrics.Count)):
        mock_fn.mock.assert_called_once()
      else:
        mock_fn.mock.assert_not_called()
      no_opt = operations.Jackknife('cookie', m, 0.9, enable_optimization=False)
      mock_fn.mock.reset_mock()
      expected = no_opt.compute_on(df, 'grp').display(return_formatted_df=True)

    self.assertEqual(6, mock_fn.mock.call_count)
    testing.assert_frame_equal(output, expected)
    testing.assert_frame_equal(df, original_df)

  @parameterized.named_parameters(*PRECOMPUTABLE_METRICS_JK)
  def test_operation_optimization(self, m):
    p = operations.PercentChange('grp', 'a', m, True)
    opt = operations.Jackknife('cookie', p, 0.9)
    n = 20
    df = pd.DataFrame({
        'x': np.random.rand(n),
        'y': np.random.rand(n),
        'grp': ['a'] * 10 + ['b'] * 10,
        'w': np.random.random(n),
        'w2': np.random.randint(1, 10, size=n),
        'cookie': list(range(5)) * 4,
    })
    original_df = df.copy()
    with mock.patch.object(
        m.__class__, 'compute_slices', spy_decorator(m.__class__.compute_slices)
    ) as mock_fn:
      output = opt.compute_on(df).display(return_formatted_df=True)
      if isinstance(m, (metrics.Sum, metrics.Count)):
        mock_fn.mock.assert_called_once()
      else:
        mock_fn.mock.assert_not_called()
      no_opt = operations.Jackknife('cookie', p, 0.9, enable_optimization=False)
      mock_fn.mock.reset_mock()
      expected = no_opt.compute_on(df).display(return_formatted_df=True)

    self.assertEqual(6, mock_fn.mock.call_count)
    testing.assert_frame_equal(output, expected)
    testing.assert_frame_equal(df, original_df)

  def test_jackknife_with_count_distinct(self):
    df = pd.DataFrame({
        'x': [1, 2, 2],
        'cookie': [1, 2, 3],
    })
    m = operations.Jackknife('cookie', metrics.Count('x', distinct=True))
    output = m.compute_on(df)
    expected = pd.DataFrame({
        ('count(distinct x)', 'Value'): [2.0],
        ('count(distinct x)', 'Jackknife SE'): [2.0 / 3],
    })
    expected.columns.names = ['Metric', None]
    testing.assert_frame_equal(output, expected)

  def test_jackknife_with_operation(self):
    df = pd.DataFrame({
        'x': range(1, 6),
        'cookie': [1, 1, 2, 3, 4],
        'grp': ['foo', 'foo', 'bar', 'bar', 'bar'],
    })
    sum_x = metrics.Sum('x')
    mean_x = metrics.Mean('x')
    count_x = sum_x / mean_x
    metric = metrics.MetricList((sum_x, mean_x, count_x))
    change = operations.AbsoluteChange('grp', 'foo', metric)
    jk_change = operations.Jackknife('cookie', change)
    output = jk_change.compute_on(df, melted=True)
    sum_std = np.std((6, 5, 4), ddof=1) * 2 / np.sqrt(3)
    mean_std = np.std((3, 2.5, 2), ddof=1) * 2 / np.sqrt(3)
    expected = pd.DataFrame({
        'Value': [9, 2.5, 1],
        'Jackknife SE': [sum_std, mean_std, 0],
        'Metric': [
            'sum(x) Absolute Change',
            'mean(x) Absolute Change',
            'sum(x) / mean(x) Absolute Change',
        ],
    })
    expected['grp'] = 'bar'
    expected.set_index(['Metric', 'grp'], inplace=True)
    testing.assert_frame_equal(output, expected)

  def test_jackknife_with_operation_with_multiple_columns_display(self):
    df = pd.DataFrame({
        'x': range(1, 6),
        'cookie': [1, 1, 2, 3, 4],
        'grp': ['foo', 'foo', 'bar', 'bar', 'bar'],
        'grp2': ['A', 'A', 'A', 'B', 'B'],
    })
    sum_x = metrics.Sum('x')
    change = operations.AbsoluteChange(
        ['grp', 'grp2'], ('foo', 'A'), sum_x
    )
    jk_change = operations.Jackknife('cookie', change, 0.9)
    output = jk_change.compute_on(df)
    output.display()

  def test_operation_with_jackknife(self):
    df = pd.DataFrame({
        'x': range(1, 11),
        'cookie': [1, 1, 2, 3, 4] * 2,
        'grp': ['foo', 'foo', 'bar', 'bar', 'bar'] * 2,
        'grp2': ['A'] * 6 + ['B'] * 4,
    })
    ms = metrics.MetricList(
        [metrics.Sum('x', where='x > 3'), metrics.Mean('x', where='x > 5')]
    )
    jk = operations.Jackknife('cookie', ms, where='x > 4')
    m = operations.AbsoluteChange('grp2', 'A', jk, where='x > 2')
    output = m.compute_on(df)

    sumx = metrics.Sum('x')
    meanx = metrics.Mean('x')
    jk = operations.Jackknife('cookie')
    ab = operations.AbsoluteChange('grp2', 'A')
    expected_sum = ab(jk(sumx)).compute_on(df[df.x > 4])
    expected_mean = ab(jk(meanx)).compute_on(df[df.x > 5])
    expected = pd.concat((expected_sum, expected_mean), axis=1)
    testing.assert_frame_equal(output, expected)

  def test_jackknife_with_operation_splitby(self):
    df = pd.DataFrame({
        'x': range(1, 11),
        'cookie': [1, 1, 2, 3, 4] * 2,
        'grp': ['foo', 'foo', 'bar', 'bar', 'bar'] * 2,
        'grp2': ['A'] * 5 + ['B'] * 5,
    })
    output = self.jk_change.compute_on(df, 'grp2')
    expected = []
    for g in ['A', 'B']:
      expected.append(self.jk_change.compute_on(df[df.grp2 == g]))
    expected = pd.concat(expected, keys=['A', 'B'], names=['grp2'])
    testing.assert_frame_equal(output, expected)

  def test_unequal_index_broacasting(self):
    df = pd.DataFrame({
        'x': range(6),
        'grp': ['A'] * 3 + ['B'] * 3,
        'cookie': [1, 2, 3, 1, 2, 3],
    })
    s = metrics.Sum('x')
    pct = operations.PercentChange('grp', 'A', s)
    m = operations.Jackknife('cookie', s * pct, 0.9)
    m_no_opt = operations.Jackknife('cookie', s * pct, 0.9, False)

    output = m.compute_on(df, melted=True)
    output_pt_est = output['Value']
    expected_pt_est = pct.compute_on(df, melted=True).iloc[:, 0] * df.x.sum()
    expected_pt_est.index = expected_pt_est.index.set_levels(
        ['sum(x) * sum(x) Percent Change'], level=0
    )
    output_html = output.display(return_formatted_df=True)
    expected_html = m_no_opt.compute_on(df).display(return_formatted_df=True)

    testing.assert_series_equal(expected_pt_est, output_pt_est)
    testing.assert_frame_equal(output_html, expected_html)
    self.assertTrue(m.can_precompute())

  def test_custom_operation(self):
    df = pd.DataFrame({
        'x': range(6),
        'grp': ['A'] * 3 + ['B'] * 3,
        'unit': [1, 2, 3, 1, 2, 3],
    })

    class AggregateBy(operations.Operation):

      def __init__(self, agg, child):
        super(AggregateBy, self).__init__(child, '{}', agg)

      def compute_on_children(self, children, split_by):
        return children

    agg = AggregateBy('grp', metrics.Sum('x'))
    jk1 = operations.Jackknife('unit', agg)
    jk2 = operations.Jackknife('unit', agg, enable_optimization=False)

    output1 = jk1.compute_on(df)
    output2 = jk2.compute_on(df)
    expected = operations.Jackknife('unit', metrics.Sum('x')).compute_on(
        df, 'grp'
    )

    self.assertTrue(jk1.can_precompute())
    testing.assert_frame_equal(output1, expected)
    testing.assert_frame_equal(output2, expected)

  def test_integration(self):
    df = pd.DataFrame({
        'x': np.arange(0, 3, 0.5),
        'cookie': [1, 2, 3, 1, 2, 3],
        'grp': list('AABBAB'),
    })
    change = metrics.Sum('x') | operations.AbsoluteChange('grp', 'A')
    m = change | operations.Jackknife('cookie')
    output = m.compute_on(df, melted=True)
    std = np.std((1, 5, -1), ddof=1) * 2 / np.sqrt(3)

    expected = pd.DataFrame(
        [['sum(x) Absolute Change', 'B', 2.5, std]],
        columns=['Metric', 'grp', 'Value', 'Jackknife SE'],
    )
    expected.set_index(['Metric', 'grp'], inplace=True)
    testing.assert_frame_equal(output, expected)

  def test_display_simple_metric(self):
    df = pd.DataFrame({
        'x': np.arange(0, 3, 0.5),
        'cookie': [1, 2, 3, 1, 2, 3],
    })
    m = operations.Jackknife('cookie', metrics.Sum('x', where='x > 0.5'), 0.9)
    res = m.compute_on(df)
    output = res.display(return_formatted_df=True)
    expected = pd.DataFrame(
        {
            'sum(x)': (
                (
                    '<div class="ci-display-good-change'
                    ' ci-display-cell"><div><span'
                    ' class="ci-display-ratio">7.0000</span><div'
                    ' class="ci-display-flex-line-break"></div><span'
                    ' class="ci-display-ci-range">[3.4906,'
                    ' 10.5094]</span></div></div>'
                ),
            )
        }
    )
    expected.columns.name = 'Metric'
    testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='jackknife_only_unit_col',
          op_cls=operations.Jackknife,
          op_kwargs={},
          split_by=None,
      ),
      dict(
          testcase_name='jackknife_split_and_unit_only',
          op_cls=operations.Jackknife,
          op_kwargs={},
          split_by='grp',
      ),
      dict(
          testcase_name='bootstrap_only_unit_col',
          op_cls=operations.Bootstrap,
          op_kwargs={'n_replicates': 20},
          split_by=None,
      ),
      dict(
          testcase_name='poisson_bootstrap_split_and_unit_only',
          op_cls=operations.PoissonBootstrap,
          op_kwargs={'n_replicates': 20},
          split_by='grp',
      ),
  )
  def test_zero_non_groupby_columns_resampling(
      self, op_cls, op_kwargs, split_by
  ):
    cols = ['unit'] if split_by is None else ['grp', 'unit']
    df = pd.DataFrame({
        'grp': ['A', 'A', 'A', 'B', 'B', 'B'],
        'unit': [1, 2, 3, 1, 2, 3],
    })[cols]
    m = op_cls('unit', metrics.Count('unit'), **op_kwargs)
    res = m.compute_on(df, split_by)
    self.assertFalse(res.empty)

  def test_display_without_meterstick_change_base_attr(self):
    df = pd.DataFrame({'x': [1.0, 2.0, 3.0], 'cookie': [1, 2, 3]})
    m = operations.Jackknife('cookie', metrics.Sum('x'), 0.9)
    res = m.compute_on(df)
    delattr(res, 'meterstick_change_base')
    output = res.display(return_formatted_df=True)
    self.assertIn('sum(x)', output.columns)

  def test_display_unnamed_index_filters_none(self):
    df = pd.DataFrame({'x': [1.0, 2.0, 3.0], 'cookie': [1, 2, 3]})
    m = operations.Jackknife('cookie', metrics.Sum('x'), 0.9)
    with mock.patch.object(
        m, 'add_display_fn', wraps=m.add_display_fn
    ) as mock_add:
      res = m.compute_on(df, melted=False)
    self.assertEqual(list(res.index.names), [None])
    self.assertEqual(mock_add.call_args.args[1], [])
    output = res.display(return_formatted_df=True)
    self.assertIn('sum(x)', output.columns)

    melted_res = pd.DataFrame(
        {
            'Value': [6.0, 6.0],
            'Jackknife CI-lower': [4.0, 4.0],
            'Jackknife CI-upper': [8.0, 8.0],
        },
        index=pd.MultiIndex.from_tuples(
            [('sum(x)', 'u'), ('sum(x)', 'v')], names=['Metric', None]
        ),
    )
    with mock.patch.object(
        m, 'add_display_fn', wraps=m.add_display_fn
    ) as mock_add:
      m.final_compute(melted_res, melted=True)
    self.assertEqual(mock_add.call_args.args[1], [])

  def test_display_simple_metric_split_by(self):
    df = pd.DataFrame({
        'x': np.arange(0, 3, 0.5),
        'cookie': [1, 2, 3, 1, 2, 3],
        'grp': list('AABBAB'),
    })
    m = operations.Jackknife('cookie', metrics.Sum('x'), 0.9)
    res = m.compute_on(df, 'grp')
    output = res.display(return_formatted_df=True)
    expected = pd.DataFrame(
        {
            'Dimensions': [
                (
                    '<div><div><span'
                    ' class="ci-display-dimension">A</span></div></div>'
                ),
                (
                    '<div><div><span'
                    ' class="ci-display-dimension">B</span></div></div>'
                ),
            ],
            'sum(x)': [
                (
                    '<div class="ci-display-cell"><div><span'
                    ' class="ci-display-ratio">2.5000</span><div'
                    ' class="ci-display-flex-line-break"></div><span'
                    ' class="ci-display-ci-range">[-5.3922,'
                    ' 10.3922]</span></div></div>'
                ),
                (
                    '<div class="ci-display-cell"><div><span'
                    ' class="ci-display-ratio">5.0000</span><div'
                    ' class="ci-display-flex-line-break"></div><span'
                    ' class="ci-display-ci-range">[-1.3138,'
                    ' 11.3138]</span></div></div>'
                ),
            ],
        },
    )
    expected.columns.name = 'Metric'
    testing.assert_frame_equal(output, expected)

  def test_display_change(self):
    df = pd.DataFrame({
        'x': [1, 100, 2, 100, 3, 100],
        'cookie': [1, 2, 3, 1, 2, 3],
        'grp': [1, 0] * 3,
    })
    change = metrics.Sum('x') | operations.PercentChange('grp', 1)
    m = operations.Jackknife('cookie', change, 0.9)
    res = m.compute_on(df)
    output = res.display(return_formatted_df=True)
    expected = pd.DataFrame(
        {
            'Dimensions': [
                (
                    '<div><div><span class="ci-display-experiment-id">1</span>'
                    '</div></div>'
                ),
                (
                    '<div><div><span class="ci-display-experiment-id">0</span>'
                    '</div></div>'
                ),
            ],
            'sum(x)': [
                '<div class="ci-display-cell">6</div>',
                (
                    '<div class="ci-display-good-change'
                    ' ci-display-cell"><div>300<div'
                    ' class="ci-display-flex-line-break"></div><span'
                    ' class="ci-display-ratio">4900.00%</span><div'
                    ' class="ci-display-flex-line-break"></div><span'
                    ' class="ci-display-ci-range">[357.80, 9442.20]'
                    ' %</span></div></div>'
                ),
            ],
        },
    )
    expected.columns.name = 'Metric'
    testing.assert_frame_equal(output, expected)

  def test_display_change_split_by(self):
    df = pd.DataFrame({
        'x': list(range(0, 5)) + list(range(1000, 1004)),
        'cookie': [1, 2, 3] * 3,
        'grp': list('AB') * 4 + ['B'],
        'expr': ['foo'] * 5 + ['bar'] * 4,
    })
    change = metrics.Sum('x') | operations.AbsoluteChange('expr', 'foo')
    m = operations.Jackknife('cookie', change, 0.9)
    res = m.compute_on(df, 'grp')
    output = res.display(return_formatted_df=True)
    expected = pd.DataFrame(
        {
            'Dimensions': [
                (
                    '<div><div><span'
                    ' class="ci-display-experiment-id">foo</span><div'
                    ' class="ci-display-flex-line-break"></div><span'
                    ' class="ci-display-dimension">A</span></div></div>'
                ),
                (
                    '<div><div><span'
                    ' class="ci-display-experiment-id">bar</span><div'
                    ' class="ci-display-flex-line-break"></div><span'
                    ' class="ci-display-dimension">A</span></div></div>'
                ),
                (
                    '<div><div><span'
                    ' class="ci-display-experiment-id">foo</span><div'
                    ' class="ci-display-flex-line-break"></div><span'
                    ' class="ci-display-dimension">B</span></div></div>'
                ),
                (
                    '<div><div><span'
                    ' class="ci-display-experiment-id">bar</span><div'
                    ' class="ci-display-flex-line-break"></div><span'
                    ' class="ci-display-dimension">B</span></div></div>'
                ),
            ],
            'sum(x)': [
                '<div class="ci-display-cell">6</div>',
                (
                    '<div class="ci-display-good-change'
                    ' ci-display-cell"><div>1001<div'
                    ' class="ci-display-flex-line-break"></div><span'
                    ' class="ci-display-ratio">995.0000</span><div'
                    ' class="ci-display-flex-line-break"></div><span'
                    ' class="ci-display-ci-range">[988.6862,'
                    ' 1001.3138]</span></div></div>'
                ),
                '<div class="ci-display-cell">4</div>',
                (
                    '<div class="ci-display-cell">'
                    '<div>3005<div class="ci-display-flex-line-break">'
                    '</div><span class="ci-display-ratio">3001.0000</span>'
                    '<div class="ci-display-flex-line-break"></div>'
                    '<span class="ci-display-ci-range">[-380.8246, 6382.8246]'
                    '</span></div></div>'
                ),
            ],
        },
    )
    expected.columns.name = 'Metric'
    testing.assert_frame_equal(output, expected)

  @parameterized.parameters([operations.CUPED, operations.PrePostChange])
  def test_cuped_prepost_multiple_covariates_false_display(self, op):
    df = pd.DataFrame({
        'x': list(range(0, 5)) + list(range(1000, 1004)),
        'y': range(9),
        'cookie': [1, 2, 3] * 3,
        'grp': list('AB') * 4 + ['C'],
        'expr': ['foo'] * 5 + ['bar'] * 4,
    })
    base = [metrics.Sum('x'), metrics.Mean('x')]
    cov = [metrics.Sum('y'), metrics.Mean('y')]
    comp = op(
        'expr',
        'bar',
        base,
        cov,
        'grp',
        multiple_covariates=False,
    )
    jk = operations.Jackknife('cookie', confidence=0.9)

    actual = jk(comp).compute_on(df).display(return_formatted_df=True)
    expected1 = (
        jk(
            op(
                'expr',
                'bar',
                base[0],
                cov[0],
                'grp',
                multiple_covariates=False,
            )
        )
        .compute_on(df)
        .display(return_formatted_df=True)
    )
    expected2 = (
        jk(
            op(
                'expr',
                'bar',
                base[1],
                cov[1],
                'grp',
                multiple_covariates=False,
            )
        )
        .compute_on(df)
        .display(return_formatted_df=True)
    )
    expected = expected1.merge(expected2, on=['Dimensions'])

    testing.assert_frame_equal(actual, expected)

  def test_display_raises_for_duplicate_metric_names(self):
    df = pd.DataFrame({
        'x': list(range(0, 4)),
        'cookie': list(range(0, 4)),
        'grp': list('AABB'),
    })
    with self.assertRaises(ValueError) as cm:
      (
          metrics.MetricList((metrics.Sum('x'), metrics.Sum('x', where='x>0')))
          | operations.PercentChange('grp', 'A')
          | operations.Jackknife('cookie', confidence=0.9)
      ).compute_on(df).display()
    self.assertEqual(
        str(cm.exception),
        "Duplicate columns found: Index(['sum(x)', 'sum(x)'],"
        " dtype='object'). You likely have duplicate names in your Metrics."
        ' This is a common error when you have different filters on the same'
        ' Metric. Please give Metrics different names.',
    )

  @parameterized.product(base=['ln', 'log10'], melted=[True, False])
  def test_display_log_transformed_percent_change(self, base, melted):
    df = pd.DataFrame({
        'x': list(range(8, 13)) + list(range(98, 103)),
        'grp': list('A' * 5 + 'B' * 5),
        'unit': list(range(5)) * 2,
    })
    m = (
        metrics.Mean('x')
        | operations.LogTransform(base=base)
        | operations.AbsoluteChange('grp', 'A')
        | operations.Jackknife('unit', confidence=0.9)
        | operations.ExponentialPercentTransform(base=base)
    )

    # Test args and kwargs are still working in the same way.
    actual = m.compute_on(df, melted=melted)
    actual = actual.display(False, return_formatted_df=True)
    expected = (
        metrics.Mean('x')
        | operations.PercentChange('grp', 'A', include_base=True)
        | operations.Jackknife('unit', confidence=0.9)
    ).compute_on(df).display(False, return_formatted_df=True)
    expected.iloc[1, 1] = expected.iloc[1, 1].replace(
        '[763.98, 1036.02]', '[773.02, 1045.45]'
    )
    testing.assert_frame_equal(actual, expected)

  @parameterized.product(base=['ln', 'log10'], melted=[True, False])
  def test_display_log_transformed_percent_change_split_by(self, base, melted):
    df = pd.DataFrame({
        'x': np.random.random(10).round(5),
        'grp': list('A' * 5 + 'B' * 5),
        'grp2': list('AB') * 5,
        'unit': list(range(5)) * 2,
    })
    m = (
        metrics.Mean('x')
        | operations.LogTransform(base=base)
        | operations.AbsoluteChange('grp', 'A')
        | operations.Jackknife('unit', confidence=0.9)
        | operations.ExponentialPercentTransform(base=base)
    )

    expected = m.compute_on(df, 'grp2', melted=melted).display(
        False, return_formatted_df=True
    )
    actual1 = m.compute_on(df[df.grp2 == 'A'], melted=melted).display(
        False, return_formatted_df=True
    )
    actual2 = m.compute_on(df[df.grp2 == 'B'], melted=melted).display(
        False, return_formatted_df=True
    )
    actual1['grp2'] = '<div>A</div>'
    actual2['grp2'] = '<div>B</div>'
    actual = pd.concat([actual1, actual2])
    actual = actual[expected.columns]
    actual.index = range(4)

    testing.assert_frame_equal(actual, expected)

  def test_display_log_transformed_percent_change_metric_list(self):
    df = pd.DataFrame({
        'x': list(range(8, 13)) + list(range(98, 103)),
        'grp': list('A' * 5 + 'B' * 5),
        'unit': list(range(5)) * 2,
    })
    metric = metrics.MetricList((metrics.Mean('x'), metrics.Sum('x')))
    m = (
        metric
        | operations.LogTransform()
        | operations.AbsoluteChange('grp', 'A')
        | operations.Jackknife('unit', confidence=0.9)
        | operations.ExponentialPercentTransform()
    )

    actual = m.compute_on(df)
    actual = actual.display(return_formatted_df=True)
    log_pct = operations.LogTransformedPercentChangeWithCI(
        'grp', 'A', 'unit', 0.9
    )
    expected1 = (
        log_pct(metrics.Mean('x'))
        .compute_on(df)
        .display(return_formatted_df=True)
    )
    expected2 = (
        log_pct(metrics.Sum('x'))
        .compute_on(df)
        .display(return_formatted_df=True)
    )
    expected = (
        expected1.set_index('Dimensions')
        .join(expected2.set_index('Dimensions'))
        .reset_index()
    )
    testing.assert_frame_equal(actual, expected)

  def test_display_log_transformed_percent_change_with_ci(self):
    df = pd.DataFrame({
        'x': np.random.random(10).round(3),
        'grp': list('A' * 5 + 'B' * 5),
        'unit': list(range(5)) * 2,
    })
    m = metrics.Sum('x') | operations.LogTransformedPercentChangeWithCI(
        'grp', 'A', 'unit', 0.9
    )

    actual = m.compute_on(df).display(return_formatted_df=True)
    expected = (
        metrics.Sum('x')
        | operations.LogTransform()
        | operations.AbsoluteChange('grp', 'A')
        | operations.Jackknife('unit', confidence=0.9)
        | operations.ExponentialPercentTransform()
    ).compute_on(df).display(return_formatted_df=True)

    testing.assert_frame_equal(actual, expected)

  def test_display_log_transformed_percent_change_with_ci_split_by(self):
    df = pd.DataFrame({
        'x': np.random.random(10).round(3),
        'grp': list('A' * 5 + 'B' * 5),
        'grp2': list('AB') * 5,
        'unit': list(range(5)) * 2,
    })
    m = metrics.Sum('x') | operations.LogTransformedPercentChangeWithCI(
        'grp', 'A', 'unit', 0.9
    )
    actual = m.compute_on(df, 'grp2').display(return_formatted_df=True)
    expected = (
        metrics.Sum('x')
        | operations.LogTransform()
        | operations.AbsoluteChange('grp', 'A')
        | operations.Jackknife('unit', confidence=0.9)
        | operations.ExponentialPercentTransform()
    ).compute_on(df, 'grp2').display(return_formatted_df=True)

    testing.assert_frame_equal(actual, expected)


class BootstrapTests(parameterized.TestCase):
  n = 100
  x = np.arange(0, 3, 0.5)
  df = pd.DataFrame({'x': x, 'grp': ['A'] * 3 + ['B'] * 3})
  metric = metrics.MetricList((metrics.Sum('x'), metrics.Count('x')))
  bootstrap_no_unit = operations.Bootstrap(None, metric, n)
  bootstrap_no_unit_no_opt = operations.Bootstrap(
      None, metric, n, enable_optimization=False
  )
  bootstrap_unit = operations.Bootstrap('unit', metric, n)
  bootstrap_unit_no_opt = operations.Bootstrap(
      'unit', metric, n, enable_optimization=False
  )

  def test_get_samples(self):
    m = operations.Bootstrap(None, metrics.Sum('x'), 2)
    output = [s[1] for s in m.get_samples(self.df, [])]
    self.assertLen(output, 2)
    for s in output:
      self.assertLen(s, len(self.df))

  def test_get_samples_splitby(self):
    m = operations.Bootstrap(None, metrics.Sum('x'), 2)
    output = [s[1] for s in m.get_samples(self.df, ['grp'])]
    self.assertLen(output, 2)
    expected = self.df.groupby('grp').size()
    for s in output:
      testing.assert_series_equal(s.groupby('grp').size(), expected)

  def test_get_samples_with_unit(self):
    m = operations.Bootstrap('grp', metrics.Sum('x'), 20)
    output = [s[1] for s in m.get_samples(self.df, [])]
    self.assertLen(output, 20)
    grp_cts = self.df.groupby('grp').size()
    for s in output:
      if s is not None:
        self.assertEqual(
            [2], (s.groupby('grp').size() / grp_cts).sum(numeric_only=True)
        )

  def test_get_samples_with_unit_splitby(self):
    df = pd.DataFrame({
        'x': range(10),
        'grp': ['A'] * 2 + ['B'] * 3 + ['C'] * 4 + ['D'],
        'grp2': ['foo'] * 5 + ['bar'] * 5,
    })
    m = operations.Bootstrap('grp', metrics.Sum('x'), 10)
    output = [s[1] for s in m.get_samples(df, ['grp2'])]
    self.assertLen(output, 10)
    grp_cts = df.groupby(['grp2', 'grp']).size()
    for s in output:
      s = s.groupby(['grp2', 'grp']).size()
      self.assertEqual(
          [2], (s / grp_cts).groupby(['grp2']).sum(numeric_only=True).unique()
      )

  def test_bootstrap_no_unit(self):
    np.random.seed(42)
    unmelted = self.bootstrap_no_unit.compute_on(self.df)

    np.random.seed(42)
    estimates = []
    for _ in range(self.n):
      buckets_sampled = np.random.choice(range(len(self.x)), size=len(self.x))
      sample = self.df.iloc[buckets_sampled]
      res = metrics.Sum('x').compute_on(sample, return_dataframe=False)
      estimates.append(res)
    std_sumx = np.std(estimates, ddof=1)

    expected = pd.DataFrame(
        [[7.5, std_sumx, 6.0, 0.0]],
        columns=pd.MultiIndex.from_product(
            [['sum(x)', 'count(x)'], ['Value', 'Bootstrap SE']],
            names=['Metric', None],
        ),
    )
    testing.assert_frame_equal(unmelted, expected)

    np.random.seed(42)
    melted = self.bootstrap_no_unit.compute_on(self.df, melted=True)
    expected = pd.DataFrame(
        data={'Value': [7.5, 6.0], 'Bootstrap SE': [std_sumx, 0.0]},
        columns=['Value', 'Bootstrap SE'],
        index=['sum(x)', 'count(x)'],
    )
    expected.index.name = 'Metric'
    testing.assert_frame_equal(melted, expected)

  @parameterized.named_parameters(*PRECOMPUTABLE_METRICS_BS)
  def test_bootstrap_unit(self, m):
    df = pd.DataFrame({
        'x': np.random.rand(6),
        'y': np.random.rand(6),
        'w': np.random.rand(6),
        'w2': np.random.randint(1, 10, size=6),
        'unit': ['A', 'A', 'B', 'C', 'C', 'C'],
    })
    bootstrap_unit = operations.Bootstrap('unit', m, 5)
    bootstrap_unit_no_opt = operations.Bootstrap(
        'unit', m, 5, enable_optimization=False
    )
    np.random.seed(42)
    with mock.patch.object(
        operations.Bootstrap,
        'get_samples',
        spy_decorator(operations.Bootstrap.get_samples),
    ) as mock_fn_opt:
      output1 = bootstrap_unit.compute_on(df)
    np.random.seed(42)
    with mock.patch.object(
        operations.Bootstrap,
        'get_samples',
        spy_decorator(operations.Bootstrap.get_samples),
    ) as mock_fn_no_opt:
      output2 = bootstrap_unit_no_opt.compute_on(df)

    np.random.seed(42)
    estimates = []
    for _ in range(5):
      buckets_sampled = np.random.choice(['A', 'B', 'C'], size=3)
      sample = pd.concat(df[df['unit'] == b] for b in buckets_sampled)
      res = m.compute_on(sample, return_dataframe=False)
      estimates.append(res)
    std = np.std(estimates, ddof=1)
    expected = pd.DataFrame(
        [[m.compute_on(df, return_dataframe=False), std]],
        columns=pd.MultiIndex.from_product(
            [[m.name], ['Value', 'Bootstrap SE']], names=['Metric', None]
        ),
    ).astype(float)

    testing.assert_frame_equal(output1, expected)
    mock_fn_opt.mock.assert_called_once()
    self.assertLen(mock_fn_opt.mock.call_args[0][0], 3)
    testing.assert_frame_equal(output2, expected)
    mock_fn_no_opt.mock.assert_called_once()
    self.assertIs(mock_fn_no_opt.mock.call_args[0][0], df)

  @parameterized.named_parameters(*PRECOMPUTABLE_METRICS_BS)
  def test_bootstrap_unit_opt_splitby(self, m):
    m = copy.deepcopy(m)
    m.where = 'unit != 0'
    n = 8
    df = pd.DataFrame({
        'x': np.random.rand(n),
        'y': np.random.rand(n),
        'w': np.random.rand(n),
        'w2': np.random.randint(1, 10, size=n),
        'unit': [0, 1, 1, 2, 2, 2, 2, 2],
        'grp': [1, 2] * 4,
    })
    bootstrap_unit = operations.Bootstrap('unit', m, 5)
    with mock.patch.object(
        operations.Bootstrap,
        'get_samples',
        spy_decorator(operations.Bootstrap.get_samples),
    ) as mock_fn_opt:
      bootstrap_unit.compute_on(df, 'grp')

    mock_fn_opt.mock.assert_called_once()
    self.assertLen(mock_fn_opt.mock.call_args[0][0], 5)

  @parameterized.named_parameters(*PRECOMPUTABLE_METRICS_BS)
  def test_bootstrap_unit_root_filter(self, m):
    n = 8
    df = pd.DataFrame({
        'x': np.random.rand(n),
        'y': np.random.rand(n),
        'w': np.random.rand(n),
        'w2': np.random.randint(1, 10, size=n),
        'unit': [0, 0, 1, 2, 2, 2, 2, 2],
        'grp': [1, 2] * 4,
    })
    bootstrap_unit = operations.Bootstrap('unit', m, 5, 0.9, where='unit!=0')
    bootstrap_unit_no_opt = operations.Bootstrap(
        'unit', m, 5, 0.9, False, where='unit!=0'
    )
    np.random.seed(42)
    with mock.patch.object(
        operations.Bootstrap,
        'get_samples',
        spy_decorator(operations.Bootstrap.get_samples),
    ) as mock_fn_opt:
      output = bootstrap_unit.compute_on(df, 'grp').display(
          return_formatted_df=True
      )
    np.random.seed(42)
    expected = bootstrap_unit_no_opt.compute_on(df, 'grp').display(
        return_formatted_df=True
    )

    mock_fn_opt.mock.assert_called_once()
    self.assertLen(mock_fn_opt.mock.call_args[0][0], 3)
    testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*PRECOMPUTABLE_OPERATIONS)
  def test_bootstrap_unit_opt_on_operation_filter(self, m):
    m = copy.deepcopy(m)
    if not m.children:
      m = m(metrics.Ratio('x', 'y'))
    m.where = 'unit != 0'
    n = 40
    df = pd.DataFrame({
        'x': np.random.rand(n),
        'y': np.random.rand(n),
        'w': np.random.rand(n),
        'w2': np.random.randint(1, 10, size=n),
        'unit': np.random.choice(range(3), n),
        'grp': np.random.choice(range(4), n),
        'cookie': np.random.choice(range(5), n),
    })
    bootstrap_unit = operations.Bootstrap('unit', m, 5)
    with mock.patch.object(
        operations.Bootstrap,
        'get_samples',
        spy_decorator(operations.Bootstrap.get_samples),
    ) as mock_fn_opt:
      bootstrap_unit.compute_on(df)
    preaggregated = mock_fn_opt.mock.call_args[0][0]

    split_by = list(utils.get_extra_split_by(m)) + ['unit']
    self.assertLen(preaggregated, df[split_by].apply(tuple, 1).nunique())
    self.assertTrue(
        preaggregated[preaggregated.unit == 0]
        .drop(columns=split_by)
        .isnull()
        .all()
        .all()
    )

  @parameterized.named_parameters(*PRECOMPUTABLE_OPERATIONS)
  def test_bootstrap_unit_opt_on_operation_leaf_filter(self, m):
    m = copy.deepcopy(m)
    if not m.children:
      m = m(metrics.Ratio('x', 'y'))
    m.children[0].where = 'unit != 0'
    n = 40
    df = pd.DataFrame({
        'x': np.random.rand(n),
        'y': np.random.rand(n),
        'w': np.random.rand(n),
        'w2': np.random.randint(1, 10, size=n),
        'unit': np.random.choice(range(3), n),
        'grp': np.random.choice(range(4), n),
        'cookie': np.random.choice(range(5), n),
    })
    bootstrap_unit = operations.Bootstrap('unit', m, 5)
    with mock.patch.object(
        operations.Bootstrap,
        'get_samples',
        spy_decorator(operations.Bootstrap.get_samples),
    ) as mock_fn_opt:
      bootstrap_unit.compute_on(df)
    preaggregated = mock_fn_opt.mock.call_args[0][0]

    split_by = list(utils.get_extra_split_by(m)) + ['unit']
    self.assertLen(preaggregated, df[split_by].apply(tuple, 1).nunique())
    self.assertTrue(
        preaggregated[preaggregated.unit == 0]
        .drop(columns=split_by)
        .isnull()
        .all()
        .all()
    )

  def test_bootstrap_unit_cache_across_samples(self):
    df = pd.DataFrame({
        'x': range(4),
        'unit': [0, 0, 1, 1],
        'grp': [0, 1] * 2,
    })
    SUM_COMPUTE_THROUGH.mock.reset_mock()
    bootstrap_unit = operations.Bootstrap(
        'unit', operations.AbsoluteChange('grp', 0, metrics.Sum('x')), 5
    )
    with mock.patch.object(
        metrics.Sum,
        'compute_through',
        spy_decorator(metrics.Sum.compute_through),
    ) as mock_fn_opt:
      bootstrap_unit.compute_on(df)
    # The additional two calls are for precomputation and point estimate.
    self.assertLess(mock_fn_opt.mock.call_count, 7)

  def test_bootstrap_no_unit_splitby(self):
    np.random.seed(42)
    unmelted = self.bootstrap_no_unit.compute_on(self.df, 'grp')

    np.random.seed(42)
    expected = []
    grps = ['A', 'B']
    for g in grps:
      expected.append(
          self.bootstrap_no_unit.compute_on(self.df[self.df.grp == g])
      )
    expected = pd.concat(expected, keys=grps, names=['grp'])
    expected = expected.droplevel(-1)  # empty level
    testing.assert_frame_equal(unmelted, expected, rtol=0.04)

    np.random.seed(42)
    melted = self.bootstrap_no_unit.compute_on(self.df, 'grp', melted=True)
    testing.assert_frame_equal(melted, utils.melt(expected), rtol=0.04)

  def test_bootstrap_splitby_multiple(self):
    df = pd.concat([self.df, self.df], keys=['foo', 'bar'], names=['grp0'])
    output = operations.Bootstrap(None, self.metric, self.n, 0.9).compute_on(
        df, ['grp0', 'grp']
    )
    self.assertEqual(output.index.names, ['grp0', 'grp'])
    output.display()  # Check display() runs.

  def test_bootstrap_no_unit_where(self):
    df = pd.DataFrame({'x': range(1, 7), 'grp': ['B'] * 3 + ['A'] * 3})
    metric = operations.Bootstrap(
        None, metrics.Sum('x'), self.n, where='grp == "A"'
    )
    metric_no_filter = operations.Bootstrap(None, metrics.Sum('x'), self.n)
    np.random.seed(42)
    output = metric.compute_on(df)
    np.random.seed(42)
    expected = metric_no_filter.compute_on(df[df.grp == 'A'])
    testing.assert_frame_equal(output, expected)

  @parameterized.parameters(['std', 'percentile'])
  def test_confidence(self, ci_method):
    np.random.seed(42)
    melted = operations.Bootstrap(
        None, self.metric, self.n, 0.9, ci_method=ci_method
    ).compute_on(self.df, melted=True)
    np.random.seed(42)
    expected = self.bootstrap_no_unit.compute_on(self.df, melted=True)

    if ci_method == 'std':
      multiplier = stats.norm.ppf((1 + 0.9) / 2)
      lower_ci = expected['Value'] - multiplier * expected['Bootstrap SE']
      upper_ci = expected['Value'] + multiplier * expected['Bootstrap SE']
    else:
      np.random.seed(42)
      estimates = []
      for _ in range(self.n):
        buckets_sampled = np.random.choice(range(len(self.x)), size=len(self.x))
        sample = self.df.iloc[buckets_sampled]
        res = self.metric.compute_on(sample, return_dataframe=False)
        estimates.append(res)

      # calculate percentile directly here
      q_lower = (1 - 0.9) / 2 * 100
      q_upper = (1 + 0.9) / 2 * 100
      lower_ci = [
          np.percentile([e[0] for e in estimates], q_lower),
          np.percentile([e[1] for e in estimates], q_lower),
      ]
      upper_ci = [
          np.percentile([e[0] for e in estimates], q_upper),
          np.percentile([e[1] for e in estimates], q_upper),
      ]

    expected['Bootstrap CI-lower'] = lower_ci
    expected['Bootstrap CI-upper'] = upper_ci

    expected.drop('Bootstrap SE', axis=1, inplace=True)
    testing.assert_frame_equal(melted, expected, rtol=0.1)
    melted.display()  # Check display() runs.

    np.random.seed(42)
    unmelted = operations.Bootstrap(
        None, self.metric, self.n, 0.9, ci_method=ci_method
    ).compute_on(self.df)
    expected = pd.DataFrame(
        [
            list(melted.loc['sum(x)'].values)
            + list(melted.loc['count(x)'].values)
        ],
        columns=pd.MultiIndex.from_product(
            [
                ['sum(x)', 'count(x)'],
                ['Value', 'Bootstrap CI-lower', 'Bootstrap CI-upper'],
            ],
            names=['Metric', None],
        ),
    )
    testing.assert_frame_equal(unmelted, expected, rtol=0.1)
    unmelted.display()  # Check display() runs.

  def test_unequal_index_broacasting(self):
    df = pd.DataFrame({
        'x': range(6),
        'grp': ['A'] * 3 + ['B'] * 3,
        'cookie': [1, 2, 3, 1, 2, 3],
    })
    s = metrics.Sum('x')
    pct = operations.PercentChange('grp', 'A', s)
    m = operations.Bootstrap('cookie', s * pct, 10, 0.9)
    m_no_opt = operations.Bootstrap('cookie', s * pct, 10, 0.9, False)

    np.random.seed(0)
    output = m.compute_on(df, melted=True)
    output_pt_est = output['Value']
    expected_pt_est = pct.compute_on(df, melted=True).iloc[:, 0] * df.x.sum(
        numeric_only=True
    )
    expected_pt_est.index = expected_pt_est.index.set_levels(
        ['sum(x) * sum(x) Percent Change'], level=0
    )
    output_html = output.display(return_formatted_df=True)
    np.random.seed(0)
    expected_html = m_no_opt.compute_on(df).display(return_formatted_df=True)

    testing.assert_series_equal(expected_pt_est, output_pt_est)
    testing.assert_frame_equal(output_html, expected_html)
    self.assertTrue(m.can_precompute())

  @parameterized.parameters(['std', 'percentile'])
  def test_slicing(self, ci_method):
    df = pd.DataFrame({
        'x': range(10),
        'grp': ['A'] * 5 + ['B'] * 5,
    })
    m = operations.Bootstrap(
        None,
        metrics.Mean('x'),
        n_replicates=20,
        confidence=0.9,
        ci_method=ci_method,
    )
    res = m.compute_on(df, 'grp')

    self.assertIn('grp', res.index.names)
    self.assertLen(res, 2)
    self.assertIn(('mean(x)', 'Value'), res.columns)

  @parameterized.parameters(['std', 'percentile'])
  def test_display(self, ci_method):
    df = pd.DataFrame({
        'x': range(10),
        'grp': ['A'] * 5 + ['B'] * 5,
    })
    np.random.seed(0)
    m = operations.Bootstrap(
        None,
        metrics.Mean('x'),
        n_replicates=10,
        confidence=0.9,
        ci_method=ci_method,
    )
    res = m.compute_on(df, 'grp')
    output = res.display(return_formatted_df=True)
    # A better way to test display() output than hardcoding raw HTML is to
    # verify that the generated HTML contains the expected CSS classes and
    # point estimate values, rather than asserting the exact string match.
    self.assertIn('Dimensions', output.columns)
    self.assertIn('mean(x)', output.columns)
    html_a = output.loc[output['Dimensions'].str.contains('A'), 'mean(x)'].iloc[
        0
    ]
    self.assertIn('ci-display-cell', html_a)
    self.assertIn('2.0000', html_a)  # mean of 0, 1, 2, 3, 4 is 2.0

  @parameterized.product(
      unit=[None, 'unit'], ci_method=['std', 'percentile']
  )
  def test_display_log_transformed_percent_change(self, unit, ci_method):
    df = pd.DataFrame({
        'x': range(8),
        'grp': ['A'] * 4 + ['B'] * 4,
        'unit': [1, 2] * 4,
    })
    bt = operations.Bootstrap(
        unit, n_replicates=5, confidence=0.9, ci_method=ci_method
    )
    m = (
        metrics.Mean('x')
        | operations.LogTransform()
        | operations.AbsoluteChange('grp', 'A')
        | bt
        | operations.ExponentialPercentTransform()
    )
    actual = m.compute_on(df)

    expected = (
        metrics.Mean('x') | operations.PercentChange('grp', 'A') | bt
    ).compute_on(df)
    actual_preagg_df = actual.display(return_pre_agg_df=True)
    actual_formatted_df = actual.display(return_formatted_df=True)
    expected_preagg_df = expected.display(return_pre_agg_df=True)
    expected_formatted_df = expected.display(return_formatted_df=True)
    expected_formatted_df.iloc[1, 1] = actual_formatted_df.iloc[1, 1]

    # test that actual and expected only differ on confidence interval
    testing.assert_series_equal(
        actual_preagg_df.iloc[:, 0], expected_preagg_df.iloc[:, 0]
    )
    testing.assert_series_equal(
        actual_preagg_df.iloc[0, 1:2], expected_preagg_df.iloc[0, 1:2]
    )
    self.assertAlmostEqual(
        actual_preagg_df.iloc[1, 1][0], expected_preagg_df.iloc[1, 1][0]
    )
    self.assertAlmostEqual(
        actual_preagg_df.iloc[1, 1][1], expected_preagg_df.iloc[1, 1][1]
    )
    testing.assert_frame_equal(actual_formatted_df, expected_formatted_df)

  @parameterized.parameters(['std', 'percentile'])
  def test_multiple_metrics(self, ci_method):
    df = pd.DataFrame({'x': range(10)})
    m = metrics.MetricList((metrics.Mean('x'), metrics.Sum('x')))
    bs = operations.Bootstrap(
        None, m, n_replicates=20, confidence=0.9, ci_method=ci_method
    )
    res = bs.compute_on(df)

    self.assertIn(('mean(x)', 'Value'), res.columns)
    self.assertIn(('sum(x)', 'Value'), res.columns)

    self.assertIn(('mean(x)', 'Bootstrap CI-lower'), res.columns)
    self.assertIn(('sum(x)', 'Bootstrap CI-lower'), res.columns)

  def test_integration(self):
    change = metrics.Sum('x') | operations.AbsoluteChange('grp', 'A')
    m = change | operations.Bootstrap(None, n_replicates=self.n)
    np.random.seed(42)
    output = m.compute_on(self.df, melted=True)
    np.random.seed(42)
    estimates = []
    for _ in range(self.n):
      buckets_sampled = np.random.choice(range(len(self.x)), size=len(self.x))
      sample = self.df.iloc[buckets_sampled]
      try:  # Some sampls might not have any grp 'A' rows.
        res = change.compute_on(sample)
        estimates.append(res.iloc[0, 0])
      except:  # pylint: disable=bare-except
        continue
    std = np.std(estimates, ddof=1)

    expected = pd.DataFrame(
        [['sum(x) Absolute Change', 'B', 4.5, std]],
        columns=['Metric', 'grp', 'Value', 'Bootstrap SE'],
    )
    expected.set_index(['Metric', 'grp'], inplace=True)
    testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(
      ('bootstrap', operations.Bootstrap),
      ('poisson_bootstrap', operations.PoissonBootstrap),
  )
  def test_bootstrap_uses_normal_ci(self, cls):
    op = cls(None, metrics.Sum('x'), n_replicates=3, confidence=0.95)
    lower, upper = op.get_ci_width(2.0, dof=2)
    expected = 2.0 * stats.norm.ppf(0.975)
    self.assertAlmostEqual(lower, expected)
    self.assertAlmostEqual(upper, expected)


class PoissonBootstrapTests(parameterized.TestCase):

  @parameterized.product(
      split_by=[[], ['grp2'], ('grp2', 'grp3')],
      ci_method=['std', 'percentile'],
  )
  def test_runs(self, split_by, ci_method):
    df = pd.DataFrame({
        'x': range(6),
        'grp': range(6),
        'grp2': [0] * 3 + [1] * 3,
        'grp3': [0, 1, 2] * 2,
    })
    m = metrics.MetricList([
        metrics.Sum('x'),
        metrics.Count('x'),
        metrics.Max('x'),
        metrics.Min('x'),
    ])
    m1 = operations.PoissonBootstrap('grp', m, 5, 0.9, ci_method=ci_method)
    m2 = operations.PoissonBootstrap(
        'grp', m, 5, 0.9, False, ci_method=ci_method
    )
    m3 = operations.PoissonBootstrap(None, m, 5, 0.9, ci_method=ci_method)
    np.random.seed(0)
    res1 = m1.compute_on(df, split_by).display(return_formatted_df=True)
    np.random.seed(0)
    res2 = m2.compute_on(df, split_by).display(return_formatted_df=True)
    np.random.seed(0)
    res3 = m3.compute_on(df, split_by).display(return_formatted_df=True)
    testing.assert_frame_equal(res1, res2)
    testing.assert_frame_equal(res2, res3)

  @parameterized.product(
      split_by=[[], ['grp2'], ('grp2', 'grp3')],
      ci_method=['std', 'percentile'],
  )
  def test_each_unit_has_one_row(self, split_by, ci_method):
    df = pd.DataFrame({
        'x': range(6),
        'grp': range(6),
        'grp2': [0] * 3 + [1] * 3,
        'grp3': [0, 1, 2] * 2,
        'grp4': [0, 1] * 3,
    })
    m = metrics.MetricList([
        metrics.Sum('x'),
        metrics.Count('x'),
        metrics.Max('x'),
        metrics.Min('x'),
    ])
    m = operations.AbsoluteChange('grp4', 1, m)
    m1 = operations.PoissonBootstrap('grp', m, 5, 0.9, ci_method=ci_method)
    m2 = operations.PoissonBootstrap(None, m, 5, 0.9, ci_method=ci_method)
    np.random.seed(0)
    res1 = m1.compute_on(df, split_by).display(return_formatted_df=True)
    np.random.seed(0)
    res2 = m2.compute_on(df, split_by).display(return_formatted_df=True)
    testing.assert_frame_equal(res1, res2)

  @parameterized.product(
      split_by=[[], ['grp2'], ('grp2', 'grp3')],
      ci_method=['std', 'percentile'],
  )
  def test_each_unit_has_multiple_rows(self, split_by, ci_method):
    df = pd.DataFrame({
        'x': range(6),
        'grp': [0] * 3 + [1] * 3,
        'grp2': [0, 1] * 3,
        'grp3': [0, 1] * 3,
        'grp4': [0, 1, 2] * 2,
    })
    m = metrics.MetricList([
        metrics.Sum('x'),
        metrics.Count('x'),
        metrics.Max('x'),
        metrics.Min('x'),
    ])
    m = operations.AbsoluteChange('grp4', 0, m)
    m1 = operations.PoissonBootstrap('grp', m, 5, 0.9, ci_method=ci_method)
    m2 = operations.PoissonBootstrap(
        'grp', m, 5, 0.9, False, ci_method=ci_method
    )
    np.random.seed(0)
    res1 = m1.compute_on(df, split_by).display(return_formatted_df=True)
    np.random.seed(0)
    res2 = m2.compute_on(df, split_by).display(return_formatted_df=True)
    testing.assert_frame_equal(res1, res2)

  @parameterized.parameters(['std', 'percentile'])
  def test_confidence(self, ci_method):
    np.random.seed(42)
    n = 100
    x = np.arange(0, 3, 0.5)
    df = pd.DataFrame({'x': x, 'grp': ['A'] * 3 + ['B'] * 3})
    metric = metrics.MetricList((metrics.Sum('x'), metrics.Count('x')))
    bootstrap_no_unit = operations.PoissonBootstrap(None, metric, n)

    melted = operations.PoissonBootstrap(
        None, metric, n, 0.9, ci_method=ci_method
    ).compute_on(df, melted=True)
    np.random.seed(42)
    expected = bootstrap_no_unit.compute_on(df, melted=True)

    if ci_method == 'std':
      multiplier = stats.norm.ppf((1 + 0.9) / 2)
      lower_ci = (
          expected['Value'] - multiplier * expected['Poisson Bootstrap SE']
      )
      upper_ci = (
          expected['Value'] + multiplier * expected['Poisson Bootstrap SE']
      )
    else:
      np.random.seed(42)
      estimates = []
      for _ in range(n):
        weights = np.random.poisson(size=len(x))
        sample = df.iloc[np.arange(len(x)).repeat(weights)]
        res = metric.compute_on(sample, return_dataframe=False)
        estimates.append(res)

      # calculate percentile directly here
      q_lower = (1 - 0.9) / 2 * 100
      q_upper = (1 + 0.9) / 2 * 100
      lower_ci = [
          np.percentile([e[0] for e in estimates], q_lower),
          np.percentile([e[1] for e in estimates], q_lower),
      ]
      upper_ci = [
          np.percentile([e[0] for e in estimates], q_upper),
          np.percentile([e[1] for e in estimates], q_upper),
      ]

    expected['Poisson Bootstrap CI-lower'] = lower_ci
    expected['Poisson Bootstrap CI-upper'] = upper_ci

    expected.drop('Poisson Bootstrap SE', axis=1, inplace=True)
    testing.assert_frame_equal(melted, expected, rtol=0.1)
    melted.display()  # Check display() runs.

    np.random.seed(42)
    unmelted = operations.PoissonBootstrap(
        None, metric, n, 0.9, ci_method=ci_method
    ).compute_on(df)
    expected = pd.DataFrame(
        [
            list(melted.loc['sum(x)'].values)
            + list(melted.loc['count(x)'].values)
        ],
        columns=pd.MultiIndex.from_product(
            [
                ['sum(x)', 'count(x)'],
                [
                    'Value',
                    'Poisson Bootstrap CI-lower',
                    'Poisson Bootstrap CI-upper',
                ],
            ],
            names=['Metric', None],
        ),
    )
    testing.assert_frame_equal(unmelted, expected, rtol=0.1)
    unmelted.display()  # Check display() runs.

  def test_get_samples_with_unit(self):
    x = range(6)
    df = pd.DataFrame({'x': x, 'grp': ['A'] * 3 + ['B'] * 3})
    m = operations.PoissonBootstrap(
        'grp', metrics.Sum('x'), 20, enable_optimization=False
    )
    output = [s[1] for s in m.get_samples(df, [])]
    grp_cts = df.groupby('grp').size()
    for s in output:
      if s is not None:
        self.assertTrue(
            (s.groupby('grp').size() / grp_cts)
            .sum(numeric_only=True)
            .is_integer()
        )

  @parameterized.parameters([True, False])
  def test_poissonbootstrap_unit_cache_across_samples(self, enable_opt):
    np.random.seed(0)
    df = pd.DataFrame({
        'x': range(4),
        'unit': [0, 0, 1, 1],
        'grp': [0, 1] * 2,
    })
    SUM_COMPUTE_THROUGH.mock.reset_mock()
    m = operations.PoissonBootstrap(
        'unit',
        operations.AbsoluteChange('grp', 0, metrics.Sum('x')),
        5,
        enable_optimization=enable_opt,
    )
    with mock.patch.object(
        metrics.Sum,
        'compute_through',
        spy_decorator(metrics.Sum.compute_through),
    ) as mock_fn_opt:
      m.compute_on(df)
    # The additional two calls are for precomputation and point estimate.
    self.assertLess(mock_fn_opt.mock.call_count, 7)


OPERATIONS = SIMPLE_OPERATIONS + [
    ('Distribution multiple over', operations.Distribution(['grp', 'grp4'])),
    (
        'CumulativeDistribution descending',
        operations.CumulativeDistribution('grp', ascending=False),
    ),
    (
        'CumulativeDistribution with order',
        operations.CumulativeDistribution(
            'grp', order=(1, 0, 2), ascending=False
        ),
    ),
    (
        'CumulativeDistribution multiple over',
        operations.CumulativeDistribution(['grp', 'grp4']),
    ),
    (
        'PercentChange include base',
        operations.PercentChange('grp', 1, include_base=True),
    ),
    (
        'PercentChange multiple conditions',
        operations.PercentChange(['grp', 'grp4'], (0, 'a')),
    ),
    (
        'AbsoluteChange include base',
        operations.AbsoluteChange('grp', 1, include_base=True),
    ),
    (
        'AbsoluteChange multiple conditions',
        operations.AbsoluteChange(['grp', 'grp4'], (0, 'a')),
    ),
    ('CUPED', operations.CUPED('grp', 0, stratified_by='grp4')),
    ('PrePost', operations.PrePostChange('grp', 0, stratified_by='grp4')),
    ('MH', operations.MH('grp', 0, 'grp4')),
    (
        'MH multiple conditions',
        operations.MH(['grp', 'grp4'], (0, 'b'), 'grp3'),
    ),
]
OPERATIONS_AND_JACKKNIFE = OPERATIONS + [
    ('Jackknife no confidence', operations.Jackknife('cookie')),
    (
        'Jackknife with confidence',
        operations.Jackknife('cookie', confidence=0.9),
    ),
]
ALL_OPERATIONS = OPERATIONS_AND_JACKKNIFE + [
    (
        'Bootstrap no unit no confidence',
        operations.Bootstrap(None, n_replicates=5),
    ),
    (
        'Bootstrap with unit no confidence',
        operations.Bootstrap('grp', n_replicates=5),
    ),
    (
        'Bootstrap no unit',
        operations.Bootstrap(None, confidence=0.9, n_replicates=5),
    ),
    (
        'Bootstrap with unit',
        operations.Bootstrap('grp', confidence=0.9, n_replicates=5),
    ),
    (
        'PoissonBootstrap no unit no confidence',
        operations.PoissonBootstrap(None, n_replicates=5),
    ),
    (
        'PoissonBootstrap with unit no confidence',
        operations.PoissonBootstrap('grp', n_replicates=5),
    ),
    (
        'PoissonBootstrap no unit',
        operations.PoissonBootstrap(None, confidence=0.9, n_replicates=5),
    ),
    (
        'PoissonBootstrap with unit',
        operations.PoissonBootstrap('grp', confidence=0.9, n_replicates=5),
    ),
]


def set_up_metric(m):
  m = copy.deepcopy(m)
  if not m.children:
    if isinstance(m, (operations.CUPED, operations.PrePostChange)):
      m = m(
          metrics.MetricList((
              metrics.Ratio('x', 'y'),
              metrics.MetricList((metrics.Ratio('y', 'x'), metrics.Sum('y'))),
          ))
      )
    else:
      m = m(
          metrics.MetricList((metrics.Ratio('x', 'y'), metrics.Ratio('y', 'x')))
      )
  return m


SUM_COMPUTE_THROUGH = spy_decorator(metrics.Sum.compute_through)


class CommonTest(parameterized.TestCase):
  np.random.seed(0)
  n = 100
  df = pd.DataFrame({
      'x': np.random.random(n),
      'y': np.random.random(n),
      'cookie': np.random.choice(range(4), n),
      'grp': np.random.choice(range(3), n),
      'grp2': np.random.choice(list('ab'), n),
      'grp3': np.random.choice(range(2), n),
      'grp4': np.random.choice(list('abc'), n),
  })

  @parameterized.named_parameters(*OPERATIONS_AND_JACKKNIFE)
  def test_melted(self, op):
    op = set_up_metric(op)
    output = op.compute_on(self.df, melted=True)
    expected = utils.melt(op.compute_on(self.df))
    pd.testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*OPERATIONS_AND_JACKKNIFE)
  def test_splitby_melted(self, op):
    op = set_up_metric(op)
    output = op.compute_on(self.df, 'grp2', True)
    expected = utils.melt(op.compute_on(self.df, 'grp2'))
    pd.testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*OPERATIONS_AND_JACKKNIFE)
  def test_split_by(self, op):
    op = set_up_metric(op)
    output = op.compute_on(self.df, 'grp2')
    expected1 = op.compute_on(self.df[self.df.grp2 == 'a'])
    expected2 = op.compute_on(self.df[self.df.grp2 == 'b'])
    expected = pd.concat(
        [expected1, expected2], keys=['a', 'b'], names=['grp2']
    )
    if not expected.index.names[-1]:
      expected = expected.droplevel(-1)
    pd.testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*OPERATIONS)
  def test_split_by_multiple(self, op):
    op = set_up_metric(op)
    output = op.compute_on(self.df, ['grp2', 'cookie'])
    expected1 = op.compute_on(self.df[self.df.grp2 == 'a'], 'cookie')
    expected2 = op.compute_on(self.df[self.df.grp2 == 'b'], 'cookie')
    expected = pd.concat(
        [expected1, expected2], keys=['a', 'b'], names=['grp2']
    )
    pd.testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*OPERATIONS_AND_JACKKNIFE)
  def test_multiple_children(self, op):
    if isinstance(op, (operations.CUPED, operations.PrePostChange)):
      return
    op = copy.deepcopy(op)
    op1 = copy.deepcopy(op)
    op2 = copy.deepcopy(op)
    m1 = metrics.Ratio('y', 'x')
    m2 = metrics.Ratio('x', 'y')
    op = op(metrics.MetricList((m1, m2)))
    op1 = op1(m1)
    op2 = op2(m2)
    output = op.compute_on(self.df)
    expected1 = op1.compute_on(self.df)
    expected2 = op2.compute_on(self.df)
    expected = pd.concat([expected1, expected2], axis=1)
    pd.testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*OPERATIONS_AND_JACKKNIFE)
  def test_pipeline(self, op):
    op1 = copy.deepcopy(op)
    op2 = copy.deepcopy(op)
    m = metrics.MetricList((metrics.Ratio('x', 'y'), metrics.Ratio('y', 'x')))
    output = m | op1 | metrics.compute_on(self.df)
    expected = op2(m).compute_on(self.df)
    testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*OPERATIONS)
  def test_with_jackknife(self, op):
    op = set_up_metric(op)
    output = (
        operations.Jackknife('cookie', op, 0.9)
        .compute_on(self.df)
        .display(return_formatted_df=True)
    )
    expected = (
        operations.Jackknife('cookie', op, 0.9, False)
        .compute_on(self.df)
        .display(return_formatted_df=True)
    )
    pd.testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*OPERATIONS_AND_JACKKNIFE)
  def test_parent_filter(self, op):
    op = set_up_metric(op)
    op.where = 'x > 0.2'
    output = op.compute_on(self.df)
    expected = op.compute_on(self.df[self.df.x > 0.2])
    testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*OPERATIONS_AND_JACKKNIFE)
  def test_child_filter(self, op):
    op = set_up_metric(op)
    no_filter = copy.deepcopy(op)
    op.children[0].where = 'x > 0.2'
    output = op.compute_on(self.df)
    expected = no_filter.compute_on(self.df[self.df.x > 0.2])
    testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*OPERATIONS_AND_JACKKNIFE)
  def test_children_filter(self, op):
    if isinstance(op, (operations.CUPED, operations.PrePostChange)):
      return
    op = copy.deepcopy(op)
    m1 = metrics.Ratio('x', 'y', where='x > 0.2')
    m2 = metrics.Ratio('y', 'x', where='x > 0.7')
    output = op(metrics.MetricList((m1, m2))).compute_on(self.df)
    expected1 = op(m1).compute_on(self.df)
    expected2 = op(m2).compute_on(self.df)
    expected = pd.concat((expected1, expected2), axis=1)
    testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*OPERATIONS_AND_JACKKNIFE)
  def test_metriclist_filter(self, op):
    op = copy.deepcopy(op)
    m0 = metrics.MetricList((metrics.Ratio('y', 'x'), metrics.Ratio('x', 'y')))
    m = metrics.MetricList(
        (
            metrics.Ratio('y', 'x', where='x > 0.2'),
            metrics.Ratio('x', 'y', where='x > 0.2'),
        ),
        where='y > 0.2',
    )
    metric = op(m)
    output = metric.compute_on(self.df)
    expected = op(m0).compute_on(self.df[(self.df.x > 0.2) & (self.df.y > 0.2)])
    testing.assert_frame_equal(output, expected)

  @parameterized.named_parameters(*ALL_OPERATIONS)
  @mock.patch.object(metrics.Sum, 'compute_through', SUM_COMPUTE_THROUGH)
  def test_leaf_caching(self, op):
    op = set_up_metric(op)
    SUM_COMPUTE_THROUGH.mock.reset_mock()
    op.compute_on(self.df)
    actual_call_ct = SUM_COMPUTE_THROUGH.mock.call_count
    expected_call_ct = (
        2 * op.n_replicates + 2 if isinstance(op, operations.Bootstrap) else 2
    )
    if isinstance(op, operations.Bootstrap) and op.unit:
      expected_call_ct += 2  # for precomputation

    self.assertEqual(actual_call_ct, expected_call_ct)
    self.assertEmpty(op.cache)

  @parameterized.named_parameters(*OPERATIONS)
  @mock.patch.object(metrics.Sum, 'compute_through', SUM_COMPUTE_THROUGH)
  def test_filter_at_different_levels(self, op):
    SUM_COMPUTE_THROUGH.mock.reset_mock()
    op = set_up_metric(op)
    no_filter = copy.deepcopy(op)
    op1 = copy.deepcopy(op)
    op2 = copy.deepcopy(op)
    op3 = copy.deepcopy(op)
    op4 = copy.deepcopy(op)
    f1 = 'x > 0.2'
    f2 = 'y > 0.3'
    op1.where = f2
    op1.children[0].where = f1
    op2.where = f1
    op2.children[0].where = f2
    op3.where = (f1, f2)
    op4.children[0].where = (f2, f1)
    m = metrics.MetricList((op1, op2, op3, op4))
    output = m.compute_on(self.df)
    actual_call_ct = SUM_COMPUTE_THROUGH.mock.call_count
    expected = pd.concat(
        [no_filter.compute_on(self.df[(self.df.x > 0.2) & (self.df.y > 0.3)])]
        * 4,
        axis=1,
    )

    self.assertEqual(actual_call_ct, 2)
    testing.assert_frame_equal(output, expected)
    self.assertEmpty(m.cache)

  def test_different_metrics_have_different_fingerprints(self):
    distinct_ops = [
        operations.Distribution('x'),
        operations.Distribution('y'),
        operations.CumulativeDistribution('x'),
        operations.CumulativeDistribution('y'),
        operations.CumulativeDistribution('x', order='foo'),
        operations.CumulativeDistribution('x', ascending=False),
        operations.CumulativeDistribution('x', sort_by_values=True),
        operations.PercentChange('x', 'y'),
        operations.PercentChange('z', 'y'),
        operations.PercentChange('x', 'z'),
        operations.PercentChange('x', 'y', include_base=True),
        operations.AbsoluteChange('x', 'y'),
        operations.AbsoluteChange('z', 'y'),
        operations.AbsoluteChange('x', 'z'),
        operations.AbsoluteChange('x', 'y', include_base=True),
        operations.PrePostChange(
            'x', 'y', covariates=metrics.Count('x'), stratified_by='q'
        ),
        operations.PrePostChange(
            'x', 'y', covariates=metrics.Count('x'), stratified_by='w'
        ),
        operations.PrePostChange(
            'b', 'y', covariates=metrics.Count('x'), stratified_by='q'
        ),
        operations.PrePostChange(
            'x', 'a', covariates=metrics.Count('x'), stratified_by='q'
        ),
        operations.PrePostChange(
            'x',
            'a',
            covariates=metrics.Count('x'),
            stratified_by='q',
            multiple_covariates=False,
        ),
        operations.CUPED(
            'x', 'y', covariates=metrics.Count('x'), stratified_by='q'
        ),
        operations.CUPED(
            'x', 'y', covariates=metrics.Count('x'), stratified_by='w'
        ),
        operations.CUPED(
            'b', 'y', covariates=metrics.Count('x'), stratified_by='q'
        ),
        operations.CUPED(
            'x', 'a', covariates=metrics.Count('x'), stratified_by='q'
        ),
        operations.CUPED(
            'x',
            'a',
            covariates=metrics.Count('x'),
            stratified_by='q',
            multiple_covariates=False,
        ),
        operations.Jackknife('x'),
        operations.Jackknife('y'),
        operations.Jackknife('x', confidence=0.9),
        operations.Jackknife('x', confidence=0.95),
        operations.Bootstrap(None),
        operations.Bootstrap('x'),
        operations.Bootstrap('x', n_replicates=10),
        operations.Bootstrap('x', confidence=0.9),
        operations.Bootstrap('x', confidence=0.95),
        operations.LogTransform(),
        operations.LogTransform(base='log10'),
        operations.ExponentialTransform(),
        operations.ExponentialTransform(base='log10'),
        operations.ExponentialPercentTransform(),
        operations.ExponentialPercentTransform(base='log10'),
        diversity.HHI('x'),
        diversity.HHI('y'),
        diversity.Entropy('x'),
        diversity.Entropy('y'),
        diversity.TopK('x', 1),
        diversity.TopK('x', 2),
        diversity.TopK('y', 1),
        diversity.Nxx('x', 0.1),
        diversity.Nxx('x', 0.2),
        diversity.Nxx('y', 0.1),
    ]
    fingerprints = set(
        [m(metrics.Ratio('x', 'y')).get_fingerprint() for m in distinct_ops]
    )
    self.assertLen(fingerprints, len(distinct_ops))

  @parameterized.parameters([operations.CUPED, operations.PrePostChange])
  def test_cuped_prepost_with_duplicate_names_one_covariate(self, op):
    s = metrics.Sum('x')
    cov = metrics.Sum('x', where='x>0.1', name='foo')
    cov_dup = metrics.Sum('x', where='x>0.1')
    jk = operations.Jackknife('cookie', confidence=0.9)
    op_dup = op('grp', 1, s, cov_dup, 'grp4')
    op = op('grp', 1, s, cov, 'grp4')
    output = jk(op_dup).compute_on(self.df).display(return_formatted_df=True)
    expected = jk(op).compute_on(self.df).display(return_formatted_df=True)
    testing.assert_frame_equal(output, expected)

  @parameterized.parameters([operations.CUPED, operations.PrePostChange])
  def test_cuped_prepost_with_duplicate_names_multiple_covariates(self, op):
    s = metrics.Sum('x', name='foo')
    cov_dup = [
        metrics.Sum('x', where='x>0.1', name='foo'),
        metrics.Sum('y', name='foo'),
    ]
    cov = [metrics.Sum('x', where='x>0.1'), metrics.Sum('y')]
    jk = operations.Jackknife('cookie', confidence=0.9)
    op_dup = op('grp', 1, s, cov_dup, 'grp4')
    op = op('grp', 1, s, cov, 'grp4')
    output = jk(op_dup).compute_on(self.df).display(return_formatted_df=True)
    expected = jk(op).compute_on(self.df).display(return_formatted_df=True)
    testing.assert_frame_equal(output, expected)

  def test_metadata_preservation_across_cache_and_name_tmpl(self):
    df = _make_panel_df(arms=(('A', 0.0), ('B', 2.0)), n_units=5)
    cache = {}
    with self.subTest('melted_name_tmpl_cache_change_base_and_display'):
      ren_pipe = (
          metrics.Mean('x')
          | operations.AbsoluteChange('grp', 'A', include_base=True)
          | operations.Jackknife('unit', confidence=0.95)
          | operations.ExponentialTransform(name_tmpl='Exp {}')
      )
      ren = ren_pipe.compute_on(
          df, 'slice', melted=True, cache_key='rk', cache=cache
      )
      ren_cached = ren_pipe.compute_on(
          df, 'slice', melted=True, cache_key='rk', cache=cache
      )
      testing.assert_frame_equal(ren, ren_cached)
      expected_name = 'Exp mean(x) Absolute Change'
      self.assertIn(expected_name, ren.index.get_level_values('Metric'))
      base_df = getattr(ren, utils.CHANGE_BASE_ATTR)
      self.assertIn(expected_name, base_df.index.get_level_values(0))
      disp = ren.display(return_formatted_df=True)
      self.assertIn('Exp mean(x)', disp.columns)
      testing.assert_frame_equal(
          disp, ren_cached.display(return_formatted_df=True)
      )

    with self.subTest('cache_mutation_isolation'):
      iso_pipe = (
          metrics.Mean('x')
          | operations.AbsoluteChange('grp', 'A', include_base=True)
          | operations.Jackknife('unit', confidence=0.95)
          | operations.ExponentialTransform(name_tmpl='Exp {}')
      )
      expected = iso_pipe.compute_on(df, 'slice', melted=True)
      r1 = iso_pipe.compute_on(
          df, 'slice', melted=True, cache_key='iso', cache=cache
      )
      r1.iloc[:, :] = 0.0
      getattr(r1, utils.CHANGE_BASE_ATTR).iloc[:, :] = -999.0
      r2 = iso_pipe.compute_on(
          df, 'slice', melted=True, cache_key='iso', cache=cache
      )
      testing.assert_frame_equal(r2, expected)
      testing.assert_frame_equal(
          getattr(r2, utils.CHANGE_BASE_ATTR),
          getattr(expected, utils.CHANGE_BASE_ATTR),
      )
      testing.assert_frame_equal(
          r2.display(return_formatted_df=True),
          expected.display(return_formatted_df=True),
      )

    with self.subTest('metric_function_additional_fingerprint_attrs_none'):
      mf = operations.MetricFunction(
          metrics.Mean('x'),
          lambda x: x,
          None,
          'Wrap {}',
          additional_fingerprint_attrs=None,
      )
      self.assertIn('name_tmpl', mf.additional_fingerprint_attrs)

    with self.subTest('metric_function_name_tmpl_sql_cache_isolation'):
      exp_a = metrics.Mean('x') | operations.ExponentialTransform(
          name_tmpl='A {}'
      )
      exp_b = metrics.Mean('x') | operations.ExponentialTransform(
          name_tmpl='B {}'
      )
      self.assertNotEqual(exp_a.get_fingerprint(), exp_b.get_fingerprint())
      sql_cache = {}
      queries = []

      def fake_execute(query):
        queries.append(query)
        return pd.DataFrame({'val': [float(len(queries))]})

      res_a = exp_a.compute_on_sql(
          'tbl', execute=fake_execute, cache_key='sk', cache=sql_cache
      )
      res_b = exp_b.compute_on_sql(
          'tbl', execute=fake_execute, cache_key='sk', cache=sql_cache
      )
      self.assertLen(queries, 2)
      self.assertEqual(list(res_a.columns), ['A mean(x)'])
      self.assertEqual(list(res_b.columns), ['B mean(x)'])
      self.assertEqual(res_a.iloc[0, 0], 1.0)
      self.assertEqual(res_b.iloc[0, 0], 2.0)

    with self.subTest('metric_list_multiindex_name_tmpl'):
      ml = metrics.MetricList(
          [
              metrics.Mean('x')
              | operations.PercentChange('grp', 'A')
              | operations.Jackknife('unit', confidence=0.95)
          ],
          name_tmpl='L {}',
      )
      res = ml.compute_on(df, 'slice')
      self.assertIn(('L mean(x) Percent Change', 'Value'), res.columns)

  @parameterized.named_parameters(
      ('distribution', operations.Distribution('grp')),
      ('abs_change', operations.AbsoluteChange('grp', 0)),
      ('pct_change', operations.PercentChange('grp', 0)),
  )
  def test_operation_call_deepcopies_unbound_template(self, template):
    bound1 = template(metrics.Sum('x'))
    bound2 = template(metrics.Mean('y'))
    self.assertIsNot(bound1, template)
    self.assertIsNot(bound2, template)
    self.assertEmpty(template.children)
    self.assertEqual(bound1.child, metrics.Sum('x'))
    self.assertEqual(bound2.child, metrics.Mean('y'))

  @parameterized.named_parameters(
      ('none', None, 0),
      ('empty_list', metrics.MetricList([]), 0),
      ('scalar_metric', metrics.Sum('x'), 1),
      (
          'cuped_multi_covariates_single_child',
          operations.CUPED(
              'grp',
              0,
              metrics.Sum('x'),
              [metrics.Sum('x'), metrics.Sum('y')],
              'grp4',
          ),
          1,
      ),
      (
          'prepost_multi_child_single_covariate',
          operations.PrePostChange(
              'grp',
              0,
              [metrics.Sum('x'), metrics.Mean('x')],
              metrics.Sum('y'),
              'grp4',
          ),
          2,
      ),
      (
          'log_pct_ci_with_confidence',
          operations.LogTransformedPercentChangeWithCI(
              'grp',
              0,
              'cookie',
              0.9,
              metrics.MetricList([metrics.Mean('x'), metrics.Mean('y')]),
          ),
          6,
      ),
      (
          'log_pct_ci_without_confidence',
          operations.LogTransformedPercentChangeWithCI(
              'grp', 0, 'cookie', None, metrics.Mean('x')
          ),
          2,
      ),
      (
          'linear_model_with_intercept',
          models.LinearRegression(
              metrics.Sum('x'),
              [metrics.Sum('y'), metrics.Mean('x')],
              'grp',
              fit_intercept=True,
          ),
          3,
      ),
      (
          'linear_model_without_intercept',
          models.LinearRegression(
              metrics.Sum('x'),
              [metrics.Sum('y'), metrics.Mean('x')],
              'grp',
              fit_intercept=False,
          ),
          2,
      ),
      (
          'linear_model_unpopulated',
          models.LinearRegression(fit_intercept=True),
          0,
      ),
      ('quantile_multi', metrics.Quantile('x', [0.25, 0.5, 0.75]), 3),
  )
  def test_count_features_edge_cases(self, metric, expected):
    self.assertEqual(operations.count_features(metric), expected)

  def test_exponential_percent_transform_cache_and_display(self):
    df = _make_panel_df(arms=(('A', 0.0), ('B', 2.0)), n_units=5)
    cache = {}
    exp_pipe = (
        metrics.Mean('x')
        | operations.LogTransform()
        | operations.AbsoluteChange('grp', 'A', include_base=True)
        | operations.Jackknife('unit', confidence=0.95)
        | operations.ExponentialPercentTransform()
    )
    r1 = exp_pipe.compute_on(
        df, 'slice', melted=True, cache_key='ek', cache=cache
    )
    r2 = exp_pipe.compute_on(
        df, 'slice', melted=True, cache_key='ek', cache=cache
    )
    testing.assert_frame_equal(r1, r2)
    testing.assert_frame_equal(
        r1.display(return_formatted_df=True),
        r2.display(return_formatted_df=True),
    )

  def test_log_transformed_percent_change_with_ci_metadata_and_cache(self):
    df = _make_panel_df(arms=(('A', 0.0), ('B', 2.0)), n_units=5)
    cache = {}
    log_ci = operations.LogTransformedPercentChangeWithCI(
        'grp',
        'A',
        'unit',
        0.95,
        metrics.Mean('x'),
        name_tmpl='Custom {}',
        include_base=True,
    )
    self.assertEqual(log_ci.get_extra_idx(), ('grp',))
    fp_before = log_ci.get_fingerprint()
    l1 = log_ci.compute_on(df, 'slice', cache_key='lk', cache=cache)
    self.assertEqual(fp_before, log_ci.get_fingerprint())
    l2 = log_ci.compute_on(df, 'slice', cache_key='lk', cache=cache)
    testing.assert_frame_equal(l1, l2)
    self.assertIn(
        'Custom mean(x)', l2.display(return_formatted_df=True).columns
    )

  def test_count_features(self):
    for cls in (operations.CUPED, operations.PrePostChange):
      with self.subTest(count_features_cls=cls.__name__):
        one_post = cls(
            'grp',
            'A',
            metrics.Mean('x'),
            [metrics.Sum('x'), metrics.Count('x')],
            'slice',
        )
        two_post = cls(
            'grp',
            'A',
            [metrics.Mean('x'), metrics.Sum('x')],
            metrics.Count('x'),
            'slice',
        )
        self.assertEqual(operations.count_features(one_post), 1)
        self.assertEqual(operations.count_features(two_post), 2)

    for confidence, expected_width in ((0.95, 3), (None, 2)):
      with self.subTest(
          op='LogTransformedPercentChangeWithCI', confidence=confidence
      ):
        log_ci = operations.LogTransformedPercentChangeWithCI(
            'grp', 'A', 'unit', confidence, metrics.Mean('x')
        )
        self.assertEqual(operations.count_features(log_ci), expected_width)
      with self.subTest(op='Jackknife', confidence=confidence):
        jk = operations.Jackknife('unit', metrics.Mean('x'), confidence)
        self.assertEqual(operations.count_features(jk), expected_width)

  def test_metric_with_ci_sql_mode_object_dtype_coercion(self):
    jk = operations.Jackknife(
        'unit',
        metrics.MetricList([
            metrics.Mean('x'),
            metrics.Sum('y'),
            metrics.Count('y'),
        ]),
        confidence=0.95,
    )
    sql_df = pd.DataFrame({
        'slice': ['S1', 'S2'],
        'pt_none': pd.Series([None, None], dtype=object),
        'se_none': pd.Series([None, None], dtype=object),
        'dof_none': pd.Series([None, None], dtype=object),
        'pt_dec': pd.Series(
            [decimal.Decimal('10.5'), decimal.Decimal('20.5')], dtype=object
        ),
        'se_dec': pd.Series(
            [decimal.Decimal('1.5'), decimal.Decimal('2.0')], dtype=object
        ),
        'dof_dec': pd.Series(
            [decimal.Decimal('4'), decimal.Decimal('4')], dtype=object
        ),
        'pt_int': pd.Series([5, 6], dtype='int64'),
        'se_flt': pd.Series([0.5, 0.5], dtype='float64'),
        'dof_int': pd.Series([4, 4], dtype='int64'),
    })
    execute = mock.MagicMock(return_value=sql_df)
    out = jk.compute_on_sql('T', 'slice', execute=execute)
    execute.assert_called_once()

    with self.subTest('all_none_object_columns_yield_float_nans'):
      for col in ('Value', 'Jackknife CI-lower', 'Jackknife CI-upper'):
        self.assertTrue(pd.api.types.is_float_dtype(out[('mean(x)', col)]))
        self.assertTrue(out[('mean(x)', col)].isna().all())

    with self.subTest('decimal_object_columns_coerced_to_float'):
      self.assertTrue(pd.api.types.is_float_dtype(out[('sum(y)', 'Value')]))
      np.testing.assert_allclose(out[('sum(y)', 'Value')], [10.5, 20.5])
      for col in ('Jackknife CI-lower', 'Jackknife CI-upper'):
        self.assertTrue(pd.api.types.is_float_dtype(out[('sum(y)', col)]))
        self.assertTrue(np.isfinite(out[('sum(y)', col)]).all())

    with self.subTest('numeric_value_column_keeps_original_dtype'):
      self.assertEqual(out[('count(y)', 'Value')].dtype, np.dtype('int64'))
      self.assertListEqual(out[('count(y)', 'Value')].tolist(), [5, 6])
      for col in ('Jackknife CI-lower', 'Jackknife CI-upper'):
        self.assertTrue(pd.api.types.is_float_dtype(out[('count(y)', col)]))
        self.assertTrue(np.isfinite(out[('count(y)', col)]).all())

if __name__ == '__main__':
  absltest.main()

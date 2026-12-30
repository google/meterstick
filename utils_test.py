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

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import glob
import os
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from meterstick import metrics
from meterstick import operations
from meterstick import utils
import numpy as np
import pandas as pd
from pandas import testing

try:
  # pylint: disable=g-import-not-at-top
  import apache_beam as beam
  from apache_beam.dataframe import convert as beam_convert
  from apache_beam.dataframe import io as beam_io
  # pylint: enable=g-import-not-at-top
except ImportError:
  beam = None
  beam_convert = None
  beam_io = None


class UtilsTest(absltest.TestCase):

  def test_adjust_slices_for_loo_no_splitby_no_operation_unit_filled(self):
    df = pd.DataFrame({'unit': list('abc'), 'x': range(1, 4)})
    bucket_res = df[df.unit != 'a'].groupby('unit').sum()
    output = utils.adjust_slices_for_loo(bucket_res, df, [])
    expected = pd.DataFrame({'x': [0, 2, 3]},
                            index=pd.Index(list('abc'), name='unit'))
    testing.assert_frame_equal(output, expected)

  def test_adjust_slices_for_loo_no_splitby_operation(self):
    df = pd.DataFrame({
        'unit': list('abb'),
        'grp': list('bbc'),
        'x': range(1, 4)
    })
    bucket_res = df[df.unit != 'a'].groupby(['unit', 'grp']).sum()
    output = utils.adjust_slices_for_loo(bucket_res, df, [])
    expected = pd.DataFrame({'x': [0, 0]},
                            index=pd.MultiIndex.from_tuples(
                                (('a', 'b'), ('a', 'c')),
                                names=('unit', 'grp')))
    testing.assert_frame_equal(output, expected)

  def test_adjust_slices_for_loo_splitby_no_operation(self):
    df = pd.DataFrame({
        'unit': list('abc'),
        'grp': list('abb'),
        'x': range(1, 4)
    })
    bucket_res = df[df.grp != 'b'].groupby(['grp', 'unit']).sum()
    output = utils.adjust_slices_for_loo(bucket_res, df, ['grp'])
    expected = pd.DataFrame({'x': [1, 0, 0]},
                            index=pd.MultiIndex.from_tuples(
                                (('a', 'a'), ('b', 'b'), ('b', 'c')),
                                names=('grp', 'unit')))
    testing.assert_frame_equal(output, expected)

  def test_adjust_slices_for_loo_splitby_operation(self):
    df = pd.DataFrame({
        'grp': list('aaabbb'),
        'op': ['x'] * 2 + ['y'] * 2 + ['z'] * 2,
        'unit': [1, 2, 3, 2, 3, 2],
        'x': range(1, 7)
    })
    bucket_res = df[df.unit != 1].groupby(['grp', 'unit', 'op']).sum()
    output = utils.adjust_slices_for_loo(bucket_res, df, ['grp'])
    expected = pd.DataFrame({'x': [0, 0, 0, 0, 6, 0, 5]},
                            index=pd.MultiIndex.from_tuples(
                                (
                                    ('a', 1, 'x'),
                                    ('a', 1, 'y'),
                                    ('a', 2, 'y'),
                                    ('a', 3, 'x'),
                                    ('b', 2, 'z'),
                                    ('b', 3, 'y'),
                                    ('b', 3, 'z'),
                                ),
                                names=('grp', 'unit', 'op')))
    testing.assert_frame_equal(output, expected)

  def test_adjust_slices_for_loo_no_extra_columns_in_df_no_splitby(self):
    df = pd.DataFrame({'unit': list('abc')})
    bucket_res = pd.DataFrame(
        {'x': [2, 3]}, index=pd.Index(['b', 'c'], name='unit')
    )
    output = utils.adjust_slices_for_loo(bucket_res, df, [])
    expected = pd.DataFrame(
        {'x': [0, 2, 3]}, index=pd.Index(['a', 'b', 'c'], name='unit')
    )
    testing.assert_frame_equal(output, expected)

  def test_adjust_slices_for_loo_no_extra_columns_in_df_with_splitby(self):
    df_op = pd.DataFrame({'grp': ['a', 'a', 'b'], 'unit': [1, 2, 3]})
    bucket_res_op = pd.DataFrame(
        {'x': [10, 20]},
        index=pd.MultiIndex.from_tuples(
            [('a', 2, 'op1'), ('b', 3, 'op2')], names=['grp', 'unit', 'op']
        ),
    )
    output_op = utils.adjust_slices_for_loo(bucket_res_op, df_op, ['grp'])
    expected_op = pd.DataFrame(
        {'x': [0]},
        index=pd.MultiIndex.from_tuples(
            [('a', 1, 'op1')], names=['grp', 'unit', 'op']
        ),
    )
    testing.assert_frame_equal(output_op, expected_op)

  def test_adjust_slices_for_loo_unnamed_series_no_splitby(self):
    df = pd.DataFrame({'unit': list('abb'), 'op': list('bbc'), 'x': [1, 2, 3]})
    bucket_res = df[df.unit != 'a'].groupby(['unit', 'op'])['x'].sum()
    bucket_res.name = None
    output = utils.adjust_slices_for_loo(bucket_res, df, [])
    expected = pd.Series(
        [0, 0],
        index=pd.MultiIndex.from_tuples(
            (('a', 'b'), ('a', 'c')), names=('unit', 'op')
        ),
        name=None,
    )
    testing.assert_series_equal(output, expected)

  def test_adjust_slices_for_loo_unnamed_series_with_splitby(self):
    df_grp = pd.DataFrame({
        'grp': list('aaabbb'),
        'op': ['x', 'x', 'y', 'y', 'z', 'z'],
        'unit': [1, 2, 3, 2, 3, 2],
        'x': range(1, 7),
    })
    bucket_res_grp = (
        df_grp[df_grp.unit != 1].groupby(['grp', 'unit', 'op'])['x'].sum()
    )
    bucket_res_grp.name = None
    output_grp = utils.adjust_slices_for_loo(bucket_res_grp, df_grp, ['grp'])
    expected_grp = pd.Series(
        [0, 0, 0, 0, 6, 0, 5],
        index=pd.MultiIndex.from_tuples(
            (
                ('a', 1, 'x'),
                ('a', 1, 'y'),
                ('a', 2, 'y'),
                ('a', 3, 'x'),
                ('b', 2, 'z'),
                ('b', 3, 'y'),
                ('b', 3, 'z'),
            ),
            names=('grp', 'unit', 'op'),
        ),
        name=None,
    )
    testing.assert_series_equal(output_grp, expected_grp)

  def test_adjust_slices_for_loo_missing_splitby_slice_not_fabricated(self):
    df = pd.DataFrame({
        'grp': ['a', 'a', 'b', 'b'],
        'unit': [1, 2, 1, 2],
        'op': ['foo', 'foo', 'bar', 'bar'],
        'x': [1, 2, 3, 4],
    })
    bucket_res = (
        df[(df.grp == 'a') & (df.unit == 1)]
        .groupby(['grp', 'unit', 'op'])[['x']]
        .sum()
    )
    output = utils.adjust_slices_for_loo(bucket_res, df, ['grp'])
    expected = pd.DataFrame(
        {'x': [0]},
        index=pd.MultiIndex.from_tuples(
            [('a', 2, 'foo')], names=['grp', 'unit', 'op']
        ),
    )
    testing.assert_frame_equal(output, expected)

  def test_adjust_slices_for_loo_empty_bucket_res_preserved(self):
    df = pd.DataFrame({
        'grp': ['a', 'a', 'b', 'b'],
        'unit': [1, 2, 1, 2],
        'op': ['foo', 'foo', 'bar', 'bar'],
        'x': [1, 2, 3, 4],
    })
    empty_bucket_res = (
        df[(df.grp == 'a') & (df.unit == 1)]
        .groupby(['grp', 'unit', 'op'])[['x']]
        .sum()
        .iloc[0:0]
    )
    output_empty = utils.adjust_slices_for_loo(empty_bucket_res, df, ['grp'])
    testing.assert_frame_equal(output_empty, empty_bucket_res)

  def test_adjust_slices_for_loo_unit_named_meterstick_suffix(self):
    df = pd.DataFrame(
        {'_meterstick': list('abb'), 'op': list('bbc'), 'x': [1, 2, 3]}
    )
    bucket_res = (
        df[df['_meterstick'] != 'a'].groupby(['_meterstick', 'op'])[['x']].sum()
    )
    output = utils.adjust_slices_for_loo(bucket_res, df, [])
    expected = pd.DataFrame(
        {'x': [0, 0]},
        index=pd.MultiIndex.from_tuples(
            (('a', 'b'), ('a', 'c')), names=('_meterstick', 'op')
        ),
    )
    testing.assert_frame_equal(output, expected)

  def test_one_level_column_and_no_splitby_melt(self):
    unmelted = pd.DataFrame({'foo': [1], 'bar': [2]}, columns=['foo', 'bar'])
    expected = pd.DataFrame({'Value': [1, 2]}, index=['foo', 'bar'])
    expected.index.name = 'Metric'
    testing.assert_frame_equal(expected, utils.melt(unmelted))

  def test_one_level_value_column_and_no_splitby_unmelt(self):
    melted = pd.DataFrame({'Value': [1, 2]}, index=['foo', 'bar'])
    melted.index.name = 'Metric'
    expected = pd.DataFrame({'foo': [1], 'bar': [2]}, columns=['foo', 'bar'])
    expected.columns.names = ['Metric']
    testing.assert_frame_equal(expected, utils.unmelt(melted))

  def test_one_level_not_value_column_and_no_splitby_unmelt(self):
    melted = pd.DataFrame({'Baz': [1, 2]}, index=['foo', 'bar'])
    melted.index.name = 'Metric'
    expected = pd.DataFrame([[1, 2]],
                            columns=pd.MultiIndex.from_product(
                                [['foo', 'bar'], ['Baz']],
                                names=['Metric', None]))
    testing.assert_frame_equal(expected, utils.unmelt(melted))

  def test_one_level_column_and_single_splitby_melt(self):
    unmelted = pd.DataFrame(
        data={
            'foo': [0, 1],
            'bar': [2, 3]
        },
        columns=['foo', 'bar'],
        index=['B', 'A'])
    unmelted.index.name = 'grp'
    expected = pd.DataFrame({'Value': range(4)},
                            index=pd.MultiIndex.from_product(
                                (['foo', 'bar'], ['B', 'A']),
                                names=['Metric', 'grp']))
    expected.index.name = 'Metric'
    testing.assert_frame_equal(expected, utils.melt(unmelted))

  def test_one_level_column_and_single_splitby_unmelt(self):
    expected = pd.DataFrame(
        data={
            'foo': [0, 1],
            'bar': [2, 3]
        },
        columns=['foo', 'bar'],
        index=['B', 'A'])
    expected.index.name = 'grp'
    expected.columns.name = 'Metric'
    melted = pd.DataFrame({'Value': range(4)},
                          index=pd.MultiIndex.from_product(
                              (['foo', 'bar'], ['B', 'A']),
                              names=['Metric', 'grp']))
    melted.index.name = 'Metric'
    testing.assert_frame_equal(expected, utils.unmelt(melted))

  def test_one_level_column_and_multiple_splitby_melt(self):
    unmelted = pd.DataFrame(
        data={
            'foo': range(4),
            'bar': range(4, 8)
        },
        columns=['foo', 'bar'],
        index=pd.MultiIndex.from_product((['B', 'A'], ['US', 'non-US']),
                                         names=['grp', 'country']))
    expected = pd.DataFrame({'Value': range(8)},
                            index=pd.MultiIndex.from_product(
                                (['foo', 'bar'], ['B', 'A'], ['US', 'non-US']),
                                names=['Metric', 'grp', 'country']))
    expected.index.name = 'Metric'
    testing.assert_frame_equal(expected, utils.melt(unmelted))

  def test_one_level_column_and_multiple_splitby_unmelt(self):
    melted = pd.DataFrame({'Value': range(8)},
                          index=pd.MultiIndex.from_product(
                              (['foo', 'bar'], ['B', 'A'], ['US', 'non-US']),
                              names=['Metric', 'grp', 'country']))
    expected = pd.DataFrame(
        data={
            'foo': range(4),
            'bar': range(4, 8)
        },
        columns=['foo', 'bar'],
        index=pd.MultiIndex.from_product((['B', 'A'], ['US', 'non-US']),
                                         names=['grp', 'country']))
    expected.columns.name = 'Metric'
    testing.assert_frame_equal(expected, utils.unmelt(melted))

  def test_multiple_index_columns_and_no_splitby_melt(self):
    unmelted = pd.DataFrame([[1, 2, 3, 4]],
                            columns=pd.MultiIndex.from_product(
                                (['foo', 'bar'], ['Value', 'SE'])))
    expected = pd.DataFrame(
        data={
            'Value': [1, 3],
            'SE': [2, 4]
        },
        index=['foo', 'bar'],
        columns=['Value', 'SE'])
    expected.index.name = 'Metric'
    testing.assert_frame_equal(expected, utils.melt(unmelted))

  def test_multiple_index_columns_and_no_splitby_unmelt(self):
    melted = pd.DataFrame(
        data={
            'Value': [1, 3],
            'SE': [2, 4]
        },
        index=['foo', 'bar'],
        columns=['Value', 'SE'])
    melted.index.name = 'Metric'
    expected = pd.DataFrame([[1, 2, 3, 4]],
                            columns=pd.MultiIndex.from_product(
                                (['foo', 'bar'], ['Value', 'SE'])))
    expected.columns.names = ['Metric', None]
    testing.assert_frame_equal(expected, utils.unmelt(melted))

  def test_multiple_index_column_and_single_splitby_melt(self):
    unmelted = pd.DataFrame([[1, 2, 3, 4], [5, 6, 7, 8]],
                            columns=pd.MultiIndex.from_product(
                                (['foo', 'bar'], ['Value', 'SE'])),
                            index=['B', 'A'])
    unmelted.index.name = 'grp'
    expected = pd.DataFrame(
        data={
            'Value': [1, 5, 3, 7],
            'SE': [2, 6, 4, 8]
        },
        index=pd.MultiIndex.from_product((['foo', 'bar'], ['B', 'A']),
                                         names=['Metric', 'grp']),
        columns=['Value', 'SE'])
    testing.assert_frame_equal(expected, utils.melt(unmelted))

  def test_multiple_index_column_and_single_splitby_unmelt(self):
    melted = pd.DataFrame(
        data={
            'Value': [1, 5, 3, 7],
            'SE': [2, 6, 4, 8]
        },
        index=pd.MultiIndex.from_product((['foo', 'bar'], ['B', 'A']),
                                         names=['Metric', 'grp']),
        columns=['Value', 'SE'])
    expected = pd.DataFrame([[1, 2, 3, 4], [5, 6, 7, 8]],
                            columns=pd.MultiIndex.from_product(
                                (['foo', 'bar'], ['Value', 'SE'])),
                            index=['B', 'A'])
    expected.index.name = 'grp'
    expected.columns.names = ['Metric', None]
    testing.assert_frame_equal(expected, utils.unmelt(melted))

  def test_multiple_index_column_and_multiple_splitby_melt(self):
    unmelted = pd.DataFrame(
        [range(4), range(4, 8),
         range(8, 12), range(12, 16)],
        columns=pd.MultiIndex.from_product((['foo', 'bar'], ['Value', 'SE'])),
        index=pd.MultiIndex.from_product((['B', 'A'], ['US', 'non-US']),
                                         names=['grp', 'country']))
    expected = pd.DataFrame(
        data={
            'Value': [0, 4, 8, 12, 2, 6, 10, 14],
            'SE': [1, 5, 9, 13, 3, 7, 11, 15]
        },
        index=pd.MultiIndex.from_product(
            (['foo', 'bar'], ['B', 'A'], ['US', 'non-US']),
            names=['Metric', 'grp', 'country']),
        columns=['Value', 'SE'])
    testing.assert_frame_equal(expected, utils.melt(unmelted))

  def test_multiple_index_column_and_multiple_splitby_unmelt(self):
    melted = pd.DataFrame(
        data={
            'Value': [0, 4, 8, 12, 2, 6, 10, 14],
            'SE': [1, 5, 9, 13, 3, 7, 11, 15]
        },
        index=pd.MultiIndex.from_product(
            (['foo', 'bar'], ['B', 'A'], ['US', 'non-US']),
            names=['Metric', 'grp', 'country']),
        columns=['Value', 'SE'])
    expected = pd.DataFrame(
        [range(4), range(4, 8),
         range(8, 12), range(12, 16)],
        columns=pd.MultiIndex.from_product((['foo', 'bar'], ['Value', 'SE'])),
        index=pd.MultiIndex.from_product((['B', 'A'], ['US', 'non-US']),
                                         names=['grp', 'country']))
    expected.columns.names = ['Metric', None]
    testing.assert_frame_equal(expected, utils.unmelt(melted))

  def test_nan_melt_unmelt(self):
    df = pd.DataFrame({'sum(x)': [np.nan]})
    expected = pd.DataFrame({'Value': [np.nan]}, index=['sum(x)'])
    expected.index.name = 'Metric'
    testing.assert_frame_equal(expected, utils.melt(df))
    df.columns.name = 'Metric'
    testing.assert_frame_equal(df, utils.unmelt(expected))

  def test_remove_empty_level(self):
    df = pd.DataFrame([[0, 1, 2]], columns=['a', 'b', 'c'])
    df.set_index(['b', 'a'], append=True, inplace=True)
    expected = df.droplevel(0)
    actual = utils.remove_empty_level(df)
    testing.assert_frame_equal(expected, actual)

  def test_get_extra_split_by(self):
    mh = operations.MH('foo', 'f', 'bar', metrics.Ratio('a', 'b'))
    m = operations.AbsoluteChange('unit', 'a', mh)
    self.assertEqual(utils.get_extra_split_by(m), ('unit', 'foo', 'bar'))

  def test_get_extra_split_by_return_superset(self):
    s = metrics.Sum('x')
    m = metrics.MetricList((
        operations.AbsoluteChange('g', 0, s),
        operations.AbsoluteChange('g2', 1, s),
    ))
    actual = utils.get_extra_split_by(m, True)
    self.assertEqual(actual, ('g', 'g2'))

    m_reversed = metrics.MetricList((
        operations.AbsoluteChange('g2', 1, s),
        operations.AbsoluteChange('g', 0, s),
    ))
    self.assertEqual(utils.get_extra_split_by(m_reversed, True), ('g2', 'g'))

  def test_get_extra_split_by_return_superset_deduplicates_in_order(self):
    children = metrics.MetricList((
        metrics.Sum('z'),
        operations.MH('foo', 'f', 'bar', metrics.Ratio('a', 'b')),
        operations.AbsoluteChange('bar', 0, metrics.Sum('c')),
        operations.AbsoluteChange('g2', 1, metrics.Sum('d')),
        operations.MH('bar', 'b', 'baz', metrics.Ratio('a', 'b')),
    ))
    self.assertEqual(
        utils.get_extra_split_by(children, True),
        ('foo', 'bar', 'g2', 'baz'),
    )

  def test_get_extra_split_by_return_superset_nested_order(self):
    nested = metrics.MetricList((
        operations.AbsoluteChange('bar', 0, metrics.Sum('c')),
        metrics.MetricList((
            operations.MH('foo', 'f', 'bar', metrics.Ratio('a', 'b')),
            operations.AbsoluteChange('g2', 1, metrics.Sum('d')),
        )),
    ))
    self.assertEqual(
        utils.get_extra_split_by(nested, True),
        ('bar', 'foo', 'g2'),
    )

  def test_get_extra_split_by_return_superset_prepends_parent(self):
    with_parent = operations.AbsoluteChange(
        'parent',
        'p0',
        metrics.MetricList((
            operations.MH('foo', 'f', 'bar', metrics.Ratio('a', 'b')),
            operations.AbsoluteChange('g2', 1, metrics.Sum('d')),
        )),
    )
    self.assertEqual(
        utils.get_extra_split_by(with_parent, True),
        ('parent', 'foo', 'bar', 'g2'),
    )

  def test_get_extra_split_by_raises(self):
    mh = operations.MH('foo', 'f', 'bar', metrics.Ratio('a', 'b'))
    ab = operations.AbsoluteChange('foo', 'f', metrics.Sum('c'))
    m = operations.Jackknife('unit', metrics.MetricList((mh, ab)))
    with self.assertRaises(ValueError) as cm:
      utils.get_extra_split_by(m)
    self.assertEqual(str(cm.exception), 'Incompatible split_by!')

  def test_get_unique_prefix(self):
    df = pd.DataFrame([[0, 1]], columns=['meterstick_tmp::', 'b'])
    self.assertEqual(utils.get_unique_prefix(df), 'meterstick_tmp:::')

  def test_get_equivalent_metric_no_df(self):
    m = metrics.Mean('x', where='a')
    output, _ = utils.get_equivalent_metric(m)
    expected = metrics.Sum('x') / metrics.Count('x')
    expected.where = 'a'
    expected.name = 'mean(x)'
    self.assertEqual(output, expected)

  def test_get_equivalent_metric_with_df(self):
    m = metrics.Dot('x', 'y', name='foo', where='a')
    df = pd.DataFrame({'x': [1, 2], 'y': [2, 3]})
    output, _ = utils.get_equivalent_metric(m, df)
    expected = metrics.Sum('meterstick_tmp:(x * y)')
    expected.where = 'a'
    expected.name = 'foo'
    expected_df = pd.DataFrame({
        'x': [1, 2],
        'y': [2, 3],
        'meterstick_tmp:(x * y)': [2, 6]
    })
    self.assertEqual(output, expected)
    testing.assert_frame_equal(df, expected_df)

  def test_get_fully_expanded_equivalent_metric_tree(self):
    m1 = metrics.Mean('x', where='a')
    m2 = metrics.Dot('x', 'y', where='b')
    m = 2 * (m1 - m2)
    output, _ = utils.get_fully_expanded_equivalent_metric_tree(m)
    expected = 2 * (
        utils.get_equivalent_metric(m1)[0] - utils.get_equivalent_metric(m2)[0]
    )
    self.assertEqual(output, expected)

  def test_get_fully_expanded_equivalent_metric_tree_df(self):
    m = metrics.MetricList((metrics.Variance('x'), metrics.Dot('x', 'x')))
    df = pd.DataFrame({'x': range(3)})
    original_df = df.copy()
    _, actual = utils.get_fully_expanded_equivalent_metric_tree(m, df)
    prefix = utils.get_unique_prefix(df)
    expected = df.copy()
    expected[f'{prefix}(x * x)'] = df.x * df.x
    testing.assert_frame_equal(df, original_df)
    testing.assert_frame_equal(actual, expected)

  def test_push_filters_to_leaf(self):
    s = metrics.Sum('x', where='a')
    m = s / metrics.Count('y')
    m.where = 'c'
    m = metrics.MetricList([s + 1, m], where='b')
    output = utils.push_filters_to_leaf(m)
    expected = metrics.MetricList([
        metrics.Sum('x', where=('a', 'b')) + 1,
        metrics.Sum('x', where=('a', 'b', 'c'))
        / metrics.Count('y', where=('b', 'c')),
    ])
    self.assertEqual(output, expected)

  def test_push_filters_to_leaf_with_cache_key_where(self):
    s = metrics.Sum('x', where='a')
    m = s / metrics.Count('y')
    m.where = 'c'
    m = metrics.MetricList([s + 1, m], where='b')
    m.cache_key = utils.CacheKey(m, 'key', 'd')
    output = utils.push_filters_to_leaf(m)
    expected = metrics.MetricList([
        metrics.Sum('x', where=('a', 'b', 'd')) + 1,
        metrics.Sum('x', where=('a', 'b', 'c', 'd'))
        / metrics.Count('y', where=('b', 'c', 'd')),
    ])
    self.assertEqual(output, expected)

  def test_get_leaf_metrics(self):
    m = metrics.MetricList(
        (metrics.Ratio('x', 'y'), metrics.Sum('c', where='f') + 1)
    )
    output = utils.get_leaf_metrics(m)
    expected = [metrics.Sum('x'), metrics.Sum('y'), metrics.Sum('c', where='f')]
    self.assertEqual(output, expected)

  def test_get_leaf_metrics_include_constants(self):
    m = metrics.MetricList(
        (metrics.Ratio('x', 'y', where='f'), metrics.Sum('c') + 1)
    )
    output = utils.get_leaf_metrics(m, True)
    expected = [metrics.Sum('x'), metrics.Sum('y'), metrics.Sum('c'), 1]
    self.assertEqual(output, expected)

  def test_iter_leaves_with_split_by(self):
    m = (
        operations.PercentChange('cond', 'A', metrics.Ratio('x', 'y'))
        + metrics.Sum('c', where='f')
        + 1
    )
    output = list(utils.iter_leaves_with_split_by(m, ['cookie']))
    expected = [
        (metrics.Sum('x'), ('cookie', 'cond')),
        (metrics.Sum('y'), ('cookie', 'cond')),
        (metrics.Sum('c', where='f'), ('cookie',)),
    ]
    self.assertEqual(output, expected)

  def test_iter_leaves_with_split_by_different_extra_split_by(self):
    s = metrics.Sum('x')
    m = operations.PercentChange(
        'cond',
        'A',
        metrics.MetricList((
            operations.AbsoluteChange('g1', 0, s),
            operations.MH('g2', 0, 'strat', metrics.Ratio('a', 'b')),
        )),
    )
    output = list(utils.iter_leaves_with_split_by(m, 'cookie'))
    expected = [
        (s, ('cookie', 'cond', 'g1')),
        (metrics.Sum('a'), ('cookie', 'cond', 'g2', 'strat')),
        (metrics.Sum('b'), ('cookie', 'cond', 'g2', 'strat')),
    ]
    self.assertEqual(output, expected)

  def test_get_name(self):
    class NamedObj:

      def __init__(self, name):
        self.name = name

      def __str__(self):
        raise AssertionError('__str__ should not be called when name exists')

    class UnnamedObj:

      def __str__(self):
        return 'fallback_str'

    self.assertIsNone(utils.get_name(NamedObj(None)))
    self.assertEqual(utils.get_name(NamedObj('x')), 'x')
    self.assertEqual(utils.get_name(UnnamedObj()), 'fallback_str')


class GetGlobalFilterTest(parameterized.TestCase):

  @staticmethod
  def _child():
    return metrics.Sum('x', where='x > 0')

  @staticmethod
  def _build_case(kind):
    child = GetGlobalFilterTest._child()
    if kind == 'poisson_bootstrap_with_where':
      return operations.PoissonBootstrap('u', child, where='y > 0')
    if kind == 'poisson_bootstrap_no_where':
      return operations.PoissonBootstrap(None, child)
    if kind in ('callable_ci_with_where', 'callable_ci_no_where'):
      cls = type(
          '_CustomMetricWithCI',
          (operations.MetricWithCI,),
          {'get_samples': lambda self, df, split_by=None: ()},
      )
      where = 'y > 0' if kind == 'callable_ci_with_where' else None
      return cls('u' if where else None, child, where=where)
    if kind in ('callable_op_with_where', 'callable_op_no_where'):
      cls = type(
          '_CustomResamplingOp',
          (operations.Operation,),
          {'get_samples': lambda self, df, split_by=None: ()},
      )
      where = 'y > 0' if kind == 'callable_op_with_where' else None
      return cls(child, where=where)
    if kind == 'callable_metric_with_where':
      cls = type(
          '_CustomResamplingMetric',
          (metrics.Metric,),
          {'get_samples': lambda self, df, split_by=None: ()},
      )
      return cls(children=child, where='y > 0')
    if kind in ('blocking_class_with_where', 'blocking_class_no_where'):
      cls = type(
          '_BlockingMetric',
          (metrics.Metric,),
          {'_blocks_global_filter': True},
      )
      where = 'y > 0' if kind == 'blocking_class_with_where' else None
      return cls(children=child, where=where)
    if kind == 'blocking_instance':
      m = operations.Operation(child)
      m._blocks_global_filter = True
      return m
    if kind == 'metric_list_with_poisson_bootstrap':
      return metrics.MetricList([
          operations.PoissonBootstrap('u', child),
          metrics.Sum('y', where='x > 0'),
      ])
    if kind == 'non_callable_op_class':
      cls = type(
          '_NonCallableGetSamplesOp',
          (operations.Operation,),
          {'get_samples': 123},
      )
      return cls(child, where='y > 0')
    if kind == 'non_callable_metric_class':
      cls = type(
          '_NonCallableGetSamplesMetric',
          (metrics.Metric,),
          {'get_samples': None},
      )
      return cls(children=child, where='y > 0')
    if kind == 'non_callable_op_instance':
      m = operations.Operation(child)
      m.get_samples = None
      return m
    if kind == 'non_callable_metric_instance':
      m = metrics.Metric(children=child)
      m.get_samples = 123
      return m
    if kind == 'percent_change':
      return operations.PercentChange('cond', 'A', child, where='y > 0')
    if kind == 'absolute_change':
      return operations.AbsoluteChange('cond', 'A', child, where='y > 0')
    raise ValueError(f'Unknown test case kind: {kind}')

  @parameterized.named_parameters(
      (
          'poisson_bootstrap_with_where',
          'poisson_bootstrap_with_where',
          ['y > 0'],
      ),
      ('poisson_bootstrap_no_where', 'poisson_bootstrap_no_where', []),
      ('callable_ci_with_where', 'callable_ci_with_where', ['y > 0']),
      ('callable_ci_no_where', 'callable_ci_no_where', []),
      ('callable_op_with_where', 'callable_op_with_where', ['y > 0']),
      ('callable_op_no_where', 'callable_op_no_where', []),
      ('callable_metric_with_where', 'callable_metric_with_where', ['y > 0']),
      ('blocking_class_with_where', 'blocking_class_with_where', ['y > 0']),
      ('blocking_class_no_where', 'blocking_class_no_where', []),
      ('blocking_instance', 'blocking_instance', []),
      (
          'metric_list_with_poisson_bootstrap',
          'metric_list_with_poisson_bootstrap',
          [],
      ),
  )
  def test_blocks_child_filter_propagation(self, kind, expected_where):
    res = utils.get_global_filter(self._build_case(kind))
    self.assertEqual(res.where, expected_where)
    self.assertEqual(list(res), expected_where)
    self.assertEqual(bool(res), bool(expected_where))

  @parameterized.named_parameters(
      ('non_callable_op_class', 'non_callable_op_class', ['x > 0', 'y > 0']),
      (
          'non_callable_metric_class',
          'non_callable_metric_class',
          ['x > 0', 'y > 0'],
      ),
      ('non_callable_op_instance', 'non_callable_op_instance', ['x > 0']),
      (
          'non_callable_metric_instance',
          'non_callable_metric_instance',
          ['x > 0'],
      ),
      ('percent_change', 'percent_change', ['x > 0', 'y > 0']),
      ('absolute_change', 'absolute_change', ['x > 0', 'y > 0']),
  )
  def test_propagates_child_filters(self, kind, expected_where):
    res = utils.get_global_filter(self._build_case(kind))
    self.assertEqual(res.where, expected_where)

  def test_metric_list_sorts_intersected_child_filters(self):
    ml = metrics.MetricList(
        [
            metrics.Sum('x', where=('x > 0', 'z > 0', 'a > 0')),
            metrics.Count('y', where=('y > 0', 'z > 0', 'a > 0')),
        ],
        where='w > 0',
    )
    res_ml = utils.get_global_filter(ml)
    self.assertEqual(res_ml.where, ['a > 0', 'w > 0', 'z > 0'])
    self.assertEqual(list(res_ml), ['w > 0', 'a > 0', 'z > 0'])


class CacheKeyTest(parameterized.TestCase):

  def test_eq_distinguishes_hash_collisions(self):
    class CollidingKey:

      def __init__(self, value):
        self.value = value

      def __hash__(self):
        return 42

      def __eq__(self, other):
        return isinstance(other, CollidingKey) and self.value == other.value

    ck1 = utils.CacheKey(metrics.Sum('x'), 'k1', where='a > 0', split_by='grp')
    ck2 = utils.CacheKey(metrics.Sum('x'), 'k1', where='a > 0', split_by='grp')
    ck3 = utils.CacheKey(metrics.Sum('y'), 'k1', where='a > 0', split_by='grp')

    self.assertEqual(ck1, ck2)
    self.assertEqual(hash(ck1), hash(ck2))
    self.assertNotEqual(ck1, ck3)
    self.assertNotEqual(ck1, 'not-a-cache-key')

    ck_a = utils.CacheKey(metrics.Sum('x'), CollidingKey('a'))
    ck_b = utils.CacheKey(metrics.Sum('x'), CollidingKey('b'))
    cache = {ck_a: 'a', ck_b: 'b'}
    self.assertEqual(hash(ck_a), hash(ck_b))
    self.assertNotEqual(ck_a, ck_b)
    self.assertEqual(cache[ck_a], 'a')
    self.assertEqual(cache[ck_b], 'b')

  def test_init_does_not_mutate_slice_val_and_merges_extra_info(self):
    base_key = utils.CacheKey(
        metrics.Sum('x'),
        'k',
        slice_val={'a': 1},
        extra_info='base',
    )
    caller_slice = {'b': 2}
    wrapped = utils.CacheKey(
        metrics.Sum('x'),
        base_key,
        slice_val=caller_slice,
        extra_info=('ext1', 'ext2'),
    )

    self.assertEqual(caller_slice, {'b': 2})
    self.assertEqual(wrapped.slice_val, (('a', 1), ('b', 2)))
    self.assertEqual(wrapped.extra_info, ('base', 'ext1', 'ext2'))
    self.assertEqual(
        wrapped.fingerprint['extra_info'], ('base', 'ext1', 'ext2')
    )

    wrapped_str_extra = utils.CacheKey(
        metrics.Sum('x'), base_key, extra_info='next'
    )
    self.assertEqual(wrapped_str_extra.extra_info, ('base', 'next'))

  @parameterized.named_parameters(
      ('str', 'b > 0', {'b > 0'}, ('b > 0',)),
      (
          'iterable',
          ['c > 0', 'b > 0'],
          {'b > 0', 'c > 0'},
          ('b > 0', 'c > 0'),
      ),
      ('none', None, set(), ()),
  )
  def test_replace_where_normalizes_inputs_as_set(
      self, new_where, expected_where, expected_fingerprint
  ):
    orig = utils.CacheKey(metrics.Sum('x'), 'k', where='a > 0')
    replaced = orig.replace_where(new_where)

    self.assertIsInstance(replaced.where, set)
    self.assertEqual(replaced.where, expected_where)
    self.assertEqual(replaced.fingerprint['where'], expected_fingerprint)
    self.assertEqual(orig.where, {'a > 0'})

  def test_replace_where_allows_wrapping_in_cache_key(self):
    orig = utils.CacheKey(metrics.Sum('x'), 'k', where='a > 0')
    replaced = orig.replace_where('b > 0')
    wrapped = utils.CacheKey(metrics.Sum('x'), replaced, where='d > 0')

    self.assertEqual(wrapped.where, {'b > 0', 'd > 0'})
    self.assertEqual(wrapped.fingerprint['where'], ('b > 0', 'd > 0'))
    self.assertEqual(replaced.where, {'b > 0'})

  def test_replace_metric_strips_where_updates_type_and_repr(self):
    orig_metric = metrics.Sum('x')
    new_metric = metrics.Count('y', where='y > 0', name='cnt_y')
    orig = utils.CacheKey(orig_metric, 'k', where='z > 0', split_by='grp')

    replaced = orig.replace_metric(new_metric)
    expected = utils.CacheKey(new_metric, 'k', where='z > 0', split_by='grp')

    self.assertEqual(replaced, expected)
    self.assertEqual(hash(replaced), hash(expected))
    self.assertIs(replaced.metric_type, metrics.Count)
    self.assertIs(orig.metric_type, metrics.Sum)
    self.assertIn('cnt_y', repr(replaced))
    self.assertIn('sum(x)', repr(orig))

  def test_replace_methods_and_add_extra_info_do_not_mutate_original(self):
    orig = utils.CacheKey(
        metrics.Sum('x'),
        'k',
        where='a > 0',
        split_by='grp',
        extra_info=('e0',),
    )
    orig_repr = repr(orig)

    ck_key = orig.replace_key('k2')
    ck_key.add_extra_info('e1')
    ck_split = orig.replace_split_by(['grp', 'sub'])

    self.assertEqual(orig.key, 'k')
    self.assertEqual(orig.split_by, ('grp',))
    self.assertEqual(orig.extra_info, ('e0',))
    self.assertEqual(orig.fingerprint['key'], 'k')
    self.assertEqual(orig.fingerprint['split_by'], ('grp',))
    self.assertEqual(orig.fingerprint['extra_info'], ('e0',))
    self.assertEqual(repr(orig), orig_repr)

    self.assertEqual(ck_key.extra_info, ('e0', 'e1'))
    self.assertEqual(ck_key.fingerprint['extra_info'], ('e0', 'e1'))
    self.assertEqual(ck_split.split_by, ('grp', 'sub'))

  def test_find_all_in_cache_by_metric_type_compatibility(self):
    class LegacyKeyWithMetric:

      def __init__(self, metric):
        self.metric = metric

    sum_m = metrics.Sum('x')
    count_m = metrics.Count('x')
    ck_sum = utils.CacheKey(sum_m, 'k1')
    ck_count = utils.CacheKey(count_m, 'k2')
    self.assertFalse(hasattr(ck_sum, 'metric'))
    none_metric_key = LegacyKeyWithMetric(None)
    legacy_sum_key = LegacyKeyWithMetric(sum_m)

    host = metrics.Sum('x')
    host.cache = {
        ck_sum: 1,
        ck_count: 2,
        none_metric_key: 3,
        legacy_sum_key: 4,
    }

    found_sum = host.find_all_in_cache_by_metric_type(metrics.Sum)
    found_count = host.find_all_in_cache_by_metric_type(metrics.Count)

    self.assertEqual(found_sum, {ck_sum: 1, legacy_sum_key: 4})
    self.assertEqual(found_count, {ck_count: 2})

  def test_metric_with_none_name_works_in_cache_key_and_compute_on(self):
    class UnnamedMetric(metrics.Metric):

      def compute(self, df):
        return len(df)

    m = UnnamedMetric()
    m2 = UnnamedMetric(where='x > 1')
    ck = utils.CacheKey(m, 'k')
    replaced = ck.replace_metric(m2)

    self.assertIn('None', repr(ck))
    self.assertIn('None', repr(replaced))

    df = pd.DataFrame({'x': [1, 2]})
    testing.assert_frame_equal(m.compute_on(df), pd.DataFrame({None: [2]}))
    testing.assert_frame_equal(m2.compute_on(df), pd.DataFrame({None: [1]}))

  def test_clone_with_metadata_and_copy_metadata(self):
    def make_df():
      frame = pd.DataFrame({'val': [1.0, 2.0]})
      utils.set_df_attr(
          frame, utils.CHANGE_BASE_ATTR, pd.DataFrame({'b': [3.0]})
      )
      frame.display = (lambda self: f'df:{self.iloc[0, 0]}').__get__(frame)
      return frame

    def make_series():
      ser = pd.Series([10.0, 20.0], name='s')
      utils.set_df_attr(ser, utils.CHANGE_BASE_ATTR, pd.DataFrame({'b': [4.0]}))
      ser.display = (lambda self: f'series:{self.iloc[0]}').__get__(ser)
      return ser

    with self.subTest('dataframe_and_series_metadata_isolated'):
      df = make_df()
      ser = make_series()
      cloned_df = utils.clone_with_metadata(df)
      cloned_ser = utils.clone_with_metadata(ser)
      self.assertEqual(cloned_df.display(), 'df:1.0')
      self.assertEqual(cloned_ser.display(), 'series:10.0')
      cloned_df.iloc[0, 0] = 99.0
      cloned_ser.iloc[0] = 88.0
      getattr(cloned_df, utils.CHANGE_BASE_ATTR).iloc[0, 0] = -1.0
      getattr(cloned_ser, utils.CHANGE_BASE_ATTR).iloc[0, 0] = -2.0
      self.assertEqual(df.iloc[0, 0], 1.0)
      self.assertEqual(ser.iloc[0], 10.0)
      self.assertEqual(getattr(df, utils.CHANGE_BASE_ATTR).iloc[0, 0], 3.0)
      self.assertEqual(getattr(ser, utils.CHANGE_BASE_ATTR).iloc[0, 0], 4.0)
      self.assertEqual(cloned_df.display(), 'df:99.0')
      self.assertEqual(cloned_ser.display(), 'series:88.0')

    with self.subTest('list_and_tuple_cloning'):
      df = make_df()
      ser = make_series()
      cloned_list = utils.clone_with_metadata([df, ser])
      cloned_tuple = utils.clone_with_metadata((df, ser))
      self.assertIsInstance(cloned_list, list)
      self.assertIsInstance(cloned_tuple, tuple)
      self.assertIsNot(cloned_list[0], df)
      self.assertIsNot(cloned_tuple[1], ser)
      cloned_list[0].iloc[0, 0] = 55.0
      cloned_tuple[1].iloc[0] = 66.0
      self.assertEqual(df.iloc[0, 0], 1.0)
      self.assertEqual(ser.iloc[0], 10.0)
      self.assertEqual(cloned_tuple[1].display(), 'series:66.0')

    with self.subTest('dict_cloning'):
      df = make_df()
      ser = make_series()
      orig_dict = {'df': df, 'nested': [ser]}
      cloned_dict = utils.clone_with_metadata(orig_dict)
      self.assertIsNot(cloned_dict, orig_dict)
      self.assertIsNot(cloned_dict['df'], df)
      self.assertIsNot(cloned_dict['nested'], orig_dict['nested'])
      self.assertIsNot(cloned_dict['nested'][0], ser)
      cloned_dict['df'].iloc[0, 0] = 77.0
      cloned_dict['nested'][0].iloc[0] = 88.0
      self.assertEqual(df.iloc[0, 0], 1.0)
      self.assertEqual(ser.iloc[0], 10.0)
      self.assertEqual(cloned_dict['nested'][0].display(), 'series:88.0')

    with self.subTest('scalar_passthrough'):
      df = make_df()
      self.assertEqual(utils.clone_with_metadata(42), 42)
      self.assertIsNone(utils.clone_with_metadata(None))
      self.assertEqual(utils.copy_meterstick_metadata(df, 42), 42)


class _FakePipelineResult:

  def __init__(self):
    self.wait_called = 0

  def wait_until_finish(self):
    self.wait_called += 1


class _FakePipeline:

  def __init__(self, result=None):
    self._result = result or _FakePipelineResult()

  def run(self):
    return self._result


class _FakePCollection:

  def __init__(self, element_type=object):
    self.element_type = element_type


@unittest.skipIf(beam is None, 'apache_beam is not installed')
class PcollectionToDfViaFileIoTest(parameterized.TestCase):

  def test_uses_unique_run_dir_and_run_tag_labels(self):
    out_dir = self.create_tempdir().full_path
    fake_pcol = _FakePCollection()
    with (
        mock.patch.object(
            beam_convert, 'to_dataframe', return_value=fake_pcol
        ) as mock_to_df,
        mock.patch.object(beam_io, 'to_csv') as mock_to_csv,
    ):
      utils.pcollection_to_df_via_file_io(
          fake_pcol, _FakePipeline(), out_dir, cleanup=False
      )
      utils.pcollection_to_df_via_file_io(
          fake_pcol, _FakePipeline(), out_dir, cleanup=False
      )
    self.assertEqual(mock_to_df.call_count, 2)
    self.assertEqual(mock_to_csv.call_count, 2)
    df_label_1 = mock_to_df.call_args_list[0][1]['label']
    df_label_2 = mock_to_df.call_args_list[1][1]['label']
    csv_path_1 = mock_to_csv.call_args_list[0][0][1]
    csv_path_2 = mock_to_csv.call_args_list[1][0][1]
    csv_label_1 = mock_to_csv.call_args_list[0][0][2]
    self.assertNotEqual(df_label_1, df_label_2)
    self.assertNotEqual(csv_path_1, csv_path_2)
    self.assertTrue(df_label_1.startswith('to df '))
    self.assertTrue(csv_label_1.startswith('to csv '))
    self.assertIn(
        'meterstick_pcol_', os.path.basename(os.path.dirname(csv_path_1))
    )
    self.assertEqual(os.path.basename(csv_path_1), 'output')

  def test_wait_until_finish_sorts_shards_and_escapes_globs(self):
    out_dir = os.path.join(self.create_tempdir().full_path, 'dir[1]*?')
    os.makedirs(out_dir)
    fake_result = _FakePipelineResult()
    fake_pipeline = _FakePipeline(fake_result)
    fake_pcol = _FakePCollection()

    def _write_two_shards(_, output_path, *_args, **_kwargs):
      pd.DataFrame({'a': [2]}).to_csv(
          f'{output_path}-00001-of-00002', index=False
      )
      pd.DataFrame({'a': [1]}).to_csv(
          f'{output_path}-00000-of-00002', index=False
      )

    with (
        mock.patch.object(beam_convert, 'to_dataframe', return_value=fake_pcol),
        mock.patch.object(beam_io, 'to_csv', side_effect=_write_two_shards),
    ):
      df = utils.pcollection_to_df_via_file_io(
          fake_pcol, fake_pipeline, out_dir, cleanup=True
      )
    self.assertEqual(fake_result.wait_called, 1)
    testing.assert_frame_equal(df, pd.DataFrame({'a': [1, 2]}))

  def test_empty_shards_returns_empty_dataframe(self):
    out_dir = self.create_tempdir().full_path
    fake_pipeline = _FakePipeline()
    fake_pcol = _FakePCollection()
    with (
        mock.patch.object(beam_convert, 'to_dataframe', return_value=fake_pcol),
        mock.patch.object(beam_io, 'to_csv'),
    ):
      df = utils.pcollection_to_df_via_file_io(
          fake_pcol, fake_pipeline, out_dir, cleanup=False
      )
    self.assertTrue(df.empty)

  def test_read_csv_failure_still_cleans_up_temp_dir(self):
    out_dir = self.create_tempdir().full_path
    fake_pipeline = _FakePipeline()
    fake_pcol = _FakePCollection()

    def _write_shard(_, output_path, *_args, **_kwargs):
      pd.DataFrame({'a': [1]}).to_csv(
          f'{output_path}-00000-of-00001', index=False
      )

    with (
        mock.patch.object(beam_convert, 'to_dataframe', return_value=fake_pcol),
        mock.patch.object(beam_io, 'to_csv', side_effect=_write_shard),
        mock.patch.object(pd, 'read_csv', side_effect=RuntimeError('boom')),
    ):
      with self.assertRaisesRegex(RuntimeError, 'boom'):
        utils.pcollection_to_df_via_file_io(
            fake_pcol, fake_pipeline, out_dir, cleanup=True
        )
    self.assertEmpty(glob.glob(os.path.join(out_dir, '*')))


class ParseAuxiliaryColTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          'nested_mul',
          (('x', '+', 'y'), '*', ('y', '+', 'x')),
          False,
          '((x + y) * (x + y))',
          [25.0, 49.0, 81.0],
          None,
      ),
      (
          'nested_add',
          (('x', '+', 'y'), '+', ('y', '+', 'x')),
          False,
          '((x + y) + (x + y))',
          [10.0, 14.0, 18.0],
          None,
      ),
      (
          'cow_mul',
          ('x', '*', 'x'),
          True,
          '(x * x)',
          [1.0, 4.0, 9.0],
          'x',
      ),
      (
          'cow_add',
          ('x', '+', 'x'),
          True,
          '(x + x)',
          [2.0, 4.0, 6.0],
          'x',
      ),
  )
  def test_same_operand_series(
      self, expr, copy_on_write, expected_name, expected_vals, expected_col_name
  ):
    df = pd.DataFrame({'x': [1.0, 2.0, 3.0], 'y': [4.0, 5.0, 6.0]})
    with pd.option_context('mode.copy_on_write', copy_on_write):
      name, res = utils.parse_auxiliary_col(expr, df)
    self.assertEqual(name, expected_name)
    testing.assert_series_equal(
        res, pd.Series(expected_vals, name=expected_col_name)
    )


if __name__ == '__main__':
  absltest.main()

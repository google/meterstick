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
"""Tests for confidence_interval_display."""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import contextlib
import decimal
import importlib
import importlib.abc
import io
import sys
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from meterstick import confidence_interval_display
import numpy as np
import pandas as pd
from pandas import testing

DF_WITH_DIMENSIONS = pd.DataFrame({
    'CI_Lower': [None, None, -5.035, 0.73],
    'CI_Upper': [None, None, 2.235, 4.85],
    'Control_Id': ['expr_foo', 'expr_foo', 'expr_foo', 'expr_foo'],
    'Control_Value': [None, None, 0.780933, 0.21599],
    'Country': ['GB', 'US', 'GB', 'US'],
    'Type': ['WEB', 'WEB', 'WEB', 'WEB'],
    'Experiment_Id': ['expr_foo', 'expr_foo', 42, 42],
    'Is_Control': [True, True, False, False],
    'Metric': ['PLA_CONV_CVR', 'PLA_CONV_CVR', 'PLA_CONV_CVR', 'PLA_CONV_CVR'],
    'Ratio': [None, None, -1.4, 2.79],
    'Value': [0.787, 0.216, 0.77, 0.222026],
})
DF_NO_DIMENSION = pd.DataFrame({
    'CI_Lower': [None, 5],
    'CI_Upper': [None, 15.000],
    'Control_Id': ['expr_foo', 'expr_foo'],
    'Control_Value': [None, 1],
    'Experiment_Id': [2, 'expr_bar'],
    'Is_Control': [True, False],
    'Metric': ['metric_foo', 'metric_foo'],
    'Ratio': [None, 10],
    'Value': [1, 1.10]
})
LINE_BREAK = confidence_interval_display.LINE_BREAK


class _BlockIPythonFinder(importlib.abc.MetaPathFinder):
  """MetaPathFinder that blocks IPython imports and records attempts."""

  def __init__(self):
    self.attempted = []

  def find_spec(self, fullname, path, target=None):
    del path, target
    if fullname == 'IPython' or fullname.startswith('IPython.'):
      self.attempted.append(fullname)
      raise ModuleNotFoundError(f'No module named {fullname!r}', name=fullname)
    return None


@contextlib.contextmanager
def _block_ipython():
  """Temporarily blocks IPython imports and clears cached IPython modules."""
  finder = _BlockIPythonFinder()
  saved = {
      name: sys.modules.pop(name)
      for name in list(sys.modules)
      if name == 'IPython' or name.startswith('IPython.')
  }
  sys.meta_path.insert(0, finder)
  try:
    yield finder
  finally:
    sys.meta_path.remove(finder)
    for name in list(sys.modules):
      if name == 'IPython' or name.startswith('IPython.'):
        del sys.modules[name]
    sys.modules.update(saved)


@contextlib.contextmanager
def _patch_ipython_display():
  """Patches IPython.display.display, stubbing IPython when unavailable."""
  try:
    import IPython.display as ipython_display  # pylint: disable=g-import-not-at-top
  except ImportError:
    stub_ipython = types.ModuleType('IPython')
    stub_ipython.__path__ = []
    stub_display = types.ModuleType('IPython.display')

    class _FakeHTML:

      def __init__(self, data=None, **kwargs):
        del kwargs
        self.data = data

    mock_display = mock.MagicMock()
    stub_display.HTML = _FakeHTML
    stub_display.display = mock_display
    stub_ipython.display = stub_display
    with mock.patch.dict(
        sys.modules,
        {'IPython': stub_ipython, 'IPython.display': stub_display},
    ):
      yield mock_display
    return

  with mock.patch.object(
      ipython_display, 'display', autospec=True
  ) as mock_display:
    yield mock_display


class DisplayMetricsTest(parameterized.TestCase):

  def test_normal(self):
    expected = pd.DataFrame(
        {
            'Country': [
                '<div>GB</div>',
                '<div>GB</div>',
                '<div>US</div>',
                '<div>US</div>',
            ],
            'Experiment_Id': [
                '<div>expr_foo</div>',
                '<div>42</div>',
                '<div>expr_foo</div>',
                '<div>42</div>',
            ],
            'PLA_CONV_CVR': [
                '<div class="ci-display-cell">0.7870</div>',
                LINE_BREAK.join((
                    '<div class="ci-display-cell"><div>0.7700',
                    '<span class="ci-display-ratio">-1.4000</span>',
                    (
                        '<span class="ci-display-ci-range">[-5.0350,'
                        ' 2.2350]</span></div></div>'
                    ),
                )),
                '<div class="ci-display-cell">0.2160</div>',
                LINE_BREAK.join((
                    (
                        '<div class="ci-display-good-change'
                        ' ci-display-cell"><div>0.2220'
                    ),
                    '<span class="ci-display-ratio">2.7900</span>',
                    (
                        '<span class="ci-display-ci-range">[0.7300,'
                        ' 4.8500]</span></div></div>'
                    ),
                )),
            ],
        },
        columns=['Country', 'Experiment_Id', 'PLA_CONV_CVR'],
    )
    actual = confidence_interval_display.get_formatted_df(
        DF_WITH_DIMENSIONS,
        dims=['Country'],
        aggregate_dimensions=False,
        show_control=True,
        ctrl_id='expr_foo',
        auto_add_description=False)
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_add_control_rows_on_no_cotrol_rows(self):
    expected = pd.DataFrame({
        'CI_Lower': [5.0, np.nan],
        'CI_Upper': [15.0, np.nan],
        'Control_Id': ['expr_foo', 'expr_foo'],
        'Control_Value': [1.0, np.nan],
        'Experiment_Id': ['expr_bar', 'expr_foo'],
        'Is_Control': [False, True],
        'Metric': ['metric_foo', 'metric_foo'],
        'Ratio': [10.0, np.nan],
        'Value': [1.1, 1.0]
    })
    actual = confidence_interval_display.add_control_rows(
        DF_NO_DIMENSION[~DF_NO_DIMENSION.Is_Control], []).reset_index(drop=True)
    testing.assert_frame_equal(expected, actual)

  def test_add_control_rows_on_partial_cotrol_rows(self):
    expected = pd.DataFrame({
        'CI_Lower': [-5.035, 0.73, np.nan, np.nan],
        'CI_Upper': [2.235, 4.85, np.nan, np.nan],
        'Control_Id': ['expr_foo'] * 4,
        'Control_Value': [0.780933, 0.21599, np.nan, np.nan],
        'Country': ['GB', 'US', 'GB', 'US'],
        'Type': ['WEB'] * 4,
        'Experiment_Id': [42, 42, 'expr_foo', 'expr_foo'],
        'Is_Control': [False, False, True, True],
        'Metric': ['PLA_CONV_CVR'] * 4,
        'Ratio': [-1.4, 2.79, np.nan, np.nan],
        'Value': [0.77, 0.222026, 0.780933, 0.216],
    })
    actual = confidence_interval_display.add_control_rows(
        DF_WITH_DIMENSIONS[1:], ['Country', 'Type']
    ).reset_index(drop=True)
    testing.assert_frame_equal(expected, actual)

  def test_add_control_rows_on_full_cotrol_rows(self):
    expected = pd.concat([
        DF_WITH_DIMENSIONS[~DF_WITH_DIMENSIONS.Is_Control],
        DF_WITH_DIMENSIONS[DF_WITH_DIMENSIONS.Is_Control]
    ])
    actual = confidence_interval_display.add_control_rows(
        DF_WITH_DIMENSIONS, ['Country'])
    testing.assert_frame_equal(expected, actual)

  def test_add_control_rows_rejects_inconsistent_control_values(self):
    df = pd.DataFrame({
        'CI_Lower': [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
        'CI_Upper': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        'Control_Id': ['ctrl'] * 6,
        'Control_Value': [0.05, 0.95, 0.1, 0.1 + 1e-4, 0.0, 1e-5 + 1e-9],
        'Country': ['GB', 'GB', 'US', 'US', 'FR', 'FR'],
        'Experiment_Id': ['t1', 't2', 't1', 't2', 't1', 't2'],
        'Is_Control': [False] * 6,
        'Metric': ['CTR'] * 6,
        'Ratio': [0.0] * 6,
        'Value': [0.1, 0.2, 0.15, 0.25, 0.05, 0.06],
    })
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      actual = confidence_interval_display.add_control_rows(
          df, ['Country']
      ).reset_index(drop=True)
    testing.assert_frame_equal(df, actual)
    self.assertIn(
        'Warning: Metric "CTR" of control ctrl in slice (\'GB\',) has'
        ' inconsistent control values. Skip.',
        stdout.getvalue(),
    )
    self.assertIn(
        'Warning: Metric "CTR" of control ctrl in slice (\'US\',) has'
        ' inconsistent control values. Skip.',
        stdout.getvalue(),
    )
    self.assertIn(
        'Warning: Metric "CTR" of control ctrl in slice (\'FR\',) has'
        ' inconsistent control values. Skip.',
        stdout.getvalue(),
    )

  def test_add_control_rows_keeps_consistent_and_exact_threshold_control_values(
      self,
  ):
    df = pd.DataFrame({
        'CI_Lower': [-1.0, -1.0, -1.0, -1.0],
        'CI_Upper': [1.0, 1.0, 1.0, 1.0],
        'Control_Id': ['ctrl', 'ctrl', 'ctrl', 'ctrl'],
        'Control_Value': [0.5, 0.5 + 5e-6, 0.0, 1e-5],
        'Country': ['GB', 'GB', 'US', 'US'],
        'Experiment_Id': ['t1', 't2', 't1', 't2'],
        'Is_Control': [False, False, False, False],
        'Metric': ['CTR', 'CTR', 'CTR', 'CTR'],
        'Ratio': [0.0, 0.0, 0.0, 0.0],
        'Value': [0.51, 0.52, 0.01, 0.02],
    })
    expected = pd.DataFrame({
        'CI_Lower': [-1.0, -1.0, -1.0, -1.0, np.nan, np.nan],
        'CI_Upper': [1.0, 1.0, 1.0, 1.0, np.nan, np.nan],
        'Control_Id': ['ctrl'] * 6,
        'Control_Value': [0.5, 0.5 + 5e-6, 0.0, 1e-5, np.nan, np.nan],
        'Country': ['GB', 'GB', 'US', 'US', 'GB', 'US'],
        'Experiment_Id': ['t1', 't2', 't1', 't2', 'ctrl', 'ctrl'],
        'Is_Control': [False, False, False, False, True, True],
        'Metric': ['CTR'] * 6,
        'Ratio': [0.0, 0.0, 0.0, 0.0, np.nan, np.nan],
        'Value': [0.51, 0.52, 0.01, 0.02, 0.5, 0.0],
    })
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      actual = confidence_interval_display.add_control_rows(
          df, ['Country']
      ).reset_index(drop=True)
    self.assertEqual(stdout.getvalue(), '')
    testing.assert_frame_equal(expected, actual)

  def test_get_formatted_df_auto_decide_control_vals_skips_inconsistent_slice(
      self,
  ):
    df = pd.DataFrame({
        'CI_Lower': [-1.0, -1.0, -1.0, -1.0],
        'CI_Upper': [1.0, 1.0, 1.0, 1.0],
        'Control_Value': [0.05, 0.95, 0.0, 1e-5],
        'Country': ['GB', 'GB', 'US', 'US'],
        'Experiment_Id': ['t1', 't2', 't1', 't2'],
        'Metric': ['CTR', 'CTR', 'CTR', 'CTR'],
        'Ratio': [0.0, 0.0, 0.0, 0.0],
        'Value': [0.1, 0.2, 0.01, 0.02],
    })
    expected = pd.DataFrame(
        {
            'Country': ['GB', 'GB', 'US', 'US', 'US'],
            'Experiment_Id': ['t1', 't2', 'ctrl', 't1', 't2'],
            'CTR': [
                (0.1, 0.0, -1.0, 1.0),
                (0.2, 0.0, -1.0, 1.0),
                (0.0, None, None, None),
                (0.01, 0.0, -1.0, 1.0),
                (0.02, 0.0, -1.0, 1.0),
            ],
        },
        columns=['Country', 'Experiment_Id', 'CTR'],
    )
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      actual = confidence_interval_display.get_formatted_df(
          df,
          dims=['Country'],
          aggregate_dimensions=False,
          show_control=True,
          ctrl_id='ctrl',
          auto_decide_control_vals=True,
          auto_add_description=False,
          return_pre_agg_df=True,
      )
    testing.assert_frame_equal(expected, actual, check_names=False)
    self.assertIn(
        'Warning: Metric "CTR" of control ctrl in slice (\'GB\',) has'
        ' inconsistent control values. Skip.',
        stdout.getvalue(),
    )
    self.assertNotIn("('US',)", stdout.getvalue())

  def test_display_df_with_dimensions(self):
    expected = pd.DataFrame(
        {
            'Dimensions': [{
                'Dim_1': 'GB',
                'Experiment_Id': 'expr_foo',
                'Is_Control': True,
                'Dim_2': 'WEB'
            }, {
                'Dim_1': 'GB',
                'Experiment_Id': 42,
                'Is_Control': False,
                'Dim_2': 'WEB'
            }, {
                'Dim_1': 'US',
                'Experiment_Id': 'expr_foo',
                'Is_Control': True,
                'Dim_2': 'WEB'
            }, {
                'Dim_1': 'US',
                'Experiment_Id': 42,
                'Is_Control': False,
                'Dim_2': 'WEB'
            }],
            'PLA_CONV_CVR': [(0.787, None, None, None),
                             (0.77, -1.4, -5.035, 2.235),
                             (0.216, None, None, None),
                             (0.222026, 2.79, 0.73, 4.85)]
        },
        columns=['Dimensions', 'PLA_CONV_CVR'])
    actual = confidence_interval_display.get_formatted_df(
        DF_WITH_DIMENSIONS,
        dims=['Country', 'Type'],
        aggregate_dimensions=True,
        show_control=True,
        ctrl_id='expr_foo',
        auto_add_description=False,
        return_pre_agg_df=True)
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_flip_color(self):
    expected = pd.DataFrame(
        {
            'Country': [
                '<div>GB</div>',
                '<div>GB</div>',
                '<div>US</div>',
                '<div>US</div>',
            ],
            'Experiment_Id': [
                '<div>expr_foo</div>',
                '<div>42</div>',
                '<div>expr_foo</div>',
                '<div>42</div>',
            ],
            'PLA_CONV_CVR': [
                '<div class="ci-display-cell">0.7870</div>',
                LINE_BREAK.join((
                    '<div class="ci-display-cell"><div>0.7700',
                    '<span class="ci-display-ratio">-1.4000</span>',
                    (
                        '<span class="ci-display-ci-range">[-5.0350,'
                        ' 2.2350]</span></div></div>'
                    ),
                )),
                '<div class="ci-display-cell">0.2160</div>',
                LINE_BREAK.join((
                    (
                        '<div class="ci-display-bad-change'
                        ' ci-display-cell"><div>0.2220'
                    ),
                    '<span class="ci-display-ratio">2.7900</span>',
                    (
                        '<span class="ci-display-ci-range">[0.7300,'
                        ' 4.8500]</span></div></div>'
                    ),
                )),
            ],
        },
        columns=['Country', 'Experiment_Id', 'PLA_CONV_CVR'],
    )
    actual = confidence_interval_display.get_formatted_df(
        DF_WITH_DIMENSIONS,
        dims=['Country'],
        aggregate_dimensions=False,
        flip_color=['PLA_CONV_CVR'],
        show_control=True,
        ctrl_id='expr_foo',
        auto_add_description=False)
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_display_expr_info(self):
    expected = pd.DataFrame(
        {
            'Country': ['GB', 'GB', 'US', 'US'],
            'Control_Id': ['expr_foo'] * 4,
            'Experiment_Id': ['expr_foo', 42, 'expr_foo', 42],
            'Is_Control': [True, False, True, False],
            'Type': ['WEB', 'WEB', 'WEB', 'WEB'],
            'PLA_CONV_CVR': [(0.787, None, None, None),
                             (0.77, -1.4, -5.035, 2.235),
                             (0.216, None, None, None),
                             (0.222026, 2.79, 0.73, 4.85)]
        },
        columns=[
            'Country', 'Type', 'Control_Id', 'Is_Control', 'Experiment_Id',
            'PLA_CONV_CVR'
        ])
    actual = confidence_interval_display.get_formatted_df(
        DF_WITH_DIMENSIONS,
        dims=['Country', 'Type'],
        aggregate_dimensions=False,
        show_control=True,
        ctrl_id={'expr_foo': [42, 'not existed']},
        display_expr_info=True,
        auto_add_description=False,
        return_pre_agg_df=True)
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_auto_add_description(self):
    expected = pd.DataFrame(
        {
            'Country': ['GB', 'GB', 'US', 'US'],
            'Control_Id': ['expr_foo'] * 4,
            'Experiment_Id': ['expr_foo', 42, 'expr_foo', 42],
            'Is_Control': [True, False, True, False],
            'Type': ['WEB', 'WEB', 'WEB', 'WEB'],
            'Description': ['Control', 'Not Control'] * 2,
            'PLA_CONV_CVR': [(0.787, None, None, None),
                             (0.77, -1.4, -5.035, 2.235),
                             (0.216, None, None, None),
                             (0.222026, 2.79, 0.73, 4.85)]
        },
        columns=[
            'Country', 'Type', 'Control_Id', 'Is_Control', 'Experiment_Id',
            'Description', 'PLA_CONV_CVR'
        ])
    actual = confidence_interval_display.get_formatted_df(
        DF_WITH_DIMENSIONS,
        dims=['Country', 'Type'],
        aggregate_dimensions=False,
        show_control=True,
        ctrl_id={'expr_foo': [42, 'not existed']},
        display_expr_info=True,
        return_pre_agg_df=True)
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_display_df_with_dimensions_aggregate_dimensions_false(self):
    expected = pd.DataFrame(
        {
            'Country': ['GB', 'GB', 'US', 'US'],
            'Experiment_Id': ['expr_foo', 42, 'expr_foo', 42],
            'Type': ['WEB', 'WEB', 'WEB', 'WEB'],
            'PLA_CONV_CVR': [(0.787, None, None, None),
                             (0.77, -1.4, -5.035, 2.235),
                             (0.216, None, None, None),
                             (0.222026, 2.79, 0.73, 4.85)]
        },
        columns=['Country', 'Type', 'Experiment_Id', 'PLA_CONV_CVR'])
    actual = confidence_interval_display.get_formatted_df(
        DF_WITH_DIMENSIONS,
        dims=['Country', 'Type'],
        aggregate_dimensions=False,
        show_control=True,
        ctrl_id={'expr_foo': [42, 'not existed']},
        auto_add_description=False,
        return_pre_agg_df=True)
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_display_df_with_dimensions_show_control_false(self):
    expected = pd.DataFrame(
        {
            'PLA_CONV_CVR': [(None, -1.4, -5.035, 2.235),
                             (None, 2.79, 0.73, 4.85)],
            'Country': ['GB', 'US'],
            'Experiment_Id': [42, 42],
            'Type': ['WEB', 'WEB']
        },
        columns=['Country', 'Type', 'Experiment_Id', 'PLA_CONV_CVR'])
    actual = confidence_interval_display.get_formatted_df(
        DF_WITH_DIMENSIONS,
        dims=['Country', 'Type'],
        aggregate_dimensions=False,
        show_control=False,
        ctrl_id='expr_foo',
        auto_add_description=False,
        return_pre_agg_df=True)
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_display_df_with_dimensions_show_control_false_show_metric_value(
      self,
  ):
    expected = pd.DataFrame(
        {
            'PLA_CONV_CVR': [
                (0.77, -1.4, -5.035, 2.235),
                (0.222026, 2.79, 0.73, 4.85),
            ],
            'Country': ['GB', 'US'],
            'Experiment_Id': [42, 42],
            'Type': ['WEB', 'WEB'],
        },
        columns=['Country', 'Type', 'Experiment_Id', 'PLA_CONV_CVR'],
    )
    actual = confidence_interval_display.get_formatted_df(
        DF_WITH_DIMENSIONS,
        dims=['Country', 'Type'],
        aggregate_dimensions=False,
        show_control=False,
        ctrl_id='expr_foo',
        auto_add_description=False,
        show_metric_value_when_control_hidden=True,
        return_pre_agg_df=True,
    )
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_display_df_no_dimension(self):
    expected = pd.DataFrame(
        {
            'Dimensions': [{
                'Experiment_Id': 2,
                'Is_Control': True
            }, {
                'Experiment_Id': 'expr_bar',
                'Is_Control': False
            }],
            'metric_foo': [(1.0, None, None, None), (1.1, 10.0, 5.0, 15.0)]
        },
        columns=['Dimensions', 'metric_foo'])
    actual = confidence_interval_display.get_formatted_df(
        DF_NO_DIMENSION,
        dims=['Country', 'Type'],
        aggregate_dimensions=True,
        show_control=True,
        ctrl_id=2,
        auto_add_description=False,
        return_pre_agg_df=True)
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_display_using_ci_range(self):
    expected = confidence_interval_display.get_formatted_df(
        DF_NO_DIMENSION,
        dims=['Country', 'Type'],
        aggregate_dimensions=True,
        show_control=True,
        ctrl_id=2,
        auto_add_description=False,
        return_pre_agg_df=True)
    df_no_ci = DF_NO_DIMENSION.copy()
    df_no_ci['CI_Range'] = df_no_ci['CI_Upper'] - df_no_ci['CI_Lower']
    del df_no_ci['CI_Upper'], df_no_ci['CI_Lower']
    actual = confidence_interval_display.get_formatted_df(
        df_no_ci,
        dims=['Country', 'Type'],
        aggregate_dimensions=True,
        show_control=True,
        ctrl_id=2,
        auto_add_description=False,
        return_pre_agg_df=True)
    testing.assert_frame_equal(expected, actual)

  def test_display_df_no_dimension_aggregate_dimensions_false(self):
    expected = pd.DataFrame(
        {
            'Experiment_Id': [2, 'expr_bar'],
            'metric_foo': [(1.0, None, None, None), (1.1, 10.0, 5.0, 15.0)]
        },
        columns=['Experiment_Id', 'metric_foo'])
    actual = confidence_interval_display.get_formatted_df(
        DF_NO_DIMENSION,
        dims=['Country', 'Type'],
        aggregate_dimensions=False,
        show_control=True,
        ctrl_id=2,
        auto_add_description=False,
        return_pre_agg_df=True)
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_display_df_no_dimension_show_control_false(self):
    expected = pd.DataFrame(
        {
            'Experiment_Id': ['expr_bar'],
            'metric_foo': [(None, 10.0, 5.0, 15.0)]
        },
        columns=['Experiment_Id', 'metric_foo'])
    actual = confidence_interval_display.get_formatted_df(
        DF_NO_DIMENSION,
        dims=['Country', 'Type'],
        aggregate_dimensions=False,
        show_control=False,
        ctrl_id=2,
        auto_add_description=False,
        return_pre_agg_df=True)
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_display_df_no_dimension_show_control_false_show_metric_value(self):
    expected = pd.DataFrame(
        {'Experiment_Id': ['expr_bar'], 'metric_foo': [(1.1, 10.0, 5.0, 15.0)]},
        columns=['Experiment_Id', 'metric_foo'],
    )
    actual = confidence_interval_display.get_formatted_df(
        DF_NO_DIMENSION,
        dims=['Country', 'Type'],
        aggregate_dimensions=False,
        show_control=False,
        ctrl_id=2,
        auto_add_description=False,
        show_metric_value_when_control_hidden=True,
        return_pre_agg_df=True,
    )
    testing.assert_frame_equal(expected, actual, check_names=False)

  def test_metric_formatter_with_no_ratio(self):
    expected = '<div class="ci-display-cell">1.2000</div>'
    actual = confidence_interval_display.MetricFormatter()(
        (1.2, None, None, None))
    self.assertEqual(expected, actual)

  def test_metric_formatter_with_no_value(self):
    expected = LINE_BREAK.join((
        '<div class="ci-display-good-change ci-display-cell"><div><div>-</div>',
        '<span class="ci-display-ratio">1.2000</span>',
        '<span class="ci-display-ci-range">[1.0000, 1.4000]</span></div></div>',
    ))
    actual = confidence_interval_display.MetricFormatter()((None, 1.2, 1, 1.4))
    self.assertEqual(expected, actual)

  def test_metric_formatter_with_percentage_value_and_absolute_ratio(self):
    expected = ('<div class="ci-display-good-change ci-display-cell"><div>'
                '24.44%' + LINE_BREAK +
                '<span class="ci-display-ratio">1.2000</span>' + LINE_BREAK +
                '<span class="ci-display-ci-range">[1.0000, 1.4000]</span>' +
                '</div></div>')
    formats = {'Ratio': 'absolute', 'Value': 'percent'}
    actual = confidence_interval_display.MetricFormatter(formats)(
        (0.24444, 1.2, 1, 1.4))
    self.assertEqual(expected, actual)

  def test_metric_formatter_with_percentage_value_and_pp_ratio(self):
    expected = LINE_BREAK.join((
        '<div class="ci-display-good-change ci-display-cell"><div>24.44%',
        '<span class="ci-display-ratio">1.20pp</span>',
        '<span class="ci-display-ci-range">[1.00, 1.40] pp</span></div></div>'))
    formats = {'Ratio': 'pp', 'Value': 'percent'}
    actual = confidence_interval_display.MetricFormatter(formats)(
        (0.24444, 1.2, 1, 1.4))
    self.assertEqual(expected, actual)

  def test_metric_formatter_with_custom_formatting(self):
    expected = LINE_BREAK.join(
        ('<div class="ci-display-good-change ci-display-cell"><div>constant',
         '<span class="ci-display-ratio">1</span>',
         '<span class="ci-display-ci-range">[1, 1]</span></div></div>'))
    formats = {'Ratio': '{:.0f}', 'Value': 'constant'}
    actual = confidence_interval_display.MetricFormatter(formats)(
        (0.24444, 1.2, 1, 1.4))
    self.assertEqual(expected, actual)

  def test_metric_formatter_with_positive_ci(self):
    expected = LINE_BREAK.join(
        ('<div class="ci-display-good-change ci-display-cell"><div>1.2000',
         '<span class="ci-display-ratio">1.1000</span>',
         '<span class="ci-display-ci-range">[1.0200, 1.1800]</span></div></div>'
        ))
    actual = confidence_interval_display.MetricFormatter()(
        (1.2, 1.1, 1.02, 1.18))
    self.assertEqual(expected, actual)

  def test_metric_formatter_with_negative_ci(self):
    expected = LINE_BREAK.join((
        '<div class="ci-display-bad-change ci-display-cell"><div>1.2000',
        '<span class="ci-display-ratio">-1.1000</span>',
        (
            '<span class="ci-display-ci-range">[-1.0200,'
            ' -1.1800]</span></div></div>'
        ),
    ))
    actual = confidence_interval_display.MetricFormatter()(
        (1.2, -1.1, -1.02, -1.18))
    self.assertEqual(expected, actual)

  def test_metric_formatter_with_na_cis(self):
    expected = LINE_BREAK.join(
        ('<div class="ci-display-cell"><div>24.44%',
         '<span class="ci-display-ratio">1.2000</span>',
         '<span class="ci-display-ci-range">[N/A, N/A]</span></div></div>'))
    formats = {'Ratio': 'absolute', 'Value': 'percent'}
    actual = confidence_interval_display.MetricFormatter(formats)(
        (0.24444, 1.2, None, None))
    self.assertEqual(expected, actual)

  def test_metric_formatter_with_positive_ci_flip_color(self):
    expected = LINE_BREAK.join(
        ('<div class="ci-display-bad-change ci-display-cell"><div>1.2000',
         '<span class="ci-display-ratio">1.1000</span>',
         '<span class="ci-display-ci-range">[1.0200, 1.1800]</span></div></div>'
        ))
    actual = confidence_interval_display.MetricFormatter(if_flip_color=True)(
        (1.2, 1.1, 1.02, 1.18))
    self.assertEqual(expected, actual)

  def test_metric_formatter_with_negative_ci_flip_color(self):
    expected = LINE_BREAK.join((
        '<div class="ci-display-good-change ci-display-cell"><div>1.2000',
        '<span class="ci-display-ratio">-1.1000</span>',
        (
            '<span class="ci-display-ci-range">[-1.0200,'
            ' -1.1800]</span></div></div>'
        ),
    ))
    actual = confidence_interval_display.MetricFormatter(if_flip_color=True)(
        (1.2, -1.1, -1.02, -1.18))
    self.assertEqual(expected, actual)

  def test_dimension_formatter(self):
    x = {
        'Dim_1': 'Mobile',
        'Dim_2': 'WEB',
        'Description': 'foo',
        'Experiment_Id': 42
    }
    expected = LINE_BREAK.join(
        ('<div><div><span class="ci-display-description-text">foo</span>',
         '<span class="ci-display-experiment-id">42</span>',
         '<span class="ci-display-dimension">Mobile * WEB</span></div></div>'))
    actual = confidence_interval_display.dimension_formatter(x)
    self.assertEqual(expected, actual)

  def test_dimension_formatter_with_missing_field(self):
    x = {
        'Dim_1': 'Mobile',
        'Dim_2': 'WEB',
        'Experiment_Id': 42
    }  # No description.
    expected = LINE_BREAK.join(
        ('<div><div><span class="ci-display-experiment-id">42</span>',
         '<span class="ci-display-dimension">Mobile * WEB</span></div></div>'))
    actual = confidence_interval_display.dimension_formatter(x)
    self.assertEqual(expected, actual)

  def test_resolve_metric_format_none(self):
    self.assertIsNone(
        confidence_interval_display._resolve_metric_format('Clicks', None)
    )

  def test_resolve_metric_format_flat_dict(self):
    flat_format = {'Value': 'absolute', 'Ratio': 'percent'}
    self.assertEqual(
        confidence_interval_display._resolve_metric_format(
            'Clicks', flat_format
        ),
        flat_format,
    )

  def test_resolve_metric_format_per_metric(self):
    per_metric = {
        'Clicks': {'Value': '{:0.0f}', 'Ratio': '{:.2f}%'},
        'CTR': {'Value': '{:.4f}', 'Ratio': '{:.4f}%'},
    }
    self.assertEqual(
        confidence_interval_display._resolve_metric_format(
            'Clicks', per_metric
        ),
        {'Value': '{:0.0f}', 'Ratio': '{:.2f}%'},
    )
    self.assertEqual(
        confidence_interval_display._resolve_metric_format('CTR', per_metric),
        {'Value': '{:.4f}', 'Ratio': '{:.4f}%'},
    )

  def test_resolve_metric_format_per_metric_default_fallback(self):
    per_metric = {
        'Clicks': {'Value': '{:0.0f}', 'Ratio': '{:.2f}%'},
        'default': {'Value': '{:.2f}', 'Ratio': '{:.2f}%'},
    }
    self.assertEqual(
        confidence_interval_display._resolve_metric_format(
            'Revenue', per_metric
        ),
        {'Value': '{:.2f}', 'Ratio': '{:.2f}%'},
    )

  def test_resolve_metric_format_shorthand(self):
    shorthand = {
        'Clicks': '{:0.0f}',
    }
    self.assertEqual(
        confidence_interval_display._resolve_metric_format('Clicks', shorthand),
        {'Ratio': '{:0.0f}'},
    )

  def test_resolve_metric_format_top_level_defaults(self):
    formats = {
        'Value': '{:.1f}',
        'Clicks': '{:0.0f}',
        'CTR': {'Ratio': '{:.5f}%'},
    }
    self.assertEqual(
        confidence_interval_display._resolve_metric_format('Clicks', formats),
        {'Value': '{:.1f}', 'Ratio': '{:0.0f}'},
    )
    self.assertEqual(
        confidence_interval_display._resolve_metric_format('CTR', formats),
        {'Value': '{:.1f}', 'Ratio': '{:.5f}%'},
    )
    self.assertEqual(
        confidence_interval_display._resolve_metric_format('Other', formats),
        {'Value': '{:.1f}'},
    )

  def test_get_formatted_df_per_metric_formats(self):
    df_two_metrics = pd.DataFrame({
        'CI_Lower': [None, -5.0, None, 0.001],
        'CI_Upper': [None, 5.0, None, 0.005],
        'Control_Id': ['expr_foo', 'expr_foo', 'expr_foo', 'expr_foo'],
        'Control_Value': [None, 100.0, None, 0.05],
        'Experiment_Id': ['expr_foo', 42, 'expr_foo', 42],
        'Is_Control': [True, False, True, False],
        'Metric': ['Clicks', 'Clicks', 'CTR', 'CTR'],
        'Ratio': [None, 2.5, None, 0.003],
        'Value': [100.0, 102.5, 0.05, 0.05015],
    })
    metric_formats = {
        'Clicks': {'Value': '{:0.0f}', 'Ratio': '{:.1f}%'},
        'CTR': {'Value': '{:.4f}', 'Ratio': '{:.4f}%'},
    }
    actual = confidence_interval_display.get_formatted_df(
        df_two_metrics,
        aggregate_dimensions=False,
        show_control=True,
        ctrl_id='expr_foo',
        auto_add_description=False,
        metric_formats=metric_formats,
    )
    # Check that Clicks has 0 decimals for value and 1 decimal for ratio
    expected_clicks_ctrl = '<div class="ci-display-cell">100</div>'
    expected_clicks_exp = LINE_BREAK.join((
        '<div class="ci-display-cell"><div>102',
        '<span class="ci-display-ratio">2.5%</span>',
        '<span class="ci-display-ci-range">[-5.0%, 5.0%]</span></div></div>',
    ))
    self.assertEqual(actual['Clicks'].iloc[0], expected_clicks_ctrl)
    self.assertEqual(actual['Clicks'].iloc[1], expected_clicks_exp)

    # Check that CTR has 4 decimals for value and 4 decimals for ratio
    expected_ctr_ctrl = '<div class="ci-display-cell">0.0500</div>'
    expected_ctr_exp = LINE_BREAK.join((
        '<div class="ci-display-good-change ci-display-cell"><div>0.0502',
        '<span class="ci-display-ratio">0.0030%</span>',
        (
            '<span class="ci-display-ci-range">[0.0010%,'
            ' 0.0050%]</span></div></div>'
        ),
    ))
    self.assertEqual(actual['CTR'].iloc[0], expected_ctr_ctrl)
    self.assertEqual(actual['CTR'].iloc[1], expected_ctr_exp)

  def test_get_formatted_df_mixed_type_experiment_id(self):
    df_mixed = pd.DataFrame({
        'CI_Lower': [None, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0],
        'CI_Upper': [None, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        'Control_Id': ['ctrl', 'ctrl', 'ctrl', 'ctrl', 'ctrl', 'ctrl', 'ctrl'],
        'Control_Value': [None, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
        'Experiment_Id': ['ctrl', False, True, 42, 3.14, 222, 'treatment_foo'],
        'Is_Control': [True, False, False, False, False, False, False],
        'Metric': ['m1', 'm1', 'm1', 'm1', 'm1', 'm1', 'm1'],
        'Ratio': [None, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        'Value': [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
    })
    actual = confidence_interval_display.get_formatted_df(
        df_mixed,
        aggregate_dimensions=False,
        show_control=True,
        ctrl_id='ctrl',
        auto_add_description=False,
    )
    self.assertEqual(
        list(actual['Experiment_Id']),
        [
            '<div>ctrl</div>',
            '<div>False</div>',
            '<div>True</div>',
            '<div>3.14</div>',
            '<div>42</div>',
            '<div>222</div>',
            '<div>treatment_foo</div>',
        ],
    )

  def test_get_formatted_df_missing_and_bool_in_mixed_dimensions(self):
    df_mixed = pd.DataFrame({
        'CI_Lower': [None, -1.0, -2.0, -3.0, -4.0, -5.0],
        'CI_Upper': [None, 1.0, 2.0, 3.0, 4.0, 5.0],
        'Control_Id': ['ctrl', 'ctrl', 'ctrl', 'ctrl', 'ctrl', 'ctrl'],
        'Control_Value': [None, 10.0, 10.0, 10.0, 10.0, 10.0],
        'dim': ['ctrl', False, True, 42, 3.14, 'str_val'],
        'Experiment_Id': ['ctrl', 't1', 't2', 't3', 't4', 't5'],
        'Is_Control': [True, False, False, False, False, False],
        'Metric': ['m1', 'm1', 'm1', 'm1', 'm1', 'm1'],
        'Ratio': [None, 0.1, 0.2, 0.3, 0.4, 0.5],
        'Value': [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
    })
    actual = confidence_interval_display.get_formatted_df(
        df_mixed,
        dims=['dim'],
        aggregate_dimensions=False,
        show_control=True,
        ctrl_id='ctrl',
        auto_add_description=False,
    )
    self.assertEqual(
        list(actual['dim']),
        [
            '<div>False</div>',
            '<div>True</div>',
            '<div>3.14</div>',
            '<div>42</div>',
            '<div>ctrl</div>',
            '<div>str_val</div>',
        ],
    )

  def test_natural_sort_key(self):
    # Non-object series should be returned as-is.
    s_int = pd.Series([3, 1, 2])
    pd.testing.assert_series_equal(
        confidence_interval_display._natural_sort_key(s_int), s_int
    )

    # Object series with mixed types: None, NaN, bool, numbers, strings.
    s_mixed = pd.Series(
        [None, np.nan, True, False, 42, 3.14, 'Exp 2', 'Exp 10', 'abc'],
        dtype=object,
    )
    keys = confidence_interval_display._natural_sort_key(s_mixed)
    expected_keys = [
        ((2, 0, ''),),
        ((2, 0, ''),),
        ((0, 1, ''),),
        ((0, 0, ''),),
        ((0, 42.0, ''),),
        ((0, 3.14, ''),),
        ((1, 0, 'Exp '), (0, 2, '')),
        ((1, 0, 'Exp '), (0, 10, '')),
        ((1, 0, 'abc'),),
    ]
    self.assertEqual(keys.tolist(), expected_keys)

    sorted_s = s_mixed.sort_values(
        key=confidence_interval_display._natural_sort_key
    )
    self.assertEqual(
        list(sorted_s.iloc[:7]),
        [False, True, 3.14, 42, 'Exp 2', 'Exp 10', 'abc'],
    )
    self.assertTrue(pd.isna(sorted_s.iloc[7]))
    self.assertTrue(pd.isna(sorted_s.iloc[8]))

  def test_natural_sort_order(self):
    # Test numeric series
    s_num = pd.Series([100, 2, 20, 10], dtype=object)
    sorted_num = s_num.sort_values(
        key=confidence_interval_display._natural_sort_key
    )
    self.assertEqual(list(sorted_num), [2, 10, 20, 100])

    # Test embedded numbers in strings
    s_str = pd.Series(['Exp 2', 'Exp 10'], dtype=object)
    sorted_str = s_str.sort_values(
        key=confidence_interval_display._natural_sort_key
    )
    self.assertEqual(list(sorted_str), ['Exp 2', 'Exp 10'])

  def test_is_integer_column_with_integers(self):
    int_series = pd.Series([
        (100.0, 1.2, 1.0, 1.4),
        (200.0, None, None, None),
        (50.0, 0.5, 0.2, 0.8),
    ])
    self.assertTrue(confidence_interval_display._is_integer_column(int_series))

  def test_is_integer_column_with_floats(self):
    float_series = pd.Series([
        (100.5, 1.2, 1.0, 1.4),
        (200.0, None, None, None),
    ])
    self.assertFalse(
        confidence_interval_display._is_integer_column(float_series)
    )

  def test_is_integer_column_with_all_none(self):
    none_series = pd.Series([(None, None, None, None)])
    self.assertFalse(
        confidence_interval_display._is_integer_column(none_series)
    )

  def test_is_integer_column_empty(self):
    empty_series = pd.Series([], dtype=object)
    self.assertFalse(
        confidence_interval_display._is_integer_column(empty_series)
    )

  def test_get_formatted_df_auto_detect_integer(self):
    df = pd.DataFrame({
        'CI_Lower': [None, -5.0, None, 0.001],
        'CI_Upper': [None, 5.0, None, 0.005],
        'Control_Id': ['expr_foo', 'expr_foo', 'expr_foo', 'expr_foo'],
        'Control_Value': [None, 100.0, None, 0.05],
        'Experiment_Id': ['expr_foo', 42, 'expr_foo', 42],
        'Is_Control': [True, False, True, False],
        'Metric': ['Clicks', 'Clicks', 'CTR', 'CTR'],
        'Ratio': [None, 2.5, None, 0.003],
        'Value': [100.0, 102.0, 0.05, 0.05015],
    })
    # No metric_formats provided: Clicks should auto-detect as int, CTR as float
    actual = confidence_interval_display.get_formatted_df(
        df,
        aggregate_dimensions=False,
        show_control=True,
        ctrl_id='expr_foo',
        auto_add_description=False,
    )
    # Clicks Value should be 100 and 102 (no decimals)
    expected_clicks_ctrl = '<div class="ci-display-cell">100</div>'
    expected_clicks_exp = LINE_BREAK.join((
        '<div class="ci-display-cell"><div>102',
        '<span class="ci-display-ratio">2.5000</span>',
        (
            '<span class="ci-display-ci-range">[-5.0000,'
            ' 5.0000]</span></div></div>'
        ),
    ))
    self.assertEqual(actual['Clicks'].iloc[0], expected_clicks_ctrl)
    self.assertEqual(actual['Clicks'].iloc[1], expected_clicks_exp)

    # CTR Value should be 0.0500 and 0.0502 (4 decimals)
    expected_ctr_ctrl = '<div class="ci-display-cell">0.0500</div>'
    expected_ctr_exp = LINE_BREAK.join((
        '<div class="ci-display-good-change ci-display-cell"><div>0.0502',
        '<span class="ci-display-ratio">0.0030</span>',
        '<span class="ci-display-ci-range">[0.0010, 0.0050]</span></div></div>',
    ))
    self.assertEqual(actual['CTR'].iloc[0], expected_ctr_ctrl)
    self.assertEqual(actual['CTR'].iloc[1], expected_ctr_exp)

  def test_metric_formatter_is_integer(self):
    formatter = confidence_interval_display.MetricFormatter(is_integer=True)
    self.assertEqual(formatter.metric_formats['Value'], 'int')
    result = formatter((100.0, 1.2, 0.5, 2.0))
    self.assertIn('<div>100', result)

  def test_import_and_non_display_apis_succeed_without_ipython(self):
    mod_name = confidence_interval_display.__name__
    pkg_name, _, attr_name = mod_name.rpartition('.')
    pkg = sys.modules.get(pkg_name) if pkg_name else None
    had_attr = pkg is not None and hasattr(pkg, attr_name)
    orig_attr = getattr(pkg, attr_name) if had_attr else None
    orig_mod = sys.modules.pop(mod_name, None)
    try:
      with _block_ipython() as finder:
        fresh_mod = importlib.import_module(mod_name)
        self.assertEqual(finder.attempted, [])
        self.assertFalse(hasattr(fresh_mod, 'display'))
        self.assertFalse(hasattr(fresh_mod, 'HTML'))

        formatted = fresh_mod.get_formatted_df(
            DF_WITH_DIMENSIONS,
            dims=['Country'],
            aggregate_dimensions=False,
            show_control=True,
            ctrl_id='expr_foo',
            auto_add_description=False,
        )
        rendered = fresh_mod.render(
            DF_WITH_DIMENSIONS,
            dims=['Country'],
            aggregate_dimensions=False,
            show_control=True,
            ctrl_id='expr_foo',
            auto_add_description=False,
            return_formatted_df=True,
        )
        pre_agg = fresh_mod.render(
            DF_WITH_DIMENSIONS,
            dims=['Country'],
            aggregate_dimensions=False,
            show_control=True,
            ctrl_id='expr_foo',
            auto_add_description=False,
            return_pre_agg_df=True,
        )
        testing.assert_frame_equal(formatted, rendered)
        self.assertIn('PLA_CONV_CVR', pre_agg.columns)
        self.assertEqual(finder.attempted, [])
    finally:
      if orig_mod is not None:
        sys.modules[mod_name] = orig_mod
      else:
        sys.modules.pop(mod_name, None)
      if pkg is not None and had_attr:
        setattr(pkg, attr_name, orig_attr)

  def test_display_formatted_df_raises_informative_import_error_without_ipython(
      self,
  ):
    orig_colwidth = pd.get_option('display.max_colwidth')
    self.addCleanup(pd.set_option, 'display.max_colwidth', orig_colwidth)
    pd.set_option('display.max_colwidth', 42)
    formatted_df = pd.DataFrame(
        {'Metric': ['<div class="ci-display-cell">1</div>']}
    )

    with _block_ipython() as finder:
      with self.assertRaises(ImportError) as cm:
        confidence_interval_display.display_formatted_df(formatted_df)
      self.assertIn('IPython', str(cm.exception))
      self.assertIn('get_formatted_df()', str(cm.exception))
      self.assertIn('return_formatted_df=True', str(cm.exception))
      self.assertIn('IPython', finder.attempted)
      self.assertEqual(pd.get_option('display.max_colwidth'), 42)

      with self.assertRaises(ImportError):
        confidence_interval_display.render(DF_NO_DIMENSION, ctrl_id=2)
      self.assertEqual(pd.get_option('display.max_colwidth'), 42)

    with mock.patch.dict(
        sys.modules, {'IPython': None, 'IPython.display': None}
    ):
      with self.assertRaises(ImportError):
        confidence_interval_display.display_formatted_df(formatted_df)
      self.assertEqual(pd.get_option('display.max_colwidth'), 42)

  def test_display_formatted_df_restores_max_colwidth_normally_and_on_error(
      self,
  ):
    orig_colwidth = pd.get_option('display.max_colwidth')
    self.addCleanup(pd.set_option, 'display.max_colwidth', orig_colwidth)
    long_cell = '<div class="ci-display-cell">' + ('a' * 100) + '</div>'
    formatted_df = pd.DataFrame({'Metric': [long_cell]})
    orig_to_html = pd.DataFrame.to_html

    pd.set_option('display.max_colwidth', 42)
    observed_colwidth = []

    def _spy_to_html(self_df, *args, **kwargs):
      observed_colwidth.append(pd.get_option('display.max_colwidth'))
      return orig_to_html(self_df, *args, **kwargs)

    with _patch_ipython_display() as mock_display, mock.patch.object(
        pd.DataFrame, 'to_html', autospec=True, side_effect=_spy_to_html
    ):
      confidence_interval_display.display_formatted_df(formatted_df)
    self.assertEqual(observed_colwidth, [None])
    self.assertIn(long_cell, mock_display.call_args[0][0].data)
    self.assertEqual(pd.get_option('display.max_colwidth'), 42)

    pd.set_option('display.max_colwidth', 42)
    with _patch_ipython_display() as mock_display, mock.patch.object(
        pd.DataFrame,
        'to_html',
        autospec=True,
        side_effect=RuntimeError('to_html boom'),
    ):
      with self.assertRaisesRegex(RuntimeError, 'to_html boom'):
        confidence_interval_display.display_formatted_df(formatted_df)
    mock_display.assert_not_called()
    self.assertEqual(pd.get_option('display.max_colwidth'), 42)

    pd.set_option('display.max_colwidth', 42)
    with _patch_ipython_display() as mock_display:
      mock_display.side_effect = RuntimeError('display boom')
      with self.assertRaisesRegex(RuntimeError, 'display boom'):
        confidence_interval_display.display_formatted_df(formatted_df)
    self.assertEqual(pd.get_option('display.max_colwidth'), 42)

  def test_patch_ipython_display_stub_fallback_without_ipython(self):
    formatted_df = pd.DataFrame(
        {'Metric': ['<div class="ci-display-cell">1</div>']}
    )
    with _block_ipython():
      with _patch_ipython_display() as mock_display:
        confidence_interval_display.display_formatted_df(formatted_df)
    mock_display.assert_called_once()
    self.assertIn('id="meterstick"', mock_display.call_args[0][0].data)

  def test_cow_no_input_mutation_and_order_sort(self):
    df = DF_WITH_DIMENSIONS.copy()
    snapshot = df.copy(deep=True)
    with pd.option_context('mode.copy_on_write', True):
      out = confidence_interval_display.get_formatted_df(
          df,
          dims=['Country', 'Type'],
          sort_by=[{'column': 'Country', 'order': ['US', 'GB']}],
          ctrl_id='expr_foo',
          aggregate_dimensions=False,
      )
    testing.assert_frame_equal(df, snapshot)
    self.assertEqual(
        list(out['Country'])[:2], ['<div>US</div>', '<div>US</div>']
    )

  def test_groupby_preserves_na_slices(self):
    df = pd.DataFrame({
        'Dim_1': ['US', None],
        'Experiment_Id': ['e1', 'e1'],
        'Is_Control': [False, False],
        'Metric': ['M1', 'M1'],
        'Value': [10.0, 20.0],
        'Ratio': [0.1, 0.2],
        'CI_Lower': [0.0, 0.1],
        'CI_Upper': [0.2, 0.3],
    })
    out = confidence_interval_display.get_formatted_df(
        df,
        dims=['Dim_1'],
        aggregate_dimensions=False,
        auto_add_description=False,
    )
    # NA Dim_1 slice is preserved instead of dropped by groupby.
    self.assertLen(out, 2)

  def test_duplicate_slice_metric_raises_value_error(self):
    for slice_val in ('US', None):
      df = pd.DataFrame({
          'Dim_1': [slice_val, slice_val],
          'Experiment_Id': ['e1', 'e1'],
          'Is_Control': [False, False],
          'Metric': ['M1', 'M1'],
          'Value': [10.0, 30.0],
          'Ratio': [0.1, 0.3],
          'CI_Lower': [0.0, 0.2],
          'CI_Upper': [0.2, 0.4],
      })
      with self.assertRaises(ValueError):
        confidence_interval_display.get_formatted_df(
            df,
            dims=['Dim_1'],
            aggregate_dimensions=False,
            auto_add_description=False,
        )

  def test_add_control_rows_string_control_value_and_float_fallback(self):
    df = pd.DataFrame({
        'Experiment_Id': ['e1', 'e2'],
        'Control_Id': ['c1', None],
        'Control_Value': pd.Series(['10.5', '99.0'], dtype='string'),
        'Is_Control': [False, False],
        'Metric': ['M1', 'M1'],
        'Value': pd.Series([12, 20], dtype='int64'),
        'Ratio': [0.1, 0.2],
        'CI_Lower': [0.0, 0.1],
        'CI_Upper': [0.2, 0.3],
    })
    snapshot = df.copy(deep=True)
    res = confidence_interval_display.add_control_rows(df, dims=[])
    testing.assert_frame_equal(df, snapshot)
    ctrl_rows = res[res['Is_Control']]
    self.assertLen(ctrl_rows, 1)
    self.assertEqual(ctrl_rows['Experiment_Id'].iloc[0], 'c1')
    self.assertAlmostEqual(ctrl_rows['Value'].iloc[0], 10.5)

  @parameterized.named_parameters(
      dict(
          testcase_name='ordered_categorical',
          make_values=lambda: pd.Series(
              pd.Categorical(
                  ['Exp 10', 'Exp 2'],
                  categories=['Exp 10', 'Exp 2'],
                  ordered=True,
              )
          ),
          expected=['Exp 10', 'Exp 2'],
          expect_identity_key=True,
          expected_index_name=None,
      ),
      dict(
          testcase_name='string_series_with_empty',
          make_values=lambda: pd.Series(
              ['Exp 10', 'Exp 2', ''], dtype='string'
          ),
          expected=['', 'Exp 2', 'Exp 10'],
          expect_identity_key=False,
          expected_index_name=None,
      ),
      dict(
          testcase_name='index_preserves_name',
          make_values=lambda: pd.Index(['Exp 10', 'Exp 2'], name='arm'),
          expected=['Exp 2', 'Exp 10'],
          expect_identity_key=False,
          expected_index_name='arm',
      ),
  )
  def test_natural_sort_key_categorical_string_index_and_empty(
      self, make_values, expected, expect_identity_key, expected_index_name
  ):
    values = make_values()
    keys = confidence_interval_display._natural_sort_key(values)
    if expect_identity_key:
      pd.testing.assert_series_equal(keys, values)
    if expected_index_name is not None:
      self.assertNotIsInstance(keys, pd.MultiIndex)
      self.assertEqual(keys.name, expected_index_name)
    self.assertEqual(
        list(
            values.sort_values(
                key=confidence_interval_display._natural_sort_key
            )
        ),
        expected,
    )

  def test_dim_sort_key_orders_dim_10_after_dim_2(self):
    cols = ['Dim_10', 'Dim_2', 'Dim_1', 'Dim_foo']
    self.assertEqual(
        sorted(cols, key=confidence_interval_display._dim_sort_key),
        ['Dim_1', 'Dim_2', 'Dim_10', 'Dim_foo'],
    )
    rendered = confidence_interval_display.dimension_formatter(
        {'Dim_10': 'ten', 'Dim_2': 'two', 'Dim_1': 'one'}
    )
    self.assertIn('one * two * ten', rendered)

  def test_get_formatted_df_does_not_mutate_sort_by_or_dims(self):
    sort_by = [{'column': 'Country', 'ascending': True}]
    dims = ['Country', 'Type']
    confidence_interval_display.get_formatted_df(
        DF_WITH_DIMENSIONS.copy(),
        dims=dims,
        sort_by=sort_by,
        ctrl_id='expr_foo',
    )
    self.assertEqual(sort_by, [{'column': 'Country', 'ascending': True}])
    self.assertEqual(dims, ['Country', 'Type'])


class HtmlEscapingTest(absltest.TestCase):

  def test_html_escaping_div_and_span(self):
    self.assertEqual(
        confidence_interval_display._div('ok', 'a" onclick="x()'),
        '<div class="a&quot; onclick=&quot;x()">ok</div>',
    )
    self.assertEqual(
        confidence_interval_display._span('ok', '<cls>'),
        '<span class="&lt;cls&gt;">ok</span>',
    )

  def test_html_escaping_metric_formatter(self):
    fmt = confidence_interval_display.MetricFormatter()
    self.assertIn('&lt;script&gt;', fmt(('<script>', None, None, None)))

  def test_html_escaping_dimension_formatter(self):
    dim_html = confidence_interval_display.dimension_formatter({
        'Description': '<b>Bold</b>',
        'Experiment_Id': '<exp>',
        'Dim_0': 'US&UK',
    })
    self.assertNotIn('<b>', dim_html)
    self.assertIn('&lt;b&gt;Bold&lt;/b&gt;', dim_html)
    self.assertIn('&lt;exp&gt;', dim_html)
    self.assertIn('US&amp;UK', dim_html)

  def test_html_escaping_unaggregated_metadata(self):
    df = pd.DataFrame({
        'Country': ['U<S>', 'U<S>'],
        'Experiment_Id': ['ctrl', '<exp>'],
        'Description': ['<b>Base</b>', '<script>x</script>'],
        'Metric': ['Clicks', 'Clicks'],
        'Value': [10.0, 12.0],
        'Ratio': [None, 0.2],
        'CI_Lower': [None, 0.1],
        'CI_Upper': [None, 0.3],
    })
    formatted = confidence_interval_display.get_formatted_df(
        df,
        dims='Country',
        aggregate_dimensions=False,
        ctrl_id='ctrl',
        display_expr_info=True,
    )
    self.assertEqual(formatted.loc[0, 'Country'], '<div>U&lt;S&gt;</div>')
    self.assertEqual(
        formatted.loc[1, 'Experiment_Id'], '<div>&lt;exp&gt;</div>'
    )
    self.assertEqual(
        formatted.loc[1, 'Description'],
        '<div>&lt;script&gt;x&lt;/script&gt;</div>',
    )

  def test_html_escaping_display_formatted_df_headers(self):
    df = pd.DataFrame({'<b>Col</b>': ['<div>v</div>']})
    orig_cols = list(df.columns)
    with _patch_ipython_display() as mock_disp:
      confidence_interval_display.display_formatted_df(df)
    self.assertEqual(list(df.columns), orig_cols)
    rendered = mock_disp.call_args[0][0].data
    self.assertNotIn('<b>Col</b>', rendered)
    self.assertIn('&lt;b&gt;Col&lt;/b&gt;', rendered)

  def test_display_formatted_df_escapes_multiindex_headers(self):
    cols = pd.MultiIndex.from_tuples([('<a>', '<b>')], names=['<n>', None])
    df = pd.DataFrame([['<div>1</div>']], columns=cols)
    with _patch_ipython_display() as mock_disp:
      confidence_interval_display.display_formatted_df(df)
    rendered = mock_disp.call_args[0][0].data
    self.assertIn('&lt;a&gt;', rendered)
    self.assertIn('&lt;b&gt;', rendered)

  def test_get_formatter_formats_control_id_as_metadata(self):
    df = pd.DataFrame({
        'Control_Id': ['ctrl_1'],
        'MetricA': [(10.0, 0.1, -0.5, 0.7)],
    })
    fmts = confidence_interval_display._get_formatter(
        df, dims=[], if_flip_colors=[False, False]
    )
    self.assertEqual(fmts[0]('ctrl_1'), '<div>ctrl_1</div>')
    self.assertEqual(fmts[0]('<b>x</b>'), '<div>&lt;b&gt;x&lt;/b&gt;</div>')


class NonFiniteAndFormatterGuardTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='pos_inf', val=float('inf')),
      dict(testcase_name='neg_inf', val=float('-inf')),
      dict(testcase_name='bool_val', val=True),
      dict(testcase_name='str_val', val='100'),
      dict(testcase_name='huge_int', val=10**400),
  )
  def test_is_integer_column_rejects_non_finite_and_non_numeric(self, val):
    series = pd.Series([(val, 0.0, 0.0, 0.0), (10.0, 0.0, 0.0, 0.0)])
    self.assertFalse(confidence_interval_display._is_integer_column(series))

  @parameterized.named_parameters(
      dict(testcase_name='lower_na_upper_pos', ci_lower=np.nan, ci_upper=2.0),
      dict(testcase_name='lower_pos_upper_na', ci_lower=2.0, ci_upper=np.nan),
      dict(testcase_name='lower_na_upper_neg', ci_lower=None, ci_upper=-2.0),
      dict(testcase_name='both_na', ci_lower=pd.NA, ci_upper=pd.NA),
      dict(testcase_name='non_numeric_bounds', ci_lower='a', ci_upper='b'),
  )
  def test_metric_formatter_one_sided_or_non_numeric_ci_stays_neutral(
      self, ci_lower, ci_upper
  ):
    fmt = confidence_interval_display.MetricFormatter()
    rendered = fmt((10.0, 1.5, ci_lower, ci_upper))
    self.assertIn('class="ci-display-cell"', rendered)
    self.assertNotIn('ci-display-good-change', rendered)
    self.assertNotIn('ci-display-bad-change', rendered)

  def test_metric_formatter_percent_and_non_numeric_values(self):
    fmt = confidence_interval_display.MetricFormatter(
        metric_formats={'Value': 'percent', 'Ratio': 'percent'}
    )
    self.assertIn('True %', fmt((True, None, None, None)))
    self.assertIn('N/A', fmt((pd.NA, None, None, None)))
    self.assertIn('inf%', fmt((float('inf'), None, None, None)))

  def test_metric_formatter_escapes_html_in_fallback_and_ci_bounds(self):
    class BadFormat:

      def __str__(self):
        return '<img src=x>'

    fmt = confidence_interval_display.MetricFormatter()
    rendered = fmt((BadFormat(), 1.5, '<script>', '<b>'))
    self.assertNotIn('<img', rendered)
    self.assertNotIn('<script>', rendered)
    self.assertIn('&lt;img src=x&gt;', rendered)
    self.assertIn('[&lt;script&gt;, &lt;b&gt;]', rendered)

  @parameterized.named_parameters(
      dict(testcase_name='empty_list', val=[]),
      dict(testcase_name='list_of_ints', val=[1, 2]),
      dict(testcase_name='numpy_array', val=np.array([1, 2])),
      dict(testcase_name='single_none_list', val=[None]),
  )
  def test_array_like_values_do_not_raise_in_na_checks(self, val):
    series = pd.Series([(val, 0.0, 0.0, 0.0), (10.0, 0.0, 0.0, 0.0)])
    self.assertFalse(confidence_interval_display._is_integer_column(series))
    fmt = confidence_interval_display.MetricFormatter()
    rendered = fmt((val, val, val, val))
    self.assertIn('class="ci-display-cell"', rendered)
    self.assertNotIn('ci-display-good-change', rendered)
    self.assertNotIn('ci-display-bad-change', rendered)

  def test_decimal_percent_scaling_and_highlighting(self):
    fmt = confidence_interval_display.MetricFormatter(
        metric_formats={'Value': 'percent', 'Ratio': 'percent'}
    )
    rendered = fmt((
        decimal.Decimal('0.25'),
        decimal.Decimal('1.0'),
        decimal.Decimal('0.5'),
        decimal.Decimal('1.5'),
    ))
    self.assertIn('25.00%', rendered)
    self.assertIn('ci-display-good-change', rendered)

  def test_decimal_nan_renders_na_without_highlighting(self):
    fmt = confidence_interval_display.MetricFormatter(
        metric_formats={'Value': 'percent', 'Ratio': 'percent'}
    )
    na_rendered = fmt((
        decimal.Decimal('NaN'),
        decimal.Decimal('1.0'),
        decimal.Decimal('NaN'),
        decimal.Decimal('1.5'),
    ))
    self.assertIn('N/A', na_rendered)
    self.assertNotIn('ci-display-good-change', na_rendered)

  def test_decimal_integer_column_with_nan(self):
    int_series = pd.Series([
        (decimal.Decimal('10.0'), 0.0, 0.0, 0.0),
        (decimal.Decimal('NaN'), 0.0, 0.0, 0.0),
    ])
    self.assertTrue(confidence_interval_display._is_integer_column(int_series))


class NullableMetadataDtypeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='none', na_val=None),
      dict(testcase_name='nan', na_val=np.nan),
      dict(testcase_name='pd_na', na_val=pd.NA),
  )
  def test_dimension_formatter_omits_na_description_and_expr_id(self, na_val):
    rendered = confidence_interval_display.dimension_formatter({
        'Description': na_val,
        'Experiment_Id': na_val,
        'Dim_0': 'US',
    })
    self.assertNotIn('ci-display-description-text', rendered)
    self.assertNotIn('ci-display-experiment-id', rendered)
    self.assertIn('US', rendered)

  def test_description_mapping_with_categorical_nas(self):
    df = pd.DataFrame({
        'Experiment_Id': ['ctrl', 'exp1', 'exp2'],
        'Is_Control': [True, False, False],
        'Description': pd.Categorical([None, 'Arm 1', '']),
        'Metric': ['M1', 'M1', 'M1'],
        'Value': [10.0, 12.0, 11.0],
        'Ratio': [np.nan, 0.2, 0.1],
        'CI_Lower': [np.nan, 0.05, -0.1],
        'CI_Upper': [np.nan, 0.35, 0.3],
    })
    out = confidence_interval_display.get_formatted_df(
        df,
        aggregate_dimensions=False,
        show_control=True,
        display_expr_info=True,
    )
    self.assertEqual(
        list(out['Description']),
        ['<div>Control</div>', '<div>Arm 1</div>', '<div>Not Control</div>'],
    )

  def test_nullable_boolean_is_control_support(self):
    df = pd.DataFrame({
        'Experiment_Id': ['ctrl', 'exp1', 'exp2'],
        'Is_Control': pd.Series([True, False, pd.NA], dtype='boolean'),
        'Metric': ['M1', 'M1', 'M1'],
        'Value': [10.0, 12.0, 11.0],
        'Ratio': [np.nan, 0.2, 0.1],
        'CI_Lower': [np.nan, 0.05, -0.1],
        'CI_Upper': [np.nan, 0.35, 0.3],
    })
    hidden = confidence_interval_display.get_formatted_df(
        df, aggregate_dimensions=False, show_control=False
    )
    self.assertLen(hidden, 2)

  def test_pre_aggregate_handles_object_numeric_na_and_string_id(self):
    df = pd.DataFrame({
        'Experiment_Id': pd.Series(['ctrl', 'exp1', 'exp2'], dtype='string'),
        'Is_Control': [True, False, False],
        'Metric': ['M1', 'M1', 'M1'],
        'Value': pd.Series([10.0, 12.0, pd.NA], dtype=object),
        'Ratio': pd.Series([pd.NA, 0.2, 0.1], dtype=object),
        'CI_Lower': [np.nan, 0.05, -0.1],
        'CI_Upper': [np.nan, 0.35, 0.3],
    })
    out = confidence_interval_display.get_formatted_df(
        df,
        aggregate_dimensions=False,
        show_control=True,
        display_expr_info=True,
    )
    self.assertLen(out, 3)

  @parameterized.named_parameters(
      dict(
          testcase_name='categorical_columns',
          make_df=lambda: pd.DataFrame({
              'Experiment_Id': pd.Categorical(['c1', 'e1']),
              'Control_Id': pd.Categorical(['c1', 'c1']),
          }),
          ctrl_id=None,
          expected_is_control=[True, False],
          expected_control_id=None,
      ),
      dict(
          testcase_name='scalar_ctrl_id_string_dtype',
          make_df=lambda: pd.DataFrame({
              'Experiment_Id': pd.Series(['c1', 'e1', pd.NA], dtype='string'),
          }),
          ctrl_id='c1',
          expected_is_control=[True, False, False],
          expected_control_id=None,
      ),
      dict(
          testcase_name='dict_ctrl_id_string_dtype',
          make_df=lambda: pd.DataFrame({
              'Experiment_Id': pd.Series(['c1', 'e1', pd.NA], dtype='string'),
          }),
          ctrl_id={'c1': ['e1']},
          expected_is_control=[True, False, False],
          expected_control_id=['c1', 'c1', None],
      ),
  )
  def test_add_is_control_handles_categorical_string_and_dict_na(
      self, make_df, ctrl_id, expected_is_control, expected_control_id
  ):
    res = confidence_interval_display._add_is_control_and_control_id(
        make_df(), ctrl_id=ctrl_id
    )
    self.assertEqual(res['Is_Control'].dtype, np.dtype(bool))
    self.assertEqual(list(res['Is_Control']), expected_is_control)
    if expected_control_id is not None:
      self.assertEqual(list(res['Control_Id']), expected_control_id)

  def test_to_bool_mask_supports_tuples(self):
    mask = confidence_interval_display._to_bool_mask(
        pd.Series([('a', 'b'), (), None], dtype=object)
    )
    self.assertEqual(list(mask), [True, False, False])

  def test_add_is_control_supports_tuples(self):
    df = pd.DataFrame({
        'Experiment_Id': pd.Series([('c', 1), ('e', 2), None], dtype=object),
    })
    res = confidence_interval_display._add_is_control_and_control_id(
        df, ctrl_id={('c', 1): [('e', 2)]}
    )
    self.assertEqual(list(res['Is_Control']), [True, False, False])
    self.assertEqual(list(res['Control_Id']), [('c', 1), ('c', 1), None])

  def test_dimension_formatter_supports_tuples(self):
    rendered = confidence_interval_display.dimension_formatter(
        {'Description': ('a', 'b'), 'Experiment_Id': ('e', 2)}
    )
    self.assertIn('(&#x27;a&#x27;, &#x27;b&#x27;)', rendered)
    self.assertIn('(&#x27;e&#x27;, 2)', rendered)

  def test_to_bool_mask_handles_categorical_true_only(self):
    cat_mask = confidence_interval_display._to_bool_mask(
        pd.Series(pd.Categorical([True, None]))
    )
    self.assertEqual(cat_mask.dtype, np.dtype(bool))
    self.assertEqual(list(cat_mask), [True, False])

    df = pd.DataFrame({'Experiment_Id': pd.Series(pd.Categorical(['c1']))})
    res = confidence_interval_display._add_is_control_and_control_id(
        df, ctrl_id={'c1': ['e1']}
    )
    self.assertEqual(res['Is_Control'].dtype, np.dtype(bool))
    self.assertEqual(list(res['Is_Control']), [True])


if __name__ == '__main__':
  absltest.main()

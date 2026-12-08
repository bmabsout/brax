# Copyright 2026 The Brax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for PPO losses."""

from absl.testing import absltest
from brax.training import types
from brax.training.agents.ppo import losses as ppo_losses
from brax.training.agents.ppo import networks as ppo_networks
import jax
from jax import numpy as jnp
import numpy as np


class QuantileHuberLossTest(absltest.TestCase):
  """Tests for quantile_huber_loss."""

  def testSymmetricTarget(self):
    """Target at median of quantiles — symmetric around center."""
    # quantiles: [1, 2, 3, 4, 5], target: 3.0, kappa: 1.0
    # 5 quantiles -> tau = [0.1, 0.3, 0.5, 0.7, 0.9]
    #
    # delta = target - quantiles = [2, 1, 0, -1, -2]
    # |delta| =                    [2, 1, 0, 1,  2]
    #
    # Huber(kappa=1.0):
    #   |d|<=1: 0.5*d^2     -> [-, 0.5, 0.0, 0.5, -]
    #   |d|>1:  k*(|d|-0.5k) -> [1.5, -, -, -, 1.5]
    #   huber = [1.5, 0.5, 0.0, 0.5, 1.5]
    #
    # (delta < 0) = [0, 0, 0, 1, 1]
    # weight = |tau - 1(d<0)| = [0.1, 0.3, 0.5, 0.3, 0.1]
    #
    # loss_elements = weight * huber = [0.15, 0.15, 0.0, 0.15, 0.15]
    # mean = 0.6 / 5 = 0.12
    quantiles = jnp.array([[[1.0, 2.0, 3.0, 4.0, 5.0]]])  # (1, 1, 5)
    targets = jnp.array([[3.0]])  # (1, 1)
    loss = ppo_losses.quantile_huber_loss(quantiles, targets, kappa=1.0)
    np.testing.assert_allclose(float(loss), 0.12, atol=1e-6)

  def testAsymmetricTargetAbove(self):
    """Target above all quantiles — higher tau penalizes more."""
    # quantiles: [1, 2, 3, 4, 5], target: 6.0, kappa: 1.0
    # tau = [0.1, 0.3, 0.5, 0.7, 0.9]
    #
    # delta = [5, 4, 3, 2, 1] (all positive, target > all quantiles)
    # (delta < 0) = [0, 0, 0, 0, 0]
    # weight = |tau - 0| = tau = [0.1, 0.3, 0.5, 0.7, 0.9]
    #
    # Huber: [1*(5-0.5)=4.5, 1*(4-0.5)=3.5, 1*(3-0.5)=2.5,
    #         1*(2-0.5)=1.5, 0.5*1^2=0.5]
    #
    # loss = [0.45, 1.05, 1.25, 1.05, 0.45]
    # mean = 4.25 / 5 = 0.85
    quantiles = jnp.array([[[1.0, 2.0, 3.0, 4.0, 5.0]]])
    targets = jnp.array([[6.0]])
    loss = ppo_losses.quantile_huber_loss(quantiles, targets, kappa=1.0)
    np.testing.assert_allclose(float(loss), 0.85, atol=1e-6)

  def testZeroDelta(self):
    """Target equals all quantiles — loss should be zero."""
    quantiles = jnp.array([[[3.0, 3.0, 3.0, 3.0, 3.0]]])
    targets = jnp.array([[3.0]])
    loss = ppo_losses.quantile_huber_loss(quantiles, targets, kappa=1.0)
    np.testing.assert_allclose(float(loss), 0.0, atol=1e-7)

  def testBatchAndTimeDims(self):
    """Verify loss averages correctly over T, B, and quantile dims."""
    # Shape: (T=2, B=1, Q=5) — repeat same inputs over time
    quantiles = jnp.array([
        [[1.0, 2.0, 3.0, 4.0, 5.0]],  # t=0
        [[1.0, 2.0, 3.0, 4.0, 5.0]],  # t=1
    ])  # (2, 1, 5)
    targets = jnp.array([[3.0], [3.0]])  # (2, 1)
    loss = ppo_losses.quantile_huber_loss(quantiles, targets, kappa=1.0)
    # Same as single-step case since inputs are identical
    np.testing.assert_allclose(float(loss), 0.12, atol=1e-6)


class CapsLossTest(absltest.TestCase):
  """Tests for compute_caps_loss."""

  def setUp(self):
    super().setUp()
    self.network = ppo_networks.make_ppo_networks(
        3, 2, policy_hidden_layer_sizes=(8,), value_hidden_layer_sizes=(8,)
    )
    self.policy_params = self.network.policy_network.init(jax.random.PRNGKey(0))
    obs = jax.random.normal(jax.random.PRNGKey(1), (4, 5, 3))
    next_obs = jax.random.normal(jax.random.PRNGKey(2), (4, 5, 3))
    discount = jnp.ones((4, 5)).at[:, 2].set(0.0)
    self.data = types.Transition(
        observation=obs,
        action=jnp.zeros((4, 5, 2)),
        reward=jnp.zeros((4, 5)),
        discount=discount,
        next_observation=next_obs,
    )

  def _mode(self, obs):
    logits = self.network.policy_network.apply(None, self.policy_params, obs)
    return self.network.parametric_action_distribution.mode(logits)

  def testTemporalLossSkipsEpisodeEnds(self):
    temporal, spatial = ppo_losses.compute_caps_loss(
        self.policy_params,
        None,
        self.data,
        jax.random.PRNGKey(3),
        self.network,
        ppo_losses.gaussian_caps_perturbation(0.0),
    )
    distance = jnp.linalg.norm(
        self._mode(self.data.observation)
        - self._mode(self.data.next_observation),
        axis=-1,
    )
    expected = jnp.mean(jnp.delete(distance, 2, axis=1))
    np.testing.assert_allclose(temporal, expected, rtol=1e-5)
    np.testing.assert_allclose(spatial, 0.0, atol=1e-6)

  def testSpatialLossIsPositiveAndDifferentiable(self):
    def spatial_loss(params):
      return ppo_losses.compute_caps_loss(
          params,
          None,
          self.data,
          jax.random.PRNGKey(3),
          self.network,
          ppo_losses.gaussian_caps_perturbation(0.1),
      )[1]

    loss, grads = jax.value_and_grad(spatial_loss)(self.policy_params)
    self.assertGreater(float(loss), 0.0)
    grad_norm = sum(
        jnp.sum(jnp.abs(g)) for g in jax.tree_util.tree_leaves(grads)
    )
    self.assertGreater(float(grad_norm), 0.0)

  def testGradientIsFiniteForIdenticalActions(self):
    data = self.data._replace(next_observation=self.data.observation)

    def caps_loss(params):
      temporal, spatial = ppo_losses.compute_caps_loss(
          params,
          None,
          data,
          jax.random.PRNGKey(3),
          self.network,
          ppo_losses.gaussian_caps_perturbation(0.0),
      )
      return temporal + spatial

    grads = jax.grad(caps_loss)(self.policy_params)
    for g in jax.tree_util.tree_leaves(grads):
      self.assertTrue(jnp.all(jnp.isfinite(g)))

  def testCustomPerturbationReplacesGaussianNoise(self):
    def shift(rng, obs):
      del rng
      return obs + 1.0

    _, spatial = ppo_losses.compute_caps_loss(
        self.policy_params,
        None,
        self.data,
        jax.random.PRNGKey(3),
        self.network,
        shift,
    )
    expected = jnp.mean(
        jnp.linalg.norm(
            self._mode(self.data.observation)
            - self._mode(self.data.observation + 1.0),
            axis=-1,
        )
    )
    np.testing.assert_allclose(spatial, expected, rtol=1e-5)

  def testGaussianPerturbationNeedsKeysForDicts(self):
    obs = {'a': jnp.zeros((4, 2)), 'b': jnp.zeros((4, 1))}
    rng = jax.random.PRNGKey(0)
    with self.assertRaisesRegex(ValueError, 'keys'):
      ppo_losses.gaussian_caps_perturbation(0.1)(rng, obs)
    with self.assertRaises(KeyError):
      ppo_losses.gaussian_caps_perturbation(0.1, keys=['c'])(rng, obs)
    perturbed = ppo_losses.gaussian_caps_perturbation(0.1, keys=['b'])(rng, obs)
    np.testing.assert_array_equal(perturbed['a'], obs['a'])
    self.assertFalse(jnp.array_equal(perturbed['b'], obs['b']))

  def testDictObservationsNeedAPerturbation(self):
    with self.assertRaisesRegex(ValueError, 'caps_perturbation_fn'):
      ppo_losses.resolve_caps_perturbation(None, True, 0.05)
    obs = {'a': jnp.ones(3)}
    identity = ppo_losses.resolve_caps_perturbation(None, True, 0.0)
    self.assertIs(identity(jax.random.PRNGKey(0), obs), obs)

  def testCustomActionDistance(self):
    def l1(action, other_action):
      return jnp.sum(jnp.abs(action - other_action), axis=-1)

    temporal, _ = ppo_losses.compute_caps_loss(
        self.policy_params,
        None,
        self.data,
        jax.random.PRNGKey(3),
        self.network,
        ppo_losses.gaussian_caps_perturbation(0.0),
        l1,
    )
    distance = l1(
        self._mode(self.data.observation),
        self._mode(self.data.next_observation),
    )
    np.testing.assert_allclose(
        temporal, jnp.mean(jnp.delete(distance, 2, axis=1)), rtol=1e-5
    )
    with self.assertRaisesRegex(ValueError, 'one distance per sample'):
      ppo_losses.compute_caps_loss(
          self.policy_params,
          None,
          self.data,
          jax.random.PRNGKey(3),
          self.network,
          ppo_losses.gaussian_caps_perturbation(0.0),
          lambda a, b: a - b,
      )


if __name__ == '__main__':
  jax.config.update('jax_threefry_partitionable', False)
  absltest.main()

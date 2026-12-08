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

"""Proximal policy optimization training.

See: https://arxiv.org/pdf/1707.06347.pdf
"""

from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

from brax.training import types
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.types import Params
import flax
import jax
import jax.numpy as jnp

# Maps (rng, observation) to a perturbed observation with the same structure.
CapsPerturbationFn = Callable[
    [jnp.ndarray, types.Observation], types.Observation
]


# Maps two batches of actions to one distance per sample.
CapsActionDistanceFn = Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]

DEFAULT_CAPS_SIGMA = 0.05


def euclidean_caps_distance(
    action: jnp.ndarray, other_action: jnp.ndarray
) -> jnp.ndarray:
  """Returns the Euclidean distance between actions over the last axis.

  This is the default CAPS action distance, as in the paper. Its gradient is
  zero where the actions are equal. A custom distance built on jnp.linalg.norm
  has a NaN gradient there instead, which breaks training.

  Args:
    action: Batch of actions.
    other_action: Batch of actions to compare with.
  """
  squared = jnp.sum(jnp.square(action - other_action), axis=-1)
  is_zero = squared == 0.0
  return jnp.where(is_zero, 0.0, jnp.sqrt(jnp.where(is_zero, 1.0, squared)))


def gaussian_caps_perturbation(
    sigma: float, keys: Optional[Sequence[str]] = None
) -> CapsPerturbationFn:
  """Returns a CAPS perturbation that adds Gaussian noise to observations.

  Args:
    sigma: Standard deviation of the noise, in raw (unnormalized) observation
      units.
    keys: For dict observations, the keys to perturb. The other keys are left
      unchanged. Required for dict observations and not allowed for array
      observations.
  """

  def perturb(rng: jnp.ndarray, obs: types.Observation) -> types.Observation:
    if isinstance(obs, Mapping):
      if keys is None:
        raise ValueError(
            'gaussian_caps_perturbation needs the keys to perturb for dict'
            ' observations.'
        )
      missing = sorted(set(keys) - set(obs))
      if missing:
        raise KeyError(
            'gaussian_caps_perturbation keys not found in the observations:'
            f' {missing}'
        )
      rngs = jax.random.split(rng, len(keys))
      perturbed = dict(obs)
      for key, key_rng in zip(keys, rngs):
        perturbed[key] = obs[key] + sigma * jax.random.normal(
            key_rng, obs[key].shape, obs[key].dtype
        )
      return perturbed
    if keys is not None:
      raise ValueError(
          'gaussian_caps_perturbation keys are only supported for dict'
          ' observations.'
      )
    return obs + sigma * jax.random.normal(rng, obs.shape, obs.dtype)

  return perturb


def resolve_caps_perturbation(
    perturbation_fn: Optional[CapsPerturbationFn],
    observation_is_dict: bool,
    lambda_s: float,
) -> CapsPerturbationFn:
  """Returns the CAPS perturbation to use.

  Without a perturbation function, array observations get Gaussian noise with
  standard deviation DEFAULT_CAPS_SIGMA. Dict observations have no default,
  since which keys to perturb and by how much depends on what they represent.
  No perturbation is needed when the spatial loss is disabled.

  Args:
    perturbation_fn: User-provided perturbation function, if any.
    observation_is_dict: Whether the observations are a dict.
    lambda_s: Weight of the CAPS spatial loss.
  """
  if perturbation_fn is not None:
    return perturbation_fn
  if lambda_s == 0:
    return lambda rng, obs: obs
  if observation_is_dict:
    raise ValueError(
        'CAPS needs a caps_perturbation_fn for dict observations, for example'
        ' gaussian_caps_perturbation(0.05, keys=[...]).'
    )
  return gaussian_caps_perturbation(DEFAULT_CAPS_SIGMA)


@flax.struct.dataclass
class PPONetworkParams:
  """Contains training state for the learner."""

  policy: Params
  value: Params


def compute_gae(
    truncation: jnp.ndarray,
    termination: jnp.ndarray,
    rewards: jnp.ndarray,
    values: jnp.ndarray,
    bootstrap_value: jnp.ndarray,
    lambda_: float = 1.0,
    discount: float = 0.99,
):
  """Calculates the Generalized Advantage Estimation (GAE).

  Args:
    truncation: A float32 tensor of shape [T, B] with truncation signal.
    termination: A float32 tensor of shape [T, B] with termination signal.
    rewards: A float32 tensor of shape [T, B] containing rewards generated by
      following the behaviour policy.
    values: A float32 tensor of shape [T, B] with the value function estimates
      wrt. the target policy.
    bootstrap_value: A float32 of shape [B] with the value function estimate at
      time T.
    lambda_: Mix between 1-step (lambda_=0) and n-step (lambda_=1). Defaults to
      lambda_=1.
    discount: TD discount.

  Returns:
    A float32 tensor of shape [T, B]. Can be used as target to
      train a baseline (V(x_t) - vs_t)^2.
    A float32 tensor of shape [T, B] of advantages.
  """

  truncation_mask = 1 - truncation
  # Append bootstrapped value to get [v1, ..., v_t+1]
  values_t_plus_1 = jnp.concatenate(
      [values[1:], jnp.expand_dims(bootstrap_value, 0)], axis=0
  )
  deltas = rewards + discount * (1 - termination) * values_t_plus_1 - values
  deltas *= truncation_mask

  acc = jnp.zeros_like(bootstrap_value)

  def compute_vs_minus_v_xs(carry, target_t):
    lambda_, acc = carry
    truncation_mask, delta, termination = target_t
    acc = delta + discount * (1 - termination) * truncation_mask * lambda_ * acc
    return (lambda_, acc), (acc)

  (_, _), (vs_minus_v_xs) = jax.lax.scan(
      compute_vs_minus_v_xs,
      (lambda_, acc),
      (truncation_mask, deltas, termination),
      length=int(truncation_mask.shape[0]),
      reverse=True,
  )
  # Add V(x_s) to get v_s.
  vs = jnp.add(vs_minus_v_xs, values)

  vs_t_plus_1 = jnp.concatenate(
      [vs[1:], jnp.expand_dims(bootstrap_value, 0)], axis=0
  )
  advantages = (
      rewards + discount * (1 - termination) * vs_t_plus_1 - values
  ) * truncation_mask
  return jax.lax.stop_gradient(vs), jax.lax.stop_gradient(advantages)


def quantile_huber_loss(
    quantiles: jax.Array, targets: jax.Array, kappa: float = 1.0
) -> jax.Array:
  """Computes the Quantile Huber loss.

  Args:
      quantiles: (unroll_length, batch_size, num_quantiles)
      targets: (unroll_length, batch_size)
      kappa: Threshold for Huber loss

  Returns:
    The mean quantile Huber loss.
  """
  # 1. Align targets to (T, B, 1, 1) and quantiles to (T, B, N, 1)
  # This allows pairwise comparison across the quantile dimension
  targets = targets[:, :, jnp.newaxis, jnp.newaxis]
  quantiles = quantiles[:, :, :, jnp.newaxis]

  num_quantiles = quantiles.shape[2]
  tau = (jnp.arange(num_quantiles) + 0.5) / num_quantiles
  tau = tau[jnp.newaxis, jnp.newaxis, :, jnp.newaxis]

  # 2. Compute errors
  pairwise_errors = targets - quantiles
  abs_errors = jnp.abs(pairwise_errors)

  # 3. Huber element
  huber_loss = jnp.where(
      abs_errors <= kappa,
      0.5 * pairwise_errors**2,
      kappa * (abs_errors - 0.5 * kappa),
  )

  # 4. Quantile regression penalty
  # Loss = |tau - I(errors < 0)| * Huber
  check_weight = jnp.abs(tau - (pairwise_errors < 0).astype(jnp.float32))
  loss = check_weight * huber_loss

  return jnp.mean(loss)


def compute_caps_loss(
    policy_params: Any,
    normalizer_params: Any,
    data: types.Transition,
    rng: jnp.ndarray,
    ppo_network: ppo_networks.PPONetworks,
    perturbation_fn: CapsPerturbationFn,
    action_distance_fn: CapsActionDistanceFn = euclidean_caps_distance,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  """Computes the CAPS temporal and spatial smoothness losses.

  Both losses are mean Euclidean distances between deterministic actions (the
  mode of the action distribution). The temporal loss compares the actions at
  each observation and its successor and skips steps where the episode ended,
  since the auto-reset wrapper then stores the first observation of the next
  episode as the successor. The spatial loss compares the actions at each
  observation and at a perturbed copy.

  Args:
    policy_params: Policy network parameters.
    normalizer_params: Parameters of the normalizer.
    data: Transition with any leading batch dimensions.
    rng: Random key for the observation perturbation.
    ppo_network: PPO networks.
    perturbation_fn: Function mapping (rng, observation) to a perturbed
      observation with the same structure, for example
      gaussian_caps_perturbation(0.05).
    action_distance_fn: Distance between two batches of actions, returning one
      distance per sample. Used by both losses.

  Returns:
    A tuple (temporal_loss, spatial_loss).
  """
  dist = ppo_network.parametric_action_distribution
  policy_apply = ppo_network.policy_network.apply

  def deterministic_action(obs):
    return dist.mode(policy_apply(normalizer_params, policy_params, obs))

  perturbed_obs = perturbation_fn(rng, data.observation)

  action = deterministic_action(data.observation)
  next_action = deterministic_action(data.next_observation)
  perturbed_action = deterministic_action(perturbed_obs)

  valid = data.discount
  temporal_distance = action_distance_fn(action, next_action)
  if temporal_distance.shape != valid.shape:
    raise ValueError(
        'The CAPS action distance must return one distance per sample.'
    )
  temporal_loss = jnp.sum(temporal_distance * valid) / jnp.maximum(
      jnp.sum(valid), 1.0
  )
  spatial_loss = jnp.mean(action_distance_fn(action, perturbed_action))
  return temporal_loss, spatial_loss


def compute_ppo_loss(
    params: PPONetworkParams,
    normalizer_params: Any,
    data: types.Transition,
    rng: jnp.ndarray,
    ppo_network: ppo_networks.PPONetworks,
    entropy_cost: float = 1e-4,
    discounting: float = 0.9,
    reward_scaling: float = 1.0,
    gae_lambda: float = 0.95,
    clipping_epsilon: float = 0.3,
    normalize_advantage: bool = True,
    vf_coefficient: float = 0.5,
    clipping_epsilon_value: float | None = None,
    use_distributional_critic: bool = False,
    caps_lambda_t: float = 0.0,
    caps_lambda_s: float = 0.0,
    caps_perturbation_fn: Optional[CapsPerturbationFn] = None,
    caps_action_distance_fn: CapsActionDistanceFn = euclidean_caps_distance,
) -> Tuple[jnp.ndarray, types.Metrics]:
  """Computes PPO loss.

  Args:
    params: Network parameters,
    normalizer_params: Parameters of the normalizer.
    data: Transition that with leading dimension [B, T]. extra fields required
      are ['state_extras']['truncation'] ['policy_extras']['raw_action']
      ['policy_extras']['log_prob']
    rng: Random key
    ppo_network: PPO networks.
    entropy_cost: entropy cost.
    discounting: discounting,
    reward_scaling: reward multiplier.
    gae_lambda: General advantage estimation lambda.
    clipping_epsilon: Policy loss clipping epsilon
    normalize_advantage: whether to normalize advantage estimate
    vf_coefficient: Coefficient for value function loss, for RSL-RL parity this
      should be set to 1.0.
    clipping_epsilon_value: Value function loss clipping epsilon
    use_distributional_critic: If True, use quantile Huber loss for value fn.
    caps_lambda_t: Weight of the CAPS temporal smoothness loss, which penalizes
      the distance between the deterministic actions at consecutive states. See
      Mysore et al., "Regularizing Action Policies for Smooth Control with
      Reinforcement Learning", ICRA 2021 (https://arxiv.org/abs/2012.06644).
    caps_lambda_s: Weight of the CAPS spatial smoothness loss, which penalizes
      the distance between the deterministic actions at a state and at a copy
      perturbed with Gaussian noise.
    caps_perturbation_fn: Function mapping (rng, observation) to a perturbed
      observation with the same structure, used by the CAPS spatial loss, for
      example gaussian_caps_perturbation(0.05, keys=['state']). Defaults to
      gaussian_caps_perturbation(0.05) for array observations and is required
      for dict observations, unless caps_lambda_s is 0.

    caps_action_distance_fn: Distance between two batches of deterministic
      actions, returning one distance per sample, used by both CAPS losses.
      Defaults to euclidean_caps_distance.
  Returns:
    A tuple (loss, metrics)
  """
  parametric_action_distribution = ppo_network.parametric_action_distribution
  policy_apply = ppo_network.policy_network.apply
  value_apply = ppo_network.value_network.apply

  # Put the time dimension first.
  data = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), data)
  policy_logits = policy_apply(
      normalizer_params, params.policy, data.observation
  )

  if use_distributional_critic:
    baseline, baseline_quantiles = value_apply(
        normalizer_params, params.value, data.observation
    )
    terminal_obs = jax.tree_util.tree_map(
        lambda x: x[-1], data.next_observation
    )
    bootstrap_value, _ = value_apply(
        normalizer_params, params.value, terminal_obs
    )
  else:
    baseline = value_apply(normalizer_params, params.value, data.observation)
    terminal_obs = jax.tree_util.tree_map(
        lambda x: x[-1], data.next_observation
    )
    bootstrap_value = value_apply(normalizer_params, params.value, terminal_obs)
    baseline_quantiles = None

  rewards = data.reward * reward_scaling
  truncation = data.extras['state_extras']['truncation']
  termination = (1 - data.discount) * (1 - truncation)

  target_action_log_probs = parametric_action_distribution.log_prob(
      policy_logits, data.extras['policy_extras']['raw_action']
  )
  behaviour_action_log_probs = data.extras['policy_extras']['log_prob']

  vs, advantages = compute_gae(
      truncation=truncation,
      termination=termination,
      rewards=rewards,
      values=baseline,
      bootstrap_value=bootstrap_value,
      lambda_=gae_lambda,
      discount=discounting,
  )
  # Do not normalize the gae_returns. The returns must remain in the same scale
  # as your rewards so the value network learns the true physical scale of the
  # task (e.g., energy consumption or tracking error).
  gae_returns = jax.lax.stop_gradient(
      jnp.add(advantages, jax.lax.stop_gradient(baseline))
  )
  if normalize_advantage:
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
  rho_s = jnp.exp(target_action_log_probs - behaviour_action_log_probs)

  surrogate_loss1 = rho_s * advantages
  surrogate_loss2 = (
      jnp.clip(rho_s, 1 - clipping_epsilon, 1 + clipping_epsilon) * advantages
  )

  policy_loss = -jnp.mean(jnp.minimum(surrogate_loss1, surrogate_loss2))

  # Value function loss
  if use_distributional_critic:
    v_loss = (
        quantile_huber_loss(
            baseline_quantiles,  # pyrefly: ignore[bad-argument-type]
            gae_returns,
            kappa=clipping_epsilon_value,  # pyrefly: ignore[bad-argument-type]
        )
        * vf_coefficient
    )
  else:
    v_error = vs - baseline
    v_loss = v_error * v_error
    if clipping_epsilon_value is not None:
      old_values = data.extras['policy_extras']['value']
      v_clipped = old_values + jnp.clip(
          baseline - old_values,
          -clipping_epsilon_value,
          clipping_epsilon_value,
      )
      v_loss_clipped = (vs - v_clipped) ** 2
      v_loss = jnp.maximum(v_loss, v_loss_clipped)
    v_loss = jnp.mean(v_loss) * 0.5 * vf_coefficient

  # Entropy reward
  entropy = jnp.mean(parametric_action_distribution.entropy(policy_logits, rng))
  entropy_loss = entropy_cost * -entropy

  total_loss = policy_loss + v_loss + entropy_loss

  caps_metrics = {}
  if caps_lambda_t > 0 or caps_lambda_s > 0:
    caps_temporal_loss, caps_spatial_loss = compute_caps_loss(
        params.policy,
        normalizer_params,
        data,
        jax.random.fold_in(rng, 1),
        ppo_network,
        resolve_caps_perturbation(
            caps_perturbation_fn,
            isinstance(data.observation, Mapping),
            caps_lambda_s,
        ),
        caps_action_distance_fn,
    )
    total_loss += (
        caps_lambda_t * caps_temporal_loss + caps_lambda_s * caps_spatial_loss
    )
    caps_metrics = {
        'caps_temporal_loss': caps_temporal_loss,
        'caps_spatial_loss': caps_spatial_loss,
    }

  new_dist = parametric_action_distribution.create_dist(policy_logits)
  if hasattr(new_dist, 'kl_divergence'):
    old_dist_params = data.extras['policy_extras']['distribution_params']
    old_dist = parametric_action_distribution.create_dist(old_dist_params)
    kl = jnp.mean(new_dist.kl_divergence(old_dist))
  else:
    kl = jnp.array(0.0)

  policy_dist_mean_std = jnp.mean(new_dist.scale)
  policy_dist_max_std = jnp.max(new_dist.scale)
  policy_dist_min_std = jnp.min(new_dist.scale)
  policy_dist_mean_loc = jnp.mean(new_dist.loc)
  policy_dist_max_loc = jnp.max(new_dist.loc)
  policy_dist_min_loc = jnp.min(new_dist.loc)

  return total_loss, {
      'total_loss': total_loss,
      'policy_loss': policy_loss,
      'v_loss': v_loss,
      'entropy_loss': entropy_loss,
      'kl_mean': kl,
      'policy_dist_mean_std': policy_dist_mean_std,
      'policy_dist_max_std': policy_dist_max_std,
      'policy_dist_min_std': policy_dist_min_std,
      'policy_dist_mean_loc': policy_dist_mean_loc,
      'policy_dist_max_loc': policy_dist_max_loc,
      'policy_dist_min_loc': policy_dist_min_loc,
      **caps_metrics,
  }

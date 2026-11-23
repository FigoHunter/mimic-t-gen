"""PPO configuration for the mimic task.

Upstream's agent configuration is written for the pre-4.0 API: it fills ``policy``
and ``empirical_normalization`` and leaves ``obs_groups`` unset, all of which Isaac
Lab's compatibility shim treats as deprecated and translates only if the caller
remembers to run the translation. The hyperparameters are upstream's, unchanged --
they are what BeyondMimic tunes tracking with. Only the shape of the configuration is
different: ``actor`` and ``critic`` models and an explicit mapping from the
environment's observation groups onto the algorithm's.

The output distribution is parameterized the 4.x way -- ``stochastic``,
``init_noise_std``, ``noise_std_type`` -- because the runner is rsl-rl-lib 4.0.1 and
Isaac Lab's shim keys off which rsl-rl is installed: under 5.x it converts these
into a ``distribution_cfg``, and under 4.x it requires them and deletes any
``distribution_cfg`` it finds.
"""

from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class MimicPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO for G1 motion tracking on writable terrain."""

    num_steps_per_env = 24
    max_iterations = 12000
    save_interval = 500
    experiment_name = "g1_mimic"
    empirical_normalization = False
    """Superseded by per-model ``obs_normalization``; set only so the deprecated
    field is not left unresolved."""

    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    """The environment's ``critic`` group is the privileged one, which includes the
    body poses the actor does not see."""

    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        stochastic=True,
        init_noise_std=1.0,
        noise_std_type="scalar",
        state_dependent_std=False,
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        stochastic=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

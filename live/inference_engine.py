"""
live/inference_engine.py
========================
Loads the trained DQN policy network and runs inference on live observations.

Key design decisions:
  - Model is loaded ONCE at startup (expensive) and reused every candle.
  - Always runs in eval() mode with torch.no_grad() — no gradient tracking.
  - Uses the same ActionInterpolator from training for smooth position transitions.
  - Greedy action selection (no epsilon exploration in live mode).
"""

import logging
import os

import numpy as np
import torch

from live.config import MODEL_PATH, NUM_ACTIONS, DECISION_INTERVAL, WINDOW_SIZE

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Action Interpolator (same as experiments/train_chronological.py)
# ---------------------------------------------------------------------------

class ActionInterpolator:
    """
    Smoothly interpolates position between DQN decision points.

    The DQN makes a new decision every DECISION_INTERVAL steps (default 5).
    Between decisions, the position linearly interpolates toward the target bin.
    This replicates training behaviour and avoids abrupt position swings.
    """

    def __init__(self, num_bins: int = NUM_ACTIONS, interpolation_steps: int = DECISION_INTERVAL):
        self.bin_values         = np.linspace(-1.0, 1.0, num_bins)
        self.interpolation_steps = interpolation_steps
        self.current_value      = 0.0
        self.target_bin         = 10       # start at neutral (bin 10 = 0.0)
        self.step_count         = 0

    def start_interpolation(self, target_bin: int) -> None:
        self.target_bin = target_bin
        self.step_count = 0

    def get_next_value(self) -> float:
        if self.step_count >= self.interpolation_steps:
            return float(self.bin_values[self.target_bin])
        alpha = self.step_count / self.interpolation_steps
        target_value  = float(self.bin_values[self.target_bin])
        interpolated  = self.current_value * (1 - alpha) + target_value * alpha
        self.step_count += 1
        return interpolated

    def update_current(self, value: float) -> None:
        self.current_value = value


# ---------------------------------------------------------------------------
# DQN Model  (must match core/simplified_agent.py exactly)
# ---------------------------------------------------------------------------

class DQN(torch.nn.Module):
    """Identical 4-layer DQN used during training."""

    def __init__(self, input_dim: int, output_dim: int = NUM_ACTIONS):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_dim, 128)
        self.fc2 = torch.nn.Linear(128, 256)
        self.fc3 = torch.nn.Linear(256, 128)
        self.fc4 = torch.nn.Linear(128, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)


# ---------------------------------------------------------------------------
# Inference Engine
# ---------------------------------------------------------------------------

class InferenceEngine:
    """
    Loads the trained DQN and produces position signals for each new candle.

    Args:
        model_path:  Path to policy_net.pth saved by the training script.
        input_dim:   Size of the observation vector (23 with default settings).
        use_interpolation: If True, smooth position via ActionInterpolator.
        decision_interval: How many steps between full DQN re-evaluations.
    """

    def __init__(
        self,
        model_path:          str  = MODEL_PATH,
        input_dim:           int  = WINDOW_SIZE + 3,   # 20 + shares + balance + rsi = 23
        use_interpolation:   bool = True,
        decision_interval:   int  = DECISION_INTERVAL,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at: {model_path}\n"
                f"Run experiments/train_chronological.py first, then update MODEL_PATH in live/config.py"
            )

        self.policy_net = DQN(input_dim, NUM_ACTIONS)
        self.policy_net.load_state_dict(
            torch.load(model_path, map_location="cpu")
        )
        self.policy_net.eval()
        logger.info("DQN model loaded from %s (input_dim=%d)", model_path, input_dim)

        self._bin_values        = np.linspace(-1.0, 1.0, NUM_ACTIONS)
        self._step_count        = 0
        self._decision_interval = decision_interval
        self._use_interpolation = use_interpolation
        self._interpolator      = ActionInterpolator(NUM_ACTIONS, decision_interval)

        # Store last Q-values for logging
        self.last_q_values:     np.ndarray | None = None
        self.last_action_bin:   int   = 10    # neutral
        self.last_action_value: float = 0.0

    # ------------------------------------------------------------------
    # Main inference call
    # ------------------------------------------------------------------

    def predict(self, observation: np.ndarray) -> tuple[float, int, np.ndarray]:
        """
        Given a (23,) observation, return the target position.

        Args:
            observation: float32 array of shape (23,).

        Returns:
            (position_value, action_bin, q_values)
            position_value : float in [-1.0, +1.0]  (-1=short, 0=flat, +1=long)
            action_bin     : int  in [0, 20]
            q_values       : float32 array of shape (21,)
        """
        if self._step_count % self._decision_interval == 0:
            # Full DQN evaluation — make a new decision
            obs_t    = torch.FloatTensor(observation).unsqueeze(0)
            with torch.no_grad():
                q_vals = self.policy_net(obs_t).cpu().numpy()[0]

            target_bin = int(np.argmax(q_vals))
            self.last_q_values = q_vals

            if self._use_interpolation:
                self._interpolator.start_interpolation(target_bin)
                pos_value = self._interpolator.get_next_value()
            else:
                pos_value = float(self._bin_values[target_bin])
        else:
            # Between decisions — interpolate
            if self._use_interpolation:
                pos_value = self._interpolator.get_next_value()
            else:
                pos_value = float(self._bin_values[self.last_action_bin])

            # Recompute Q-values for logging (lightweight)
            obs_t = torch.FloatTensor(observation).unsqueeze(0)
            with torch.no_grad():
                q_vals = self.policy_net(obs_t).cpu().numpy()[0]
            self.last_q_values = q_vals

        # Find nearest bin for the interpolated value
        action_bin = int(np.argmin(np.abs(self._bin_values - pos_value)))

        # Update state
        if self._use_interpolation:
            self._interpolator.update_current(pos_value)
        self.last_action_bin   = action_bin
        self.last_action_value = pos_value
        self._step_count      += 1

        return pos_value, action_bin, self.last_q_values

    def reset(self) -> None:
        """Reset step counter and interpolator (call at start of each session)."""
        self._step_count = 0
        self._interpolator = ActionInterpolator(NUM_ACTIONS, self._decision_interval)
        logger.info("InferenceEngine reset for new session")

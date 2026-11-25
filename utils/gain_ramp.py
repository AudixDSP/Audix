"""In-place zero-allocation linear gain interpolation helper."""

from __future__ import annotations

import numpy as np


class GainRamp:
    """Provides in-place linear gain interpolation across audio frames without steady-state allocations."""

    def __init__(self, frame_samples: int, initial_gain: float = 1.0) -> None:
        self.frame_samples = max(1, int(frame_samples))
        self.current_gain = float(initial_gain)
        self._ramp = np.empty((self.frame_samples,), dtype=np.float32)
        self._ramp_2d = self._ramp[:, np.newaxis]
        if self.frame_samples > 1:
            self._positions = np.arange(self.frame_samples, dtype=np.float32) / float(self.frame_samples - 1)
        else:
            self._positions = np.zeros((1,), dtype=np.float32)

    def apply(self, frame: np.ndarray, target_gain: float) -> None:
        """Apply gain in-place to 1D or 2D audio frames, linearly ramping if gain changed."""
        gain = float(target_gain)
        n = frame.shape[0]
        if n == 0:
            self.current_gain = gain
            return
        if self.current_gain != gain:
            if n == self.frame_samples and self.frame_samples > 1:
                np.multiply(self._positions, gain - self.current_gain, out=self._ramp)
                np.add(self._ramp, self.current_gain, out=self._ramp)
                if frame.ndim == 1:
                    frame *= self._ramp
                else:
                    frame *= self._ramp_2d
            elif n < self.frame_samples and n > 1:
                ramp_slice = self._ramp[:n]
                scale = (gain - self.current_gain) * (float(self.frame_samples - 1) / float(n - 1))
                np.multiply(self._positions[:n], scale, out=ramp_slice)
                np.add(ramp_slice, self.current_gain, out=ramp_slice)
                if frame.ndim == 1:
                    frame *= ramp_slice
                else:
                    frame *= self._ramp_2d[:n]
            elif n > self.frame_samples and self.frame_samples > 1:
                np.multiply(self._positions, gain - self.current_gain, out=self._ramp)
                np.add(self._ramp, self.current_gain, out=self._ramp)
                if frame.ndim == 1:
                    frame[: self.frame_samples] *= self._ramp
                else:
                    frame[: self.frame_samples] *= self._ramp_2d
                frame[self.frame_samples :] *= gain
            else:
                frame *= gain
            self.current_gain = gain
        elif gain != 1.0:
            frame *= gain

    def reset(self, gain: float = 1.0) -> None:
        """Reset current gain to specified value without allocating."""
        self.current_gain = float(gain)

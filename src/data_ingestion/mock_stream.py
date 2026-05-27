"""
Local Synthetic Data Streaming via BrainFlow

Phase 2 of the BioMEMS simulator: prove real-time buffer functionality
by streaming mock bio-signals through the pipeline.

BrainFlow's SYNTHETIC_BOARD generates multi-channel mock EEG data
that can be processed, filtered, and visualized without external hardware.

References:
- BrainFlow documentation: https://brainflow.readthedocs.io/
- BoardShim for data buffering
- DataFilter for ICA and bandpass filtering
- Matplotlib FuncAnimation for real-time visualization
"""

from __future__ import annotations

from collections import deque

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from brainflow.board_shim import BoardIds, BoardShim  # type: ignore[import-untyped]

# ---------------------------------------------------------------------------
# Synthetic data streamer
# ---------------------------------------------------------------------------

class MockDataStream:
    """Stream synthetic bio-signal data for local testing.

    Wraps BrainFlow's SYNTHETIC_BOARD to generate continuous multi-channel
    mock EEG data, buffer it, and optionally apply ICA filtering.

    Args:
        num_channels: Number of channels (default 64, matching PhysioNet datasets).
        sampling_rate: Sampling rate in Hz (default 256).
        buffer_seconds: Rolling buffer size in seconds.
        apply_ica: Whether to run Independent Component Analysis on buffered data.

    Example:
        >>> stream = MockDataStream(num_channels=64, buffer_seconds=15)
        >>> stream.start()
        >>> data = stream.get_buffer()  # pandas DataFrame
        >>> stream.stop()
    """

    def __init__(
        self,
        num_channels: int = 64,
        sampling_rate: int = 256,
        buffer_seconds: float = 15.0,
        apply_ica: bool = False,
    ) -> None:
        self.num_channels = num_channels
        self.sampling_rate = sampling_rate
        self.buffer_seconds = buffer_seconds
        self.apply_ica = apply_ica

        self._board: BoardShim | None = None
        self._running = False
        self._buffer: deque[np.ndarray] = deque(maxlen=int(self.sampling_rate * self.buffer_seconds))
        self._sample_count = 0

    def start(self) -> None:
        """Initialize the synthetic board and start streaming."""
        self._board = BoardShim(BoardIds.SYNTHETIC_BOARD.value)
        self._board.prepare_session()
        self._board.start_stream(
            streaming_callback=self._on_sample,
            streaming_board_id=1,
        )
        self._running = True

    def stop(self) -> None:
        """Stop streaming and release resources."""
        self._running = False
        if self._board is not None:
            self._board.stop_stream()
            self._board.release_session()
            self._board = None

    def _on_sample(self, data: np.ndarray, board_id: int) -> None:
        """Callback invoked by BrainFlow for each streaming sample.

        Each sample contains one time-point across all channels.
        """
        self._buffer.append(data)
        self._sample_count += 1

    def get_buffer(self) -> pd.DataFrame:
        """Get the current buffer as a pandas DataFrame.

        Returns:
            DataFrame with shape (samples, channels).
        """
        if not self._buffer:
            return pd.DataFrame()

        data = np.array(self._buffer)
        return pd.DataFrame(data, columns=[f"ch_{i}" for i in range(self.num_channels)])

    def get_latest(self) -> np.ndarray:
        """Get the most recent sample."""
        if not self._buffer:
            return np.zeros(self.num_channels)
        return self._buffer[-1]

    @property
    def sample_count(self) -> int:
        return self._sample_count


# ---------------------------------------------------------------------------
# Real-time visualization
# ---------------------------------------------------------------------------

def visualize_stream(
    stream: MockDataStream,
    channels: list[int] | None = None,
    duration_seconds: float = 30.0,
) -> tuple[plt.Figure, animation.FuncAnimation]:
    """Create a real-time streaming visualization.

    Args:
        stream: A started MockDataStream instance.
        channels: Channel indices to plot. Defaults to first 8.
        duration_seconds: How long to stream before stopping.

    Returns:
        (figure, animation) tuple for display or saving.
    """
    if channels is None:
        channels = list(range(min(8, stream.num_channels)))

    num_ch = len(channels)
    fig, axes = plt.subplots(num_ch, 1, figsize=(12, 4 * num_ch), sharex=True)
    if num_ch == 1:
        axes = [axes]

    # Initialize line objects
    lines = []

    for ax in axes:
        line, = ax.plot([], [], linewidth=0.5)
        ax.set_ylim(-5, 5)
        ax.set_ylabel("uV")
        lines.append(line)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("BioMEMS Simulator — Synthetic Data Stream", fontsize=14)

    def animate(frame: int) -> list:
        df = stream.get_buffer()
        if df.empty:
            return lines

        data = df.values
        n = len(data)
        x = np.arange(n) / stream.sampling_rate

        for i, ch in enumerate(channels):
            if ch < data.shape[1]:
                lines[i].set_data(x, data[:, ch])
                axes[i].set_title(f"Channel {ch}")

        return lines

    ani = animation.FuncAnimation(
        fig, animate, interval=50, blit=True, cache_frame_data=False
    )

    return fig, ani


# ---------------------------------------------------------------------------
# CLI entry point — streaming demo
# ---------------------------------------------------------------------------

def main() -> None:
    """Demo: start a synthetic stream and visualize for 15 seconds."""
    print("=" * 60)
    print("BioMEMS Neural Interface Simulator — Data Streaming")
    print("=" * 60)

    try:
        stream = MockDataStream(
            num_channels=64,
            sampling_rate=256,
            buffer_seconds=15.0,
        )

        print(f"\n  Channels:     {stream.num_channels}")
        print(f"  Sample rate:  {stream.sampling_rate} Hz")
        print(f"  Buffer:       {stream.buffer_seconds} seconds")
        print(f"  Max buffer:   {int(stream.sampling_rate * stream.buffer_seconds)} samples")

        stream.start()
        print("\n  ✓ Synthetic board started")

        # Let it stream for a bit
        import time
        time.sleep(5)

        print(f"  ✓ Buffered {stream.sample_count} samples")

        df = stream.get_buffer()
        if not df.empty:
            print("\n  Buffer stats:")
            print(f"    Shape: {df.shape}")
            print(f"    Channels: {df.shape[1]}")
            print(f"    Samples: {df.shape[0]}")

        fig, ani = visualize_stream(stream, duration_seconds=15)
        print(f"  ✓ Visualization created ({len(fig.get_axes())} subplots)")

        stream.stop()
        print("  ✓ Stream stopped cleanly")

    except ImportError as e:
        print(f"\n  ✗ BrainFlow not installed: {e}")
        print("  Install with: pip install brainflow")
        print("\n  Falling back to pure numpy synthetic data...")

        # Fallback: generate synthetic data without BrainFlow
        _numpy_fallback_demo()

    print()


def _numpy_fallback_demo() -> None:
    """Pure numpy fallback when BrainFlow is not installed."""
    print("\n  Generating synthetic EEG-like data (numpy fallback)...")

    t = np.linspace(0, 15, int(256 * 15))  # 15 seconds at 256 Hz
    num_channels = 64

    data = np.zeros((len(t), num_channels))
    for ch in range(num_channels):
        # Mix of alpha, beta, theta, and noise
        freqs = [8 + ch * 0.5, 20 + ch * 0.3, 4 + ch * 0.2]
        for freq in freqs:
            data[:, ch] += np.sin(2 * np.pi * freq * t) * np.exp(-ch * 0.02)
        data[:, ch] += np.random.randn(len(t)) * 0.5

    df = pd.DataFrame(data, columns=[f"ch_{i}" for i in range(num_channels)])

    print(f"  Generated {len(t)} samples × {num_channels} channels")
    print(f"  Shape: {df.shape}")

    # Quick visualization
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    for i, ch in enumerate([0, 10, 20, 30]):
        axes[i].plot(t, df[f"ch_{ch}"].values, linewidth=0.5)
        axes[i].set_title(f"Channel {ch}")
        axes[i].set_ylim(-5, 5)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("BioMEMS Simulator — Synthetic Data (NumPy Fallback)")

    # Save instead of showing (headless)
    plt.savefig("/tmp/biomems_mock_stream.png", dpi=100, bbox_inches="tight")
    print("  → Saved plot to /tmp/biomems_mock_stream.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

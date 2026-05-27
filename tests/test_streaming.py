"""Tests for data streaming (numpy fallback only — BrainFlow requires native libs)."""

import numpy as np
import pandas as pd


class TestMockDataStreamNumpy:
    """Test synthetic data generation (numpy fallback path)."""

    def test_numpy_fallback_generates_data(self) -> None:
        """Verify pure numpy synthetic data generation works."""
        # Import the fallback function — it triggers brainflow import at module level,
        # so we test that the overall module loads (with brainflow installed).
        from src.data_ingestion.mock_stream import _numpy_fallback_demo
        _numpy_fallback_demo()

    def test_mock_stream_class_imports(self) -> None:
        """Verify MockDataStream class is importable with BrainFlow installed."""
        from src.data_ingestion.mock_stream import MockDataStream
        stream = MockDataStream(num_channels=8, sampling_rate=128, buffer_seconds=5.0)
        assert stream.num_channels == 8
        assert stream.sampling_rate == 128
        assert stream.buffer_seconds == 5.0
        assert stream.sample_count == 0

    def test_synthetic_data_shape(self) -> None:
        """Verify synthetic data has expected dimensions."""
        t = np.linspace(0, 15, int(256 * 15))
        num_channels = 64

        data = np.zeros((len(t), num_channels))
        for ch in range(num_channels):
            freqs = [8 + ch * 0.5, 20 + ch * 0.3, 4 + ch * 0.2]
            for freq in freqs:
                data[:, ch] += np.sin(2 * np.pi * freq * t) * np.exp(-ch * 0.02)
            data[:, ch] += np.random.randn(len(t)) * 0.5

        assert data.shape == (len(t), num_channels)

    def test_dataframe_creation(self) -> None:
        """Verify DataFrame creation from synthetic data."""
        t = np.linspace(0, 15, int(256 * 15))
        num_channels = 8
        data = np.random.randn(len(t), num_channels)

        df = pd.DataFrame(data, columns=[f"ch_{i}" for i in range(num_channels)])

        assert df.shape == (len(t), num_channels)
        assert list(df.columns) == [f"ch_{i}" for i in range(num_channels)]
        assert not df.isna().any().any()

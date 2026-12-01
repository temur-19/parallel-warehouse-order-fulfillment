"""Backward-compatible CPU training entry point.

The old implementation used CUDA/PyTorch. Training now uses scikit-learn
through MPI, so the same command can be run on an ordinary CPU server.
"""

from app.ml.train import train_model


if __name__ == "__main__":
    train_model()

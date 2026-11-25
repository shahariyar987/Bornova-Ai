"""Model tests. Skipped automatically if PyTorch is not installed."""
import pytest

torch = pytest.importorskip("torch")

from bornova.htr.model import HTRModel  # noqa: E402


@pytest.mark.parametrize("sequence", ["bilstm", "transformer"])
def test_output_shape_and_one_training_step(sequence):
    model = HTRModel(num_classes=20, backbone="small", sequence=sequence, hidden=64, layers=2, heads=4)
    x = torch.rand(2, 1, 64, 256)
    log_probs = model(x)
    steps = 256 // 4
    assert log_probs.shape == (steps, 2, 20)

    targets = torch.tensor([1, 2, 3, 4, 5, 6])
    loss = torch.nn.CTCLoss(zero_infinity=True)(
        log_probs, targets, torch.full((2,), steps), torch.tensor([3, 3]))
    loss.backward()
    assert torch.isfinite(loss)

import torch
import torch.nn as nn
import torch.nn.functional as F


def uniform_init(*shape: int) -> torch.Tensor:
    tensor = torch.empty(*shape)
    nn.init.kaiming_uniform_(tensor)
    return tensor


class Perplexity(nn.Module):
    EPS = 1e-8

    def __init__(self, codebook_size: int):
        super().__init__()
        self.codebook_size = codebook_size

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        counts = torch.bincount(indices.flatten(), minlength=self.codebook_size).float()
        probs = counts / counts.sum()
        return torch.exp(-torch.sum(probs * torch.log(probs + self.EPS)))


class VectorQuantizationLoss(nn.Module):
    """
    VQ training loss: codebook loss + commitment loss.

    The codebook loss pulls entries toward encoder outputs (gradient to codebook).
    The commitment loss pulls encoder outputs toward entries (gradient to encoder).
    """

    def __init__(self, commitment_cost: float = 1.0):
        super().__init__()
        self.commitment_cost = commitment_cost

    def forward(self, z: torch.Tensor, z_q: torch.Tensor) -> torch.Tensor:
        codebook_loss = F.mse_loss(z_q, z.detach())
        commitment_loss = F.mse_loss(z_q.detach(), z)
        return codebook_loss + self.commitment_cost * commitment_loss


class CommitmentLoss(nn.Module):
    def __init__(self, commitment_cost: float = 1.0):
        super().__init__()
        self.commitment_cost = commitment_cost

    def forward(self, z: torch.Tensor, z_q: torch.Tensor) -> torch.Tensor:
        return self.commitment_cost * F.mse_loss(z_q.detach(), z)


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size: int, embedding_dim: int):
        super().__init__()
        self.codebook_size = codebook_size
        self.embedding_dim = embedding_dim
        self.codebook = nn.Embedding(codebook_size, embedding_dim)
        self.codebook.weight.data.copy_(uniform_init(codebook_size, embedding_dim))

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        assert z.dim() == 3
        B, D, T = z.shape
        flat_z = z.permute(0, 2, 1).reshape(B * T, D)
        distances = torch.cdist(flat_z, self.codebook.weight)
        indices = distances.argmin(dim=1)
        return indices.view(B, T)

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        return self.codebook(indices).permute(0, 2, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(z))


class VectorQuantizerEMA(VectorQuantizer):
    def __init__(
        self,
        codebook_size: int,
        embedding_dim: int,
        decay: float = 0.99,
        eps: float = 1e-5,
    ):
        super().__init__(codebook_size=codebook_size, embedding_dim=embedding_dim)
        self.decay = decay
        self.eps = eps

        self.register_buffer("ema_counts", torch.zeros(codebook_size))
        self.register_buffer("ema_embedding_sum", self.codebook.weight.data.clone())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, D, T = z.shape
        flat_z = z.permute(0, 2, 1).reshape(B * T, D)

        with torch.no_grad():
            indices = self.encode(z).reshape(-1)

            if self.training:
                encodings = F.one_hot(indices, self.codebook_size).type_as(flat_z)
                batch_counts = encodings.sum(dim=0)
                batch_embedding_sum = encodings.t() @ flat_z

                self.ema_counts.mul_(self.decay).add_(batch_counts, alpha=1.0 - self.decay)
                self.ema_embedding_sum.mul_(self.decay).add_(batch_embedding_sum, alpha=1.0 - self.decay)

                total = self.ema_counts.sum()
                smoothed_counts = (
                    (self.ema_counts + self.eps) / (total + self.codebook_size * self.eps) * total
                )
                self.codebook.weight.data.copy_(self.ema_embedding_sum / smoothed_counts.unsqueeze(1))

        return self.decode(indices.view(B, T))


class VectorQuantizerRestart(VectorQuantizer):
    def __init__(self, codebook_size: int, embedding_dim: int, threshold: int = 20):
        super().__init__(codebook_size=codebook_size, embedding_dim=embedding_dim)
        self.threshold = threshold

        self.register_buffer("unused_steps", torch.zeros(codebook_size, dtype=torch.long))

    def _maybe_restart(self, flat_z: torch.Tensor, indices: torch.Tensor):
        counts = torch.bincount(indices, minlength=self.codebook_size)
        used = counts > 0

        self.unused_steps[used] = 0
        self.unused_steps[~used] += 1

        dead = self.unused_steps >= self.threshold
        n_dead = int(dead.sum().item())
        if n_dead > 0:
            random_indices = torch.randint(0, flat_z.shape[0], (n_dead,), device=flat_z.device)
            self.codebook.weight.data[dead] = flat_z[random_indices]
            self.unused_steps[dead] = 0

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        flat_z = z.permute(0, 2, 1).reshape(-1, z.shape[1])
        with torch.no_grad():
            indices = self.encode(z).reshape(-1)
            if self.training:
                self._maybe_restart(flat_z, indices)
        return self.decode(indices.view(z.shape[0], z.shape[2]))

class FiniteScalarQuantizer(nn.Module):
    uses_straight_through_estimator = False

    def __init__(self, levels: list[int], embedding_dim: int):
        super().__init__()
        assert all(l % 2 == 1 for l in levels), "All levels must be odd integers"
        self.levels = levels
        self.fsq_dim = len(levels)
        self.embedding_dim = embedding_dim
        self.codebook_size = 1
        for l in levels:
            self.codebook_size *= l

        self.register_buffer("half_range", torch.tensor([l // 2 for l in levels], dtype=torch.float))
        self.register_buffer("levels_tensor", torch.tensor(levels, dtype=torch.long))
        basis = [1]
        for level in levels[:-1]:
            basis.append(basis[-1] * level)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.long))

        self.project_down = nn.Conv1d(embedding_dim, self.fsq_dim, kernel_size=1)
        self.project_up = nn.Conv1d(self.fsq_dim, embedding_dim, kernel_size=1)

    def _quantize(self, h: torch.Tensor) -> torch.Tensor:
        half_range = self.half_range[None, :, None]
        bounded = torch.tanh(h) * half_range
        quantized = torch.round(bounded)
        return bounded + (quantized - bounded).detach()

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.project_down(z)
        return self._quantize(h)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return self.project_up(codes.float())

    def codes_to_indices(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.dim() != 3:
            raise ValueError(f"Expected FSQ codes with shape [B, fsq_dim, T], got {tuple(codes.shape)}")

        shifted = codes.long() + self.half_range.long()[None, :, None]
        return (shifted * self.basis[None, :, None]).sum(dim=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        codes = self.encode(z)
        return self.decode(codes)


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        codebook_size: int,
        embedding_dim: int,
        n_codebooks: int = 8,
        quantizer_cls: type = VectorQuantizer,
        quantizer_kwargs: dict | None = None,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.embedding_dim = embedding_dim
        self.n_codebooks = n_codebooks

        kw = quantizer_kwargs or {}
        self.codebooks = nn.ModuleList([
            quantizer_cls(codebook_size=codebook_size, embedding_dim=embedding_dim, **kw)
            for _ in range(n_codebooks)
        ])

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        residual = z
        indices = []
        for quantizer in self.codebooks:
            layer_indices = quantizer.encode(residual)
            indices.append(layer_indices)
            residual = residual - quantizer.decode(layer_indices)
        return torch.stack(indices, dim=1)

    def quantize_with_loss(
        self,
        z: torch.Tensor,
        loss_fn: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = z
        z_q = torch.zeros_like(z)
        indices = []
        total_loss = torch.tensor(0.0, device=z.device)
        for quantizer in self.codebooks:
            layer_indices = quantizer.encode(residual)
            quantized = quantizer.decode(layer_indices)
            if loss_fn is not None:
                total_loss = total_loss + loss_fn(residual, quantized)
            indices.append(layer_indices)
            z_q = z_q + quantized
            residual = residual - quantized
        return z_q, torch.stack(indices, dim=1), total_loss

    def decode(self, indices: torch.Tensor, n_layers: int | None = None) -> torch.Tensor:
        if n_layers is None:
            n_layers = self.n_codebooks
        z_q = None
        for i in range(n_layers):
            quantized = self.codebooks[i].decode(indices[:, i])
            z_q = quantized if z_q is None else z_q + quantized
        return z_q

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(z))

"""
visitrack/core/embedder.py
--------------------------
Generates 512-dimensional L2-normalised face embeddings using
a FaceNet InceptionResnetV1 backbone pre-trained on VGGFace2.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1
from PIL import Image

from .detector import FaceDetector

logger = logging.getLogger(__name__)

PRETRAINED_WEIGHTS = "vggface2"  # or "casia-webface"


class FaceEmbedder:
    """
    Converts face images into compact embedding vectors.

    Parameters
    ----------
    weights_path : Path | None
        Optional path to fine-tuned ``.pth`` weights.  When *None* the
        off-the-shelf VGGFace2 pre-trained weights are used.
    device : torch.device | None
        Inference device; defaults to CUDA when available.
    """

    EMBEDDING_DIM = 512

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = InceptionResnetV1(pretrained=PRETRAINED_WEIGHTS).to(self.device)

        if weights_path and Path(weights_path).exists():
            state = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state)
            logger.info("Loaded fine-tuned weights from %s", weights_path)

        self.model.eval()
        self.detector = FaceDetector(device=self.device)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def embed_tensor(self, face_tensor: torch.Tensor) -> torch.Tensor:
        """
        Compute an embedding from an already-cropped face tensor.

        Parameters
        ----------
        face_tensor : torch.Tensor
            Shape ``(3, 160, 160)`` or ``(B, 3, 160, 160)``.

        Returns
        -------
        torch.Tensor
            Shape ``(512,)`` L2-normalised embedding (single face) or
            ``(B, 512)`` for a batch.
        """
        if face_tensor.ndim == 3:
            face_tensor = face_tensor.unsqueeze(0)
        face_tensor = face_tensor.to(self.device)
        embedding = self.model(face_tensor)
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding.squeeze(0).cpu()

    @torch.no_grad()
    def embed_image(self, image: Image.Image) -> Optional[torch.Tensor]:
        """
        Detect the primary face in *image* and return its embedding.

        Returns *None* when no face can be detected.
        """
        face_tensor = self.detector.detect(image)
        if face_tensor is None:
            return None
        return self.embed_tensor(face_tensor)

    @torch.no_grad()
    def embed_images(self, images: list[Image.Image]) -> list[Optional[torch.Tensor]]:
        """Batch variant of :meth:`embed_image`."""
        return [self.embed_image(img) for img in images]

    # ------------------------------------------------------------------
    # Similarity helpers
    # ------------------------------------------------------------------

    @staticmethod
    def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
        """Cosine similarity in ``[−1, 1]``."""
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

    @staticmethod
    def euclidean_distance(a: torch.Tensor, b: torch.Tensor) -> float:
        """L2 distance between two unit-norm embeddings (range ``[0, 2]``)."""
        return float(torch.dist(a, b).item())

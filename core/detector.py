"""
visitrack/core/detector.py
--------------------------
Thin wrapper around MTCNN for face detection and cropping.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image

logger = logging.getLogger(__name__)


class FaceDetector:
    """
    Detects and crops a single dominant face from an image.

    Parameters
    ----------
    image_size : int
        Side length (px) of the square face crop fed to the embedder.
    margin : int
        Pixel margin added around the detected face box.
    min_face_size : int
        Minimum face size (px) to detect.
    device : torch.device | None
        Inference device; defaults to CUDA when available.
    """

    def __init__(
        self,
        image_size: int = 160,
        margin: int = 14,
        min_face_size: int = 20,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=True,
            keep_all=False,          # Only keep the largest / most-confident face
            device=self.device,
        )

    def detect(self, image: Image.Image) -> Optional[torch.Tensor]:
        """
        Detect the primary face in *image* and return a normalised face tensor.

        Parameters
        ----------
        image : PIL.Image.Image
            RGB image of any size.

        Returns
        -------
        torch.Tensor | None
            Shape ``(3, image_size, image_size)`` float32 tensor, or *None* if
            no face was detected.
        """
        image = image.convert("RGB")
        face_tensor = self.mtcnn(image)
        if face_tensor is None:
            logger.debug("No face detected in the provided image.")
        return face_tensor

    def detect_with_box(
        self, image: Image.Image
    ) -> tuple[Optional[torch.Tensor], Optional[list]]:
        """
        Return both the face crop tensor and the bounding box coordinates.

        Returns
        -------
        (tensor, boxes) where *boxes* is a list of ``[x1, y1, x2, y2]`` or None.
        """
        image = image.convert("RGB")
        face_tensor, prob, boxes = self.mtcnn(image, return_prob=True), None, None
        boxes, probs = self.mtcnn.detect(image)
        return face_tensor, boxes

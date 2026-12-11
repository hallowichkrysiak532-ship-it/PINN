"""Sun Plate predicts whole-leaf reflectance from physical internal transmission."""

from torch import Tensor

from ..utils.optics import Sun5BDecoder, internal_transmittance, spectral_cnn


class SunPlateDecoder(Sun5BDecoder):
    def __init__(self, ratio_w: float = 0.5) -> None:
        super().__init__(ratio_w)
        self.comeon2 = spectral_cnn(8)

    def _decode(self, depth: Tensor, layers: Tensor, *, mixed_only: bool):
        transmission = internal_transmittance(depth)
        features = self.plate_features(transmission, layers)
        replacement = self.comeon2(features)[:, :, 1:-1]
        outputs = self.mix_plate_output(transmission, layers, replacement)
        return outputs[0] if mixed_only else outputs

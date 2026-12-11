"""Sun Both predicts whole-leaf reflectance directly from optical depth."""

from torch import Tensor

from ..utils.optics import Sun5BDecoder, internal_transmittance, spectral_cnn


class SunBothDecoder(Sun5BDecoder):
    def __init__(self, ratio_w: float = 0.5) -> None:
        super().__init__(ratio_w)
        self.comeon2 = spectral_cnn(8)

    def _decode(self, depth: Tensor, layers: Tensor, *, mixed_only: bool):
        features = self.plate_features(depth, layers)
        replacement = self.comeon2(features)[:, :, 1:-1]
        outputs = self.mix_plate_output(internal_transmittance(depth), layers, replacement)
        return outputs[0] if mixed_only else outputs

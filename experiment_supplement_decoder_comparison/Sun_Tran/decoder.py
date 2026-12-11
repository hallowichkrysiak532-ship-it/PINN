"""Sun Tran replaces the single-layer internal transmission function with a CNN."""

from torch import Tensor

from ..utils.optics import Sun5BDecoder, internal_transmittance, spectral_cnn


class SunTranDecoder(Sun5BDecoder):
    def __init__(self, ratio_w: float = 0.5) -> None:
        # Only Tran clamps the initial mixing weight in the source notebook.
        super().__init__(ratio_w=max(0.0001, min(1.0, ratio_w)))
        self.comeon1 = spectral_cnn(1)

    def _decode(self, depth: Tensor, layers: Tensor, *, mixed_only: bool):
        physical = internal_transmittance(depth)
        learned = self.comeon1(depth[:, None, :])[:, 0, 1:-1]
        mixed = self.mix(physical, learned)
        reflectance = self.plate_reflectance(mixed, layers)
        if mixed_only:
            return reflectance
        return reflectance, self.plate_reflectance(learned, layers)

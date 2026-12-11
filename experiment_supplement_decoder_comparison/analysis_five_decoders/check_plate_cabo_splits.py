"""Check the fixed-state, reconstruction and trait endpoints on all complete CABO rows."""

import json

import numpy as np
import pandas as pd
import torch

from closed_loop import load_system
from fixed_geometry import FIVE, OUT, SEEDS, control, sun


def main():
    torch.set_num_threads(4)
    rt = control.exp35.FrozenRuntime(torch.device("cpu"), control.exp35.Config(
        use_amp=False, encoder_batch_size=64, decoder_batch_size=32))
    train, validation, _, _ = sun.load_comparison_data()
    locked = json.loads((OUT / "loop_manifest.json").read_text(encoding="utf-8"))
    hashes = {(v["model"],v["seed"]):v["file_sha256"] for v in locked["checkpoints"]}
    registered = pd.read_csv(control.OUTPUT / "common_anchor_registry.csv")
    rows = []
    for seed in SEEDS:
        for name in (FIVE, "Sun_Plate"):
            encoder, decoder, info = load_system(rt, name, seed)
            if info["file_sha256"] != hashes[name,seed]:
                raise ValueError(f"Unexpected checkpoint for {name}/{seed}")
            for role, source in (("train",train),("validation",validation)):
                spectra, labels = source["CABO"]
                # Anth is unused by both 5B-based decoders. Require the seven other native labels for Cm and the chart.
                complete = torch.isfinite(labels[:,[0,1,2,4,5,6,7]]).all(dim=1)
                original_ids = torch.where(complete)[0].numpy()
                truth = labels[complete].numpy().copy()
                truth[:,3] = 0
                spectra = spectra[complete]
                measured = spectra[:,0,:2000].numpy().astype(np.float64)
                fixed = rt.decode(decoder,truth)[:,:2000].astype(np.float64)
                base = rt.base(encoder,decoder,spectra)
                rebuilt = base["reconstructed"][:,:2000].astype(np.float64)
                pred = base["state"][:,[1,2,5]].astype(np.float64)
                trait_error = (pred - truth[:,[1,2,5]])**2
                anchor = np.isin(original_ids, registered.loc[registered.role.eq(role),"source_row_index"])
                if anchor.sum() != 48:
                    raise ValueError("An archived CABO anchor was excluded")
                for subset, mask in (("all_complete",np.ones(len(truth),dtype=bool)),("anchors",anchor)):
                    rows.append(dict(model=name,seed=seed,role=role,subset=subset,n=int(mask.sum()),
                                     fixed_spectral_mse=np.mean((fixed[mask]-measured[mask])**2),
                                     reconstructed_mse=np.mean((rebuilt[mask]-measured[mask])**2),
                                     trait_mse=trait_error[mask].mean()))
    table = pd.DataFrame(rows)
    if not np.isfinite(table.select_dtypes(include="number")).all().all():
        raise ValueError("Nonfinite CABO endpoint")
    dest = OUT / "sun_vs_5b"
    previous = pd.read_csv(dest / "encoder_swap_by_seed.csv").query("role != 'all' and model=='Sun_Plate'")
    anchor = table.query("subset=='anchors' and model=='Sun_Plate'").merge(previous,on=["model","seed","role"],
                                                                          validate="one_to_one")
    np.testing.assert_allclose(anchor.fixed_spectral_mse,anchor.registered_sun,rtol=1e-4)
    np.testing.assert_allclose(anchor.reconstructed_mse,anchor.encoder_sun_decoder_sun,rtol=1e-4)
    table.to_csv(dest / "plate_cabo_train_validation.csv",index=False)


if __name__ == "__main__":
    main()

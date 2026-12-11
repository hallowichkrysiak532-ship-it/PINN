"""Encoder_VAE.py — VAE extension of the V5_CwSplit encoder.

``StructuredEncoderV5_VAE`` inherits ``StructuredEncoderV5_CwSplit``
(Encoder_SA.py) and replaces every ``RegressionHead`` with a ``VAEHead``
that emits ``(mu, logvar, kl)`` per trait group.

Training objective::

    loss = mse(mu, y_true)
         + LAMBDA_KL * kl_total
        [+ LAMBDA_BP * band_prior_loss]   # optional, same as V5

Inference::

    y_hat = mu   (posterior mean; no sampling)

Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [B, 8]
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from Encoder_SA import StructuredEncoderV5_CwSplit, StructuredEncoderV6_CarSplit

Tensor = torch.FloatTensor


# ---------------------------------------------------------------------------
# Variational regression head
# ---------------------------------------------------------------------------

class VAEHead(nn.Module):
	"""Variational Gaussian regression head over normalised traits.

	Outputs:
	  mu     : sigmoid-bounded posterior mean in (0, 1)  [B, out_dim]
	  logvar : posterior log-variance, clamped [-8, 2]   [B, out_dim]
	  kl     : KL[ N(mu,sigma²) || N(0,I) ] scalar, averaged over batch

	The physical decoder always receives ``mu`` (never sampled z), so the
	inversion path remains stable while still exposing KL-regularised
	uncertainty through ``logvar``.
	"""

	def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
		super().__init__()
		self.drop       = nn.Dropout(p=dropout)
		self.mu_net     = nn.Sequential(nn.Linear(in_dim, out_dim), nn.Sigmoid())
		self.logvar_net = nn.Linear(in_dim, out_dim)

	def forward(self, x: torch.Tensor):
		h      = self.drop(x)
		mu     = self.mu_net(h)
		logvar = self.logvar_net(h).clamp(-8.0, 2.0)
		# KL[ N(mu, sigma^2) || N(0, I) ], averaged over batch and dims
		kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
		return mu, logvar, kl


# ---------------------------------------------------------------------------
# V5 + VAE
# ---------------------------------------------------------------------------

class StructuredEncoderV5_VAE(StructuredEncoderV5_CwSplit):
	"""V5_CwSplit with VAE heads replacing all deterministic RegressionHeads.

	Every trait group (pig / cw / comp / str) gets a ``VAEHead`` that outputs
	``(mu, logvar, kl)`` instead of a plain prediction tensor.

	``forward()`` returns ``mu [B, 8]`` by default, making it a drop-in
	replacement for ``StructuredEncoderV5_CwSplit`` during inference.
	Pass ``return_kl=True`` during training to also obtain ``logvar`` and
	the scalar ``kl_total`` needed to compute the VAE objective.

	``return_band_prior_loss=True`` is inherited from V5 and can be
	combined freely with ``return_kl``.

	Architecture::

		SpecMotifContext + spec_sa
		→ group cross-attentions  (pig / cw / comp / str / res)
		→ gated residual concat
		→ VAEHead per group  →  mu, logvar, kl  (per group)
		→ cat  →  mu [B,8], logvar [B,8], kl_total scalar

	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [B, 8]
	"""

	def __init__(self, **kwargs):
		super().__init__(**kwargs)
		d_model      = kwargs.get('d_model', 128)
		head_dropout = kwargs.get('head_dropout', 0.1)

		# Replace all RegressionHeads with VAEHeads (identical input/output dims)
		self.head_pig  = VAEHead(d_model * 2, 4, dropout=head_dropout)  # Cab,Car,Anth,Brown
		self.head_cw   = VAEHead(d_model * 2, 1, dropout=head_dropout)  # Cw
		self.head_comp = VAEHead(d_model * 2, 2, dropout=head_dropout)  # Prot, CBC
		self.head_str  = VAEHead(d_model * 2, 1, dropout=head_dropout)  # N

	def forward(
		self,
		x: torch.Tensor,
		return_kl: bool = False,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
	):
		"""
		Args:
			x                     : [B, 1, 2001]
			return_kl             : also return logvar [B,8] and scalar kl_total
			return_aux            : return diagnostic dict (includes mu/logvar/kl)
			return_band_prior_loss: also return scalar band_prior_loss

		Returns (depending on flags):
			default                    → mu [B, 8]
			return_kl=True             → (mu, logvar, kl_total)
			return_band_prior_loss=True→ (mu, band_prior_loss)
			both True                  → (mu, logvar, kl_total, band_prior_loss)
			return_aux=True            → dict with 'traits'/'mu'/'logvar'/'kl_loss'/…
		"""
		B = x.size(0)
		pad_mask = (x.squeeze(1) < 0)
		x_clean  = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

		# ---- Token encoding (identical to V5_CwSplit) ----
		tokens        = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)
		tokens_normed = self.motif_ctx(x_clean, tokens_normed, pad_mask=pad_mask)
		# Optional activation checkpointing for memory-constrained full-spectrum
		# training.  This is a runtime-only switch: it adds no parameters and does
		# not change checkpoint/state-dict compatibility.  ``use_reentrant=False``
		# preserves support for keyword arguments and avoids the legacy requirement
		# that an input tensor must already require gradients.
		if (
			self.training
			and torch.is_grad_enabled()
			and bool(getattr(self, "gradient_checkpointing", False))
		):
			tokens_sa = checkpoint(
				lambda value: self.spec_sa(
					value, src_key_padding_mask=pad_mask
				),
				tokens_normed,
				use_reentrant=False,
			)
		else:
			tokens_sa = self.spec_sa(
				tokens_normed, src_key_padding_mask=pad_mask
			)

		# ---- Group cross-attentions ----
		q_pig  = self.q_pig .expand(B, -1, -1)
		q_comp = self.q_comp.expand(B, -1, -1)
		q_str  = self.q_str .expand(B, -1, -1)
		q_res  = self.q_res .expand(B, -1, -1)
		q_cw   = self.q_cw  .expand(B, -1, -1)

		h_pig,  aw_pig  = self.attn_pig (q_pig,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_comp, aw_comp = self.attn_comp(q_comp, tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_str,  aw_str  = self.attn_str (q_str,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_res,  aw_res  = self.attn_res (q_res,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_cw,   aw_cw   = self.attn_cw  (q_cw,   tokens_sa, tokens_sa, key_padding_mask=pad_mask)

		h_pig  = self.latent_norm_pig (h_pig .squeeze(1))
		h_comp = self.latent_norm_comp(h_comp.squeeze(1))
		h_str  = self.latent_norm_str (h_str .squeeze(1))
		h_res  = self.latent_norm_res (h_res .squeeze(1))
		h_cw   = self.latent_norm_cw  (h_cw  .squeeze(1))

		g_pig  = self.gate_pig .sigmoid()
		g_comp = self.gate_comp.sigmoid()
		g_str  = self.gate_str .sigmoid()
		g_cw   = self.gate_cw  .sigmoid()

		# ---- VAE heads → (mu, logvar, kl) per group ----
		mu_pig,  lv_pig,  kl_pig  = self.head_pig (torch.cat([h_pig,  g_pig  * h_res], dim=1))
		mu_cw,   lv_cw,   kl_cw   = self.head_cw  (torch.cat([h_cw,   g_cw   * h_res], dim=1))
		mu_rest, lv_rest, kl_rest = self.head_comp(torch.cat([h_comp, g_comp * h_res], dim=1))
		mu_str,  lv_str,  kl_str  = self.head_str (torch.cat([h_str,  g_str  * h_res], dim=1))

		# Assemble in output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC]
		mu     = torch.cat([mu_str,  mu_pig,  mu_cw,   mu_rest ], dim=1)  # [B, 8]
		logvar = torch.cat([lv_str,  lv_pig,  lv_cw,   lv_rest ], dim=1)  # [B, 8]
		kl_total = kl_pig + kl_cw + kl_rest + kl_str

		# ---- Band prior loss (same 4-term logic as V5_CwSplit) ----
		prior_loss: torch.Tensor | None = None
		if return_band_prior_loss:
			vis  = slice(0,            self.VIS_END)
			nir  = slice(self.VIS_END, self.NIR_END)
			swir = slice(self.NIR_END, self.N_TOKENS)

			def _frac(aw: torch.Tensor, sl: slice) -> torch.Tensor:
				a = aw.squeeze(1) if aw.dim() == 3 else aw
				return a[:, sl].sum(dim=-1).mean()

			def _frac_mask(aw: torch.Tensor) -> torch.Tensor:
				a = aw.squeeze(1) if aw.dim() == 3 else aw
				return (a * self._cw_band_mask.unsqueeze(0)).sum(dim=-1).mean()

			prior_loss = (
				(1.0 - _frac(aw_pig,  vis))       # pig  → VIS
				+ (1.0 - _frac(aw_str,  nir))      # str  → NIR
				+ (1.0 - _frac_mask(aw_cw))        # cw   → water windows
				+ (1.0 - _frac(aw_comp, swir))      # comp → SWIR (Prot+CBC)
			)

		# ---- Return paths ----
		if return_aux:
			aux = {
				"traits": mu,
				"mu": mu, "logvar": logvar, "kl_loss": kl_total,
				"h_pig": h_pig,  "h_comp": h_comp, "h_str": h_str,
				"h_res": h_res,  "h_cw":   h_cw,
				"attn_pig":  aw_pig,  "attn_comp": aw_comp,
				"attn_str":  aw_str,  "attn_res":  aw_res,
				"attn_cw":   aw_cw,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
				"gate_pig": g_pig.item(), "gate_comp": g_comp.item(),
				"gate_str": g_str.item(), "gate_cw":   g_cw.item(),
			}
			if return_band_prior_loss:
				return aux, prior_loss
			return aux
		if return_band_prior_loss:
			if return_kl:
				return mu, logvar, kl_total, prior_loss
			return mu, prior_loss
		if return_kl:
			return mu, logvar, kl_total
		return mu



# ---------------------------------------------------------------------------
# V6 + VAE
# ---------------------------------------------------------------------------

class StructuredEncoderV6_VAE(StructuredEncoderV6_CarSplit):
	"""V6_CarSplit with VAE heads replacing all deterministic RegressionHeads.

	Every trait group (pig[Cab+Anth+Brown] / car / cw / comp / str) gets a
	``VAEHead`` that outputs ``(mu, logvar, kl)`` instead of a plain tensor.

	``forward()`` returns ``mu [B, 8]`` by default for drop-in compatibility.
	Pass ``return_kl=True`` during training to obtain logvar and kl_total.
	``return_band_prior_loss=True`` adds the 5-term V6 band prior (includes
	car→450–520 nm).

	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [B, 8]
	"""

	def __init__(self, **kwargs):
		super().__init__(**kwargs)
		d_model      = kwargs.get('d_model', 128)
		head_dropout = kwargs.get('head_dropout', 0.1)

		# Replace all RegressionHeads with VAEHeads
		self.head_pig  = VAEHead(d_model * 2, 3, dropout=head_dropout)  # Cab, Anth, Brown
		self.head_car  = VAEHead(d_model * 2, 1, dropout=head_dropout)  # Car
		self.head_cw   = VAEHead(d_model * 2, 1, dropout=head_dropout)  # Cw
		self.head_comp = VAEHead(d_model * 2, 2, dropout=head_dropout)  # Prot, CBC
		self.head_str  = VAEHead(d_model * 2, 1, dropout=head_dropout)  # N

	def forward(
		self,
		x: torch.Tensor,
		return_kl: bool = False,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
	):
		B = x.size(0)
		pad_mask = (x.squeeze(1) < 0)
		x_clean  = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

		tokens        = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)
		tokens_normed = self.motif_ctx(x_clean, tokens_normed, pad_mask=pad_mask)
		tokens_sa     = self.spec_sa(tokens_normed, src_key_padding_mask=pad_mask)

		q_pig  = self.q_pig .expand(B, -1, -1)
		q_comp = self.q_comp.expand(B, -1, -1)
		q_str  = self.q_str .expand(B, -1, -1)
		q_res  = self.q_res .expand(B, -1, -1)
		q_cw   = self.q_cw  .expand(B, -1, -1)
		q_car  = self.q_car .expand(B, -1, -1)

		h_pig,  aw_pig  = self.attn_pig (q_pig,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_comp, aw_comp = self.attn_comp(q_comp, tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_str,  aw_str  = self.attn_str (q_str,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_res,  aw_res  = self.attn_res (q_res,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_cw,   aw_cw   = self.attn_cw  (q_cw,   tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_car,  aw_car  = self.attn_car (q_car,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)

		h_pig  = self.latent_norm_pig (h_pig .squeeze(1))
		h_comp = self.latent_norm_comp(h_comp.squeeze(1))
		h_str  = self.latent_norm_str (h_str .squeeze(1))
		h_res  = self.latent_norm_res (h_res .squeeze(1))
		h_cw   = self.latent_norm_cw  (h_cw  .squeeze(1))
		h_car  = self.latent_norm_car (h_car .squeeze(1))

		g_pig  = self.gate_pig .sigmoid()
		g_comp = self.gate_comp.sigmoid()
		g_str  = self.gate_str .sigmoid()
		g_cw   = self.gate_cw  .sigmoid()
		g_car  = self.gate_car .sigmoid()

		# VAE heads → (mu, logvar, kl) per group
		mu_pig3, lv_pig3, kl_pig  = self.head_pig (torch.cat([h_pig,  g_pig  * h_res], dim=1))
		mu_car,  lv_car,  kl_car  = self.head_car (torch.cat([h_car,  g_car  * h_res], dim=1))
		mu_cw,   lv_cw,   kl_cw   = self.head_cw  (torch.cat([h_cw,   g_cw   * h_res], dim=1))
		mu_rest, lv_rest, kl_rest = self.head_comp(torch.cat([h_comp, g_comp * h_res], dim=1))
		mu_str,  lv_str,  kl_str  = self.head_str (torch.cat([h_str,  g_str  * h_res], dim=1))

		# Assemble output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC]
		mu     = torch.cat([mu_str, mu_pig3[:, 0:1], mu_car, mu_pig3[:, 1:3], mu_cw, mu_rest], dim=1)
		logvar = torch.cat([lv_str, lv_pig3[:, 0:1], lv_car, lv_pig3[:, 1:3], lv_cw, lv_rest], dim=1)
		kl_total = kl_pig + kl_car + kl_cw + kl_rest + kl_str

		prior_loss: torch.Tensor | None = None
		if return_band_prior_loss:
			vis  = slice(0,            self.VIS_END)
			nir  = slice(self.VIS_END, self.NIR_END)
			swir = slice(self.NIR_END, self.N_TOKENS)

			def _frac(aw: torch.Tensor, sl: slice) -> torch.Tensor:
				a = aw.squeeze(1) if aw.dim() == 3 else aw
				return a[:, sl].sum(dim=-1).mean()

			def _frac_mask(aw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
				a = aw.squeeze(1) if aw.dim() == 3 else aw
				return (a * mask.unsqueeze(0)).sum(dim=-1).mean()

			prior_loss = (
				(1.0 - _frac(aw_pig,  vis))                            # pig  → VIS
				+ (1.0 - _frac_mask(aw_car, self._car_band_mask))      # car  → 450–520 nm
				+ (1.0 - _frac(aw_str,  nir))                          # str  → NIR
				+ (1.0 - _frac_mask(aw_cw, self._cw_band_mask))        # cw   → water windows
				+ (1.0 - _frac(aw_comp, swir))                         # comp → SWIR
			)

		if return_aux:
			aux = {
				"traits": mu,
				"mu": mu, "logvar": logvar, "kl_loss": kl_total,
				"h_pig": h_pig,  "h_comp": h_comp, "h_str": h_str,
				"h_res": h_res,  "h_cw":   h_cw,   "h_car": h_car,
				"attn_pig":  aw_pig,  "attn_comp": aw_comp,
				"attn_str":  aw_str,  "attn_res":  aw_res,
				"attn_cw":   aw_cw,   "attn_car":  aw_car,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
				"gate_pig": g_pig.item(), "gate_comp": g_comp.item(),
				"gate_str": g_str.item(), "gate_cw":   g_cw.item(), "gate_car": g_car.item(),
			}
			if return_band_prior_loss:
				return aux, prior_loss
			return aux
		if return_band_prior_loss:
			if return_kl:
				return mu, logvar, kl_total, prior_loss
			return mu, prior_loss
		if return_kl:
			return mu, logvar, kl_total
		return mu


# ---------------------------------------------------------------------------
# V9 — VAE on V5_CwSplit stable baseline (with r_residual support)
# ---------------------------------------------------------------------------

class StructuredEncoderV9_VAE(StructuredEncoderV5_CwSplit):
	"""V9: V5_CwSplit + VAE uncertainty heads + r_residual support.

	Identical architecture to StructuredEncoderV5_VAE except:
	  - forward() accepts ``r_residual`` to feed Stage-2 residual signal into
	    motif_ctx (essential for the dual-optimizer physics path).
	  - No Car-ranking split (lambda_car_rank = 0 in training).

	Training:  forward(x, return_kl=True)  → (mu, logvar, kl_total)
	Inference: forward(x)                  → mu [B, 8]   (drop-in compatible)

	Decoder always receives mu, not sampled traits.
	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] → [B, 8]
	"""

	def __init__(self, **kwargs):
		super().__init__(**kwargs)
		d_model      = kwargs.get('d_model', 128)
		head_dropout = kwargs.get('head_dropout', 0.1)

		# Replace all RegressionHeads with VAEHeads (same group dims as V5_CwSplit)
		self.head_pig  = VAEHead(d_model * 2, 4, dropout=head_dropout)  # Cab, Car, Anth, Brown
		self.head_cw   = VAEHead(d_model * 2, 1, dropout=head_dropout)  # Cw
		self.head_comp = VAEHead(d_model * 2, 2, dropout=head_dropout)  # Prot, CBC
		self.head_str  = VAEHead(d_model * 2, 1, dropout=head_dropout)  # N

	def forward(
		self,
		x: torch.Tensor,
		return_kl: bool = False,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
		r_residual: torch.Tensor | None = None,
	):
		"""
		Args:
			x                     : [B, 1, 2001]
			return_kl             : also return logvar [B,8] and scalar kl_total
			return_aux            : return diagnostic dict
			return_band_prior_loss: also return scalar band_prior_loss (4-term V5)
			r_residual            : [B, 1, 2001] optional residual spectrum for
			                        Stage-2 motif context; None → not used

		Returns (depending on flags):
			default                    → mu [B, 8]
			return_kl=True             → (mu, logvar, kl_total)
			return_band_prior_loss=True→ (mu, band_prior_loss)
			both True                  → (mu, logvar, kl_total, band_prior_loss)
			return_aux=True            → dict with 'traits'/'mu'/'logvar'/'kl_loss'/…
		"""
		B = x.size(0)
		pad_mask = (x.squeeze(1) < 0)
		x_clean  = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

		# ---- Token encoding ----
		tokens        = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)
		_motif_result = self.motif_ctx(
			x_clean, tokens_normed, pad_mask=pad_mask,
			r_residual=r_residual, return_motif_aux=return_aux,
		)
		if return_aux:
			tokens_normed, _motif_aux = _motif_result
		else:
			tokens_normed = _motif_result
		if (
			self.training
			and torch.is_grad_enabled()
			and bool(getattr(self, "gradient_checkpointing", False))
		):
			tokens_sa = checkpoint(
				lambda value: self.spec_sa(
					value, src_key_padding_mask=pad_mask
				),
				tokens_normed,
				use_reentrant=False,
			)
		else:
			tokens_sa = self.spec_sa(
				tokens_normed, src_key_padding_mask=pad_mask
			)

		# ---- Group cross-attentions ----
		q_pig  = self.q_pig .expand(B, -1, -1)
		q_comp = self.q_comp.expand(B, -1, -1)
		q_str  = self.q_str .expand(B, -1, -1)
		q_res  = self.q_res .expand(B, -1, -1)
		q_cw   = self.q_cw  .expand(B, -1, -1)

		h_pig,  aw_pig  = self.attn_pig (q_pig,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_comp, aw_comp = self.attn_comp(q_comp, tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_str,  aw_str  = self.attn_str (q_str,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_res,  aw_res  = self.attn_res (q_res,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_cw,   aw_cw   = self.attn_cw  (q_cw,   tokens_sa, tokens_sa, key_padding_mask=pad_mask)

		h_pig  = self.latent_norm_pig (h_pig .squeeze(1))
		h_comp = self.latent_norm_comp(h_comp.squeeze(1))
		h_str  = self.latent_norm_str (h_str .squeeze(1))
		h_res  = self.latent_norm_res (h_res .squeeze(1))
		h_cw   = self.latent_norm_cw  (h_cw  .squeeze(1))

		g_pig  = self.gate_pig .sigmoid()
		g_comp = self.gate_comp.sigmoid()
		g_str  = self.gate_str .sigmoid()
		g_cw   = self.gate_cw  .sigmoid()

		# ---- VAE heads → (mu, logvar, kl) per group ----
		mu_pig,  lv_pig,  kl_pig  = self.head_pig (torch.cat([h_pig,  g_pig  * h_res], dim=1))
		mu_cw,   lv_cw,   kl_cw   = self.head_cw  (torch.cat([h_cw,   g_cw   * h_res], dim=1))
		mu_rest, lv_rest, kl_rest = self.head_comp(torch.cat([h_comp, g_comp * h_res], dim=1))
		mu_str,  lv_str,  kl_str  = self.head_str (torch.cat([h_str,  g_str  * h_res], dim=1))

		# Assemble in output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC]
		mu     = torch.cat([mu_str,  mu_pig,  mu_cw,   mu_rest], dim=1)  # [B, 8]
		logvar = torch.cat([lv_str,  lv_pig,  lv_cw,   lv_rest], dim=1)  # [B, 8]
		kl_total = kl_pig + kl_cw + kl_rest + kl_str

		# ---- Band prior loss (same 4-term logic as V5_CwSplit) ----
		prior_loss: torch.Tensor | None = None
		if return_band_prior_loss:
			vis  = slice(0,            self.VIS_END)
			nir  = slice(self.VIS_END, self.NIR_END)
			swir = slice(self.NIR_END, self.N_TOKENS)

			def _frac(aw: torch.Tensor, sl: slice) -> torch.Tensor:
				a = aw.squeeze(1) if aw.dim() == 3 else aw
				return a[:, sl].sum(dim=-1).mean()

			def _frac_mask(aw: torch.Tensor) -> torch.Tensor:
				a = aw.squeeze(1) if aw.dim() == 3 else aw
				return (a * self._cw_band_mask.unsqueeze(0)).sum(dim=-1).mean()

			prior_loss = (
				(1.0 - _frac(aw_pig,  vis))       # pig  → VIS
				+ (1.0 - _frac(aw_str,  nir))     # str  → NIR
				+ (1.0 - _frac_mask(aw_cw))       # cw   → water windows
				+ (1.0 - _frac(aw_comp, swir))    # comp → SWIR (Prot+CBC)
			)

		# ---- Return paths ----
		if return_aux:
			aux = {
				"traits": mu,
				"mu": mu, "logvar": logvar, "kl_loss": kl_total,
				"h_pig": h_pig,  "h_comp": h_comp, "h_str": h_str,
				"h_res": h_res,  "h_cw":   h_cw,
				"attn_pig":  aw_pig,  "attn_comp": aw_comp,
				"attn_str":  aw_str,  "attn_res":  aw_res,
				"attn_cw":   aw_cw,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
				"gate_pig": g_pig.item(), "gate_comp": g_comp.item(),
				"gate_str": g_str.item(), "gate_cw":   g_cw.item(),
				"motif_window_mass": _motif_aux["motif_window_mass"],  # [B, M, W]
				"motif_window_prob": _motif_aux["motif_window_prob"],  # [B, M, W]
				"motif_profile":     _motif_aux["motif_profile"],      # [B, M, 2001]
				"group_states":      _motif_aux["group_states"],       # [B, n_groups, D]
			}
			if return_band_prior_loss:
				return aux, prior_loss
			return aux
		if return_band_prior_loss:
			if return_kl:
				return mu, logvar, kl_total, prior_loss
			return mu, prior_loss
		if return_kl:
			return mu, logvar, kl_total
		return mu


# ---------------------------------------------------------------------------
# V10 - V9 + SMC domain reliability branch + optional Cw variance gate
# ---------------------------------------------------------------------------

class StructuredEncoderV10_VAE(StructuredEncoderV9_VAE):
	"""V10: conservative SMC reliability extension of V9.

	V10 keeps the V9 trait mean and VAE LogVar paths intact:

	  - SMC never corrects ``mu``.
	  - VAE ``logvar`` remains the primary trait uncertainty baseline.
	  - SMC relation anomaly is exposed as a separate domain reliability signal.
	  - Only Cw can receive an optional domain-aware variance supplement.

	The Cw supplement is disabled by default.  To enable it, attach a train-domain
	relation reference with :meth:`set_smc_reference`, set gate thresholds, and
	construct with ``enable_cw_gate=True`` or call :meth:`configure_cw_gate`.

	Output order remains [N, Cab, Car, Anth, Brown, Cw, Prot, CBC].
	"""

	_WINDOW_BAND_RANGES = (
		(0,    150),   # W0: VIS blue/green
		(150,  350),   # W1: VIS red-edge
		(350,  900),   # W2: NIR plateau
		(1000, 1101),  # W3: water 1450
		(1450, 1551),  # W4: water 1940
		(1650, 1780),  # W5: protein SWIR
		(1780, 1900),  # W6: cellulose SWIR
		(1900, 2001),  # W7: late SWIR
	)
	_BRANCH_WINDOWS = {
		"str":  (2,),       # N
		"pig":  (0, 1),     # Cab / Car / Anth
		"cw":   (3, 4),     # water windows
		"comp": (5,),       # Prot-oriented comp reliability
		"cbc":  (6, 7),
	}
	_CW_INDEX = 5

	def __init__(self, **kwargs):
		self.smc_eps = float(kwargs.pop("smc_eps", 1e-4))
		self.enable_cw_gate = bool(kwargs.pop("enable_cw_gate", False))
		self.smc_gate_mode = str(kwargs.pop("smc_gate_mode", "hard"))
		self.smc_gate_sharpness = float(kwargs.pop("smc_gate_sharpness", 10.0))
		self.smc_detach_scores = bool(kwargs.pop("smc_detach_scores", True))
		_cw_delta = float(kwargs.pop("cw_gate_delta", 0.0))
		_domain_thr = kwargs.pop("domain_gate_threshold", None)
		_cw_thr = kwargs.pop("cw_gate_threshold", None)

		super().__init__(**kwargs)

		self.register_buffer("smc_R_ref", None)
		self.register_buffer("smc_R_std", None)
		self.register_buffer(
			"cw_gate_delta",
			torch.tensor(float(_cw_delta), dtype=torch.float32),
		)
		self.register_buffer(
			"domain_gate_threshold",
			torch.tensor(float(_domain_thr), dtype=torch.float32)
			if _domain_thr is not None else None,
		)
		self.register_buffer(
			"cw_gate_threshold",
			torch.tensor(float(_cw_thr), dtype=torch.float32)
			if _cw_thr is not None else None,
		)

	def set_smc_reference(
		self,
		R_ref: torch.Tensor,
		R_std: torch.Tensor,
		domain_gate_threshold: float | None = None,
		cw_gate_threshold: float | None = None,
		cw_gate_delta: float | None = None,
	):
		"""Attach train-domain SMC relation statistics used by V10 scores.

		``R_ref`` and ``R_std`` should match the Cell 54 relation reference:
		mean/std of pairwise cosine relation matrices computed from train-domain
		``group_states``.  Thresholds are optional so the same reference can be
		used for diagnostics without enabling the Cw gate.
		"""
		self.smc_R_ref = R_ref.detach().float()
		self.smc_R_std = R_std.detach().float()
		if domain_gate_threshold is not None:
			self.domain_gate_threshold = torch.tensor(
				float(domain_gate_threshold), dtype=torch.float32,
				device=self.smc_R_ref.device,
			)
		if cw_gate_threshold is not None:
			self.cw_gate_threshold = torch.tensor(
				float(cw_gate_threshold), dtype=torch.float32,
				device=self.smc_R_ref.device,
			)
		if cw_gate_delta is not None:
			self.cw_gate_delta = torch.tensor(
				float(cw_gate_delta), dtype=torch.float32,
				device=self.smc_R_ref.device,
			)
		return self

	def configure_cw_gate(
		self,
		enable: bool = True,
		domain_gate_threshold: float | None = None,
		cw_gate_threshold: float | None = None,
		cw_gate_delta: float | None = None,
		mode: str | None = None,
	):
		"""Configure the optional domain-aware Cw variance supplement."""
		self.enable_cw_gate = bool(enable)
		if domain_gate_threshold is not None:
			device = self.cw_gate_delta.device
			self.domain_gate_threshold = torch.tensor(
				float(domain_gate_threshold), dtype=torch.float32, device=device,
			)
		if cw_gate_threshold is not None:
			device = self.cw_gate_delta.device
			self.cw_gate_threshold = torch.tensor(
				float(cw_gate_threshold), dtype=torch.float32, device=device,
			)
		if cw_gate_delta is not None:
			device = self.cw_gate_delta.device
			self.cw_gate_delta = torch.tensor(
				float(cw_gate_delta), dtype=torch.float32, device=device,
			)
		if mode is not None:
			self.smc_gate_mode = str(mode)
		return self

	@staticmethod
	def _cosine_relation_matrix(group_states: torch.Tensor) -> torch.Tensor:
		"""[B, K, D] -> [B, K, K] pairwise cosine similarity."""
		g_norm = F.normalize(group_states, dim=-1, p=2)
		return torch.bmm(g_norm, g_norm.transpose(1, 2))

	def _group_window_mask(
		self,
		n_groups: int,
		window_ids: tuple[int, ...],
		device: torch.device,
	) -> torch.Tensor:
		mask = torch.zeros(n_groups, dtype=torch.bool, device=device)
		if not window_ids:
			return mask
		for g in range(n_groups):
			g_s = g * self.N_TOKENS // n_groups
			g_e = (g + 1) * self.N_TOKENS // n_groups
			for w in window_ids:
				w_s, w_e = self._WINDOW_BAND_RANGES[w]
				if g_s < w_e and g_e > w_s:
					mask[g] = True
					break
		return mask

	def _edge_mask_for_branch(
		self,
		branch: str,
		n_groups: int,
		device: torch.device,
	) -> torch.Tensor:
		gm = self._group_window_mask(
			n_groups, self._BRANCH_WINDOWS.get(branch, ()), device,
		)
		return gm.unsqueeze(1) & gm.unsqueeze(0)

	def _compute_smc_scores(self, group_states: torch.Tensor) -> dict[str, torch.Tensor]:
		"""Compute V10 SMC reliability scores from motif group states.

		If no train-domain relation reference has been attached, scores are zeros
		and ``has_reference`` is False.  This keeps V10 forward-compatible before
		reference calibration and prevents accidental test leakage.
		"""
		if self.smc_detach_scores:
			group_states = group_states.detach()

		B, K, _ = group_states.shape
		device = group_states.device
		if self.smc_R_ref is None or self.smc_R_std is None:
			zeros = group_states.new_zeros(B)
			return {
				"global": zeros,
				"cw": zeros,
				"comp": zeros,
				"pig": zeros,
				"str": zeros,
				"cbc": zeros,
				"has_reference": False,
			}

		R_ref = self.smc_R_ref.to(device=device, dtype=group_states.dtype)
		R_std = self.smc_R_std.to(device=device, dtype=group_states.dtype)
		if R_ref.shape[-2:] != (K, K) or R_std.shape[-2:] != (K, K):
			raise ValueError(
				f"SMC reference shape {tuple(R_ref.shape)} / {tuple(R_std.shape)} "
				f"does not match group_states K={K}."
			)

		R_s = self._cosine_relation_matrix(group_states)
		E = (R_s - R_ref.unsqueeze(0)).abs() / (
			R_std.unsqueeze(0).clamp_min(self.smc_eps)
		)
		tri = torch.triu(torch.ones(K, K, dtype=torch.bool, device=device), diagonal=1)
		denom = tri.sum().clamp_min(1).to(dtype=E.dtype)
		scores: dict[str, torch.Tensor | bool] = {
			"global": (E * tri.unsqueeze(0).to(dtype=E.dtype)).sum((-1, -2)) / denom,
			"has_reference": True,
		}

		for branch in ("cw", "comp", "pig", "str", "cbc"):
			em = self._edge_mask_for_branch(branch, K, device)
			n_edges = em.sum()
			if n_edges == 0:
				scores[branch] = group_states.new_zeros(B)
			else:
				scores[branch] = (
					E * em.unsqueeze(0).to(dtype=E.dtype)
				).sum((-1, -2)) / n_edges.to(dtype=E.dtype)
		return scores

	def _gate_from_score(
		self,
		score: torch.Tensor,
		threshold: torch.Tensor | None,
	) -> torch.Tensor:
		if threshold is None:
			return torch.zeros_like(score)
		thr = threshold.to(device=score.device, dtype=score.dtype)
		if self.smc_gate_mode == "soft":
			return torch.sigmoid(self.smc_gate_sharpness * (score - thr))
		return (score > thr).to(dtype=score.dtype)

	def _apply_cw_gate(
		self,
		logvar: torch.Tensor,
		smc_scores: dict[str, torch.Tensor],
	) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		domain_score = smc_scores["global"]
		cw_score = smc_scores["cw"]
		domain_gate = self._gate_from_score(domain_score, self.domain_gate_threshold)
		cw_gate = self._gate_from_score(cw_score, self.cw_gate_threshold)
		joint_gate = domain_gate * cw_gate

		final_logvar = logvar
		if self.enable_cw_gate and bool(smc_scores.get("has_reference", False)):
			delta = self.cw_gate_delta.to(device=logvar.device, dtype=logvar.dtype)
			if torch.isfinite(delta) and float(delta.detach().cpu()) != 0.0:
				final_logvar = logvar.clone()
				final_logvar[:, self._CW_INDEX] = (
					final_logvar[:, self._CW_INDEX] + delta * joint_gate
				)
		return final_logvar, domain_gate, cw_gate, joint_gate

	def forward(
		self,
		x: torch.Tensor,
		return_kl: bool = False,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
		r_residual: torch.Tensor | None = None,
	):
		base = super().forward(
			x,
			return_kl=False,
			return_aux=True,
			return_band_prior_loss=return_band_prior_loss,
			r_residual=r_residual,
		)
		if return_band_prior_loss:
			aux, prior_loss = base
		else:
			aux = base
			prior_loss = None

		mu = aux["mu"]
		logvar = aux["logvar"]
		kl_total = aux["kl_loss"]
		smc_scores = self._compute_smc_scores(aux["group_states"])
		final_logvar, domain_gate, cw_gate, joint_gate = self._apply_cw_gate(
			logvar, smc_scores,
		)

		if return_aux:
			aux = dict(aux)
			aux.update({
				"logvar_base": logvar,
				"final_logvar": final_logvar,
				"smc_scores": smc_scores,
				"domain_score": smc_scores["global"],
				"domain_gate": domain_gate,
				"cw_gate": cw_gate,
				"cw_joint_gate": joint_gate,
				"cw_gate_delta": self.cw_gate_delta.to(
					device=logvar.device, dtype=logvar.dtype,
				),
				"cw_gate_enabled": self.enable_cw_gate,
			})
			if return_band_prior_loss:
				return aux, prior_loss
			return aux

		if return_band_prior_loss:
			if return_kl:
				return mu, final_logvar, kl_total, prior_loss
			return mu, prior_loss
		if return_kl:
			return mu, final_logvar, kl_total
		return mu


# ---------------------------------------------------------------------------
# V11 — Trait-Conditional SMC branch (Stage A: channel identifiability)
# ---------------------------------------------------------------------------

# Mapping: encoder trait_k (0-7, Brown=4 excluded) → C7 channel index
# Channel order: [N=0, Cab=1, Car=2, Anth=3, Cw=4, Prot=5, CBC=6]
_TRAIT_K_TO_C7: dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 6: 5, 7: 6}
_C7_TO_TRAIT_K: dict[int, int] = {v: k for k, v in _TRAIT_K_TO_C7.items()}

# C7 channel groups (mirrors encoder head groups)
_C7_GROUPS: dict[str, list[int]] = {
	"str":  [0],        # N
	"pig":  [1, 2, 3],  # Cab, Car, Anth
	"cw":   [4],        # Cw
	"comp": [5, 6],     # Prot, CBC
}
_TRAIT_K_TO_GROUP: dict[int, str] = {
	0: "str", 1: "pig", 2: "pig", 3: "pig", 5: "cw", 6: "comp", 7: "comp",
}


class TraitSMCBranch(nn.Module):
	"""Group-structured trait-channel projectors for V11 Trait-Conditional SMC.

	Takes ``group_states [B, K, D]`` from SpecMotifContext and projects to
	C=7 trait-aligned node states ``Z [B, K, 7]``.

	Channel order: [N, Cab, Car, Anth, Cw, Prot, CBC]
	(Brown excluded; corresponds to encoder output indices [0,1,2,3,5,6,7])

	Projector groups mirror the encoder head groups:
	  str_proj   Linear(D, 1) → N
	  pig_proj   Linear(D, 3) → Cab, Car, Anth
	  cw_proj    Linear(D, 1) → Cw
	  comp_proj  Linear(D, 2) → Prot, CBC

	Near-zero weight init prevents interference with the mu path at the start
	of Stage A training.
	"""

	TRAIT_K_TO_C7  = _TRAIT_K_TO_C7
	C7_TO_TRAIT_K  = _C7_TO_TRAIT_K
	C7_GROUPS      = _C7_GROUPS
	TRAIT_K_TO_GROUP = _TRAIT_K_TO_GROUP
	N_CHANNELS: int = 7

	def __init__(self, d_model: int = 128):
		super().__init__()
		self.str_proj  = nn.Linear(d_model, 1)   # N
		self.pig_proj  = nn.Linear(d_model, 3)   # Cab, Car, Anth
		self.cw_proj   = nn.Linear(d_model, 1)   # Cw
		self.comp_proj = nn.Linear(d_model, 2)   # Prot, CBC
		# Keep trait channels independent for Stage A identifiability.
		# Cross-channel LayerNorm couples outputs and can create correlated
		# off-target responses in the 7x7 confusion diagnostic.
		self.out_norm  = nn.Identity()
		# Near-zero init: stage A starts from a V9/V10 checkpoint; the SMC branch
		# should not perturb the already-trained mu path at initialisation.
		for proj in (self.str_proj, self.pig_proj, self.cw_proj, self.comp_proj):
			nn.init.normal_(proj.weight, std=0.01)
			nn.init.zeros_(proj.bias)

	def forward(self, group_states: torch.Tensor) -> torch.Tensor:
		"""
		Args:
			group_states: [B, K, D]
		Returns:
			Z: [B, K, 7]  channel order [N, Cab, Car, Anth, Cw, Prot, CBC]
		"""
		z_str  = self.str_proj(group_states)    # [B, K, 1]
		z_pig  = self.pig_proj(group_states)    # [B, K, 3]
		z_cw   = self.cw_proj(group_states)     # [B, K, 1]
		z_comp = self.comp_proj(group_states)   # [B, K, 2]
		Z = torch.cat([z_str, z_pig, z_cw, z_comp], dim=-1)  # [B, K, 7]
		return self.out_norm(Z)


class DeltaTraitHead(nn.Module):
	"""Predicts signed delta_traits [B, 7] from delta_Z = Z_pert - Z_base [B, K, 7].

	Global average pool over K groups → 2-layer MLP → tanh output.
	Channel order: [N, Cab, Car, Anth, Cw, Prot, CBC] (no Brown).
	"""

	def __init__(self, n_groups: int = 80, n_channels: int = 7, d_hidden: int = 32):
		super().__init__()
		self.mlp = nn.Sequential(
			nn.Linear(n_channels, d_hidden),
			nn.GELU(),
			nn.Linear(d_hidden, n_channels),
			nn.Tanh(),  # signed output in (-1, 1)
		)
		for layer in self.mlp:
			if isinstance(layer, nn.Linear):
				nn.init.normal_(layer.weight, std=0.01)
				nn.init.zeros_(layer.bias)

	def forward(self, delta_Z: torch.Tensor) -> torch.Tensor:
		"""
		Args:
			delta_Z: [B, K, 7]
		Returns:
			delta_traits_hat: [B, 7]  signed in (-1, 1)
		"""
		pooled = delta_Z.mean(dim=1)   # [B, 7] — global avg over K groups
		return self.mlp(pooled)


class WindowedDeltaTraitHead(nn.Module):
	"""Fixed-window readout for signed delta_traits from ``delta_Z [B,K,7]``.

	V11 averages over all K spectral groups before the MLP.  This V12a head
	keeps a small amount of K-structure by giving each C7 channel a fixed
	physics-window mask and reading out global / on-window / off-window response
	statistics.  The gate is readout-only: ``delta_Z`` is not zeroed.
	"""

	_WINDOW_BAND_RANGES = (
		(0,    150),   # W0: VIS blue/green
		(150,  350),   # W1: VIS red-edge
		(350,  900),   # W2: NIR plateau
		(1000, 1101),  # W3: water 1450
		(1450, 1551),  # W4: water 1940
		(1650, 1780),  # W5: protein SWIR
		(1780, 1900),  # W6: cellulose SWIR
		(1900, 2001),  # W7: late SWIR
	)
	_C7_WINDOWS = {
		0: (2,),       # N
		1: (0, 1),     # Cab
		2: (0, 1),     # Car
		3: (0, 1),     # Anth
		4: (3, 4),     # Cw
		5: (5,),       # Prot
		6: (6, 7),     # CBC
	}

	def __init__(self, n_groups: int = 80, n_channels: int = 7, d_hidden: int = 32):
		super().__init__()
		if n_channels != 7:
			raise ValueError("WindowedDeltaTraitHead currently expects n_channels=7.")
		self.n_groups = int(n_groups)
		self.n_channels = int(n_channels)
		self.n_features = 6
		mask = self._build_window_mask(self.n_groups, self.n_channels)
		self.register_buffer("window_mask", mask)
		self.register_buffer("off_window_mask", 1.0 - mask)
		self.readout = nn.Sequential(
			nn.Linear(self.n_features, d_hidden),
			nn.GELU(),
			nn.Linear(d_hidden, 1),
			nn.Tanh(),
		)
		for layer in self.readout:
			if isinstance(layer, nn.Linear):
				nn.init.normal_(layer.weight, std=0.01)
				nn.init.zeros_(layer.bias)

	@classmethod
	def _build_window_mask(cls, n_groups: int, n_channels: int) -> torch.Tensor:
		mask = torch.zeros(n_channels, n_groups, dtype=torch.float32)
		for c in range(n_channels):
			window_ids = cls._C7_WINDOWS.get(c, ())
			if not window_ids:
				mask[c, :] = 1.0
				continue
			for g in range(n_groups):
				g_s = g * 2001 // n_groups
				g_e = (g + 1) * 2001 // n_groups
				for w in window_ids:
					w_s, w_e = cls._WINDOW_BAND_RANGES[w]
					if g_s < w_e and g_e > w_s:
						mask[c, g] = 1.0
						break
			if mask[c].sum() == 0:
				mask[c, :] = 1.0
		return mask

	def forward(self, delta_Z: torch.Tensor) -> torch.Tensor:
		"""
		Args:
			delta_Z: [B, K, 7]
		Returns:
			delta_traits_hat: [B, 7]  signed in (-1, 1)
		"""
		z = delta_Z.transpose(1, 2)  # [B, 7, K]
		mask = self.window_mask.to(device=z.device, dtype=z.dtype).unsqueeze(0)
		off_mask = self.off_window_mask.to(device=z.device, dtype=z.dtype).unsqueeze(0)
		on_den = mask.sum(dim=-1).clamp_min(1.0)
		off_den = off_mask.sum(dim=-1).clamp_min(1.0)

		global_mean = z.mean(dim=-1)
		global_abs = z.abs().mean(dim=-1)
		on_mean = (z * mask).sum(dim=-1) / on_den
		on_abs = (z.abs() * mask).sum(dim=-1) / on_den
		off_mean = (z * off_mask).sum(dim=-1) / off_den
		off_abs = (z.abs() * off_mask).sum(dim=-1) / off_den

		features = torch.stack(
			[global_mean, global_abs, on_mean, on_abs, off_mean, off_abs],
			dim=-1,
		)
		return self.readout(features).squeeze(-1)


class BandEvidenceDeltaHead(nn.Module):
	"""Learnable soft band-evidence readout for ``delta_Z [B,K,7]``.

	V12d replaces fixed summary pooling with a small K-wise evidence extractor:

	``delta_Z [B,K,7] -> band_evidence [B,K,7] -> delta_hat [B,7]``.

	Each channel first passes through a depthwise 1D convolution over K, then a
	pointwise channel mixer.  A static learnable attention vector per channel,
	initialized from physics windows, reads evidence over K.  This keeps the
	readout interpretable without hard-masking off-window responses.
	"""

	_WINDOW_BAND_RANGES = WindowedDeltaTraitHead._WINDOW_BAND_RANGES
	_C7_WINDOWS = WindowedDeltaTraitHead._C7_WINDOWS

	def __init__(
		self,
		n_groups: int = 80,
		n_channels: int = 7,
		d_hidden: int = 32,
		kernel_size: int = 5,
		prior_strength: float = 2.0,
	):
		super().__init__()
		if n_channels != 7:
			raise ValueError("BandEvidenceDeltaHead currently expects n_channels=7.")
		if kernel_size % 2 == 0:
			raise ValueError("kernel_size must be odd for same-length padding.")
		self.n_groups = int(n_groups)
		self.n_channels = int(n_channels)
		self.kernel_size = int(kernel_size)
		self.prior_strength = float(prior_strength)

		window_mask = WindowedDeltaTraitHead._build_window_mask(
			self.n_groups, self.n_channels,
		)
		attn_prior = self._build_attention_prior(window_mask)
		self.register_buffer("window_mask", window_mask)
		self.register_buffer("attention_prior", attn_prior)

		padding = self.kernel_size // 2
		self.depthwise = nn.Conv1d(
			self.n_channels, self.n_channels,
			kernel_size=self.kernel_size, padding=padding,
			groups=self.n_channels,
		)
		self.mix = nn.Sequential(
			nn.Conv1d(self.n_channels, d_hidden, kernel_size=1),
			nn.GELU(),
			nn.Conv1d(d_hidden, self.n_channels, kernel_size=1),
		)
		self.attn_logits = nn.Parameter(torch.log(attn_prior.clamp_min(1e-6)))
		self.last_aux: dict[str, torch.Tensor] | None = None
		self._reset_parameters()

	@staticmethod
	def _build_attention_prior(window_mask: torch.Tensor) -> torch.Tensor:
		# Soft prior: most mass in the expected physical window, but every K
		# remains nonzero so evidence outside the prior is not cut off.
		K = window_mask.shape[1]
		base = torch.full_like(window_mask, 1.0 / max(K, 1))
		on = window_mask / window_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
		return 0.15 * base + 0.85 * on

	def _reset_parameters(self) -> None:
		nn.init.dirac_(self.depthwise.weight)
		nn.init.zeros_(self.depthwise.bias)
		for layer in self.mix:
			if isinstance(layer, nn.Conv1d):
				nn.init.normal_(layer.weight, std=0.01)
				nn.init.zeros_(layer.bias)

	def attention(self) -> torch.Tensor:
		"""Return channel-wise soft attention over K: [7, K]."""
		logits = self.attn_logits
		if self.prior_strength:
			prior = self.attention_prior.to(
				device=logits.device, dtype=logits.dtype,
			).clamp_min(1e-6)
			logits = logits + self.prior_strength * torch.log(prior)
		return torch.softmax(logits, dim=-1)

	def forward(
		self,
		delta_Z: torch.Tensor,
		return_aux: bool = False,
	):
		"""
		Args:
			delta_Z: [B, K, 7]
			return_aux: if True, return ``(delta_hat, aux)``.
		Returns:
			delta_traits_hat: [B, 7] signed in (-1, 1)
		"""
		x = delta_Z.transpose(1, 2)  # [B, 7, K]
		evidence = self.depthwise(x)
		evidence = F.gelu(evidence)
		evidence = self.mix(evidence)  # [B, 7, K]
		attn = self.attention().to(device=evidence.device, dtype=evidence.dtype)
		delta_hat = (evidence * attn.unsqueeze(0)).sum(dim=-1)
		delta_hat = torch.tanh(delta_hat)
		aux = {
			"band_evidence": evidence.transpose(1, 2),  # [B, K, 7]
			"attention": attn,                         # [7, K]
			"window_mask": self.window_mask.to(
				device=evidence.device, dtype=evidence.dtype,
			),
		}
		self.last_aux = aux
		if return_aux:
			return delta_hat, aux
		return delta_hat

	def regularization_losses(self) -> dict[str, torch.Tensor]:
		"""Auxiliary losses for optional Stage A regularization."""
		attn = self.attention()
		prior = self.attention_prior.to(device=attn.device, dtype=attn.dtype)
		prior = prior.clamp_min(1e-6)
		attn_safe = attn.clamp_min(1e-6)
		kl_to_prior = (attn_safe * (attn_safe.log() - prior.log())).sum(dim=-1).mean()
		entropy = -(attn_safe * attn_safe.log()).sum(dim=-1).mean()
		max_entropy = torch.log(attn.new_tensor(float(self.n_groups)))
		entropy_band = (entropy - 0.35 * max_entropy).pow(2)
		return {
			"attn_prior": kl_to_prior,
			"attn_entropy": entropy_band,
		}


class TraitLevelGatedAHead(nn.Module):
	"""Trait-level gated affine-scale head for V13 diagnostics.

	The head consumes V12d band-evidence aux tensors and optional trait-level
	estimates, then predicts a bounded affine scale ``a_hat [B,7]``.  All traits
	can see trait-level / saturation features, while a learned trait-wise gate
	controls how much the level-interaction path can modify the response-only
	base estimate.
	"""

	def __init__(
		self,
		n_groups: int = 80,
		n_channels: int = 7,
		d_hidden: int = 32,
		a_range: float = 1.25,
	):
		super().__init__()
		if n_channels != 7:
			raise ValueError("TraitLevelGatedAHead currently expects n_channels=7.")
		self.n_groups = int(n_groups)
		self.n_channels = int(n_channels)
		self.a_range = float(a_range)
		self.n_base_features = 8
		self.n_level_features = 8
		self.base_mlp = nn.Sequential(
			nn.Linear(self.n_base_features, d_hidden),
			nn.GELU(),
			nn.Linear(d_hidden, 1),
		)
		self.level_mlp = nn.Sequential(
			nn.Linear(self.n_level_features, d_hidden),
			nn.GELU(),
			nn.Linear(d_hidden, 1),
		)
		# Conservative initialization: mostly response-only until calibrated.
		self.gate_logits = nn.Parameter(torch.full((n_channels,), -2.0))
		self._reset_parameters()

	def _reset_parameters(self) -> None:
		for net in (self.base_mlp, self.level_mlp):
			for layer in net:
				if isinstance(layer, nn.Linear):
					nn.init.normal_(layer.weight, std=0.01)
					nn.init.zeros_(layer.bias)

	@staticmethod
	def _trait7_from_any(trait_level: torch.Tensor) -> torch.Tensor:
		if trait_level.shape[-1] == 7:
			return trait_level
		if trait_level.shape[-1] == 8:
			# [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> C7 order
			return trait_level[..., [0, 1, 2, 3, 5, 6, 7]]
		raise ValueError(
			"trait_level/ref_level must have last dimension 7 or 8; "
			f"got {tuple(trait_level.shape)}"
		)

	def _level_features(
		self,
		trait_level: torch.Tensor | None,
		ref_level: torch.Tensor | None,
		B: int,
		C: int,
		device: torch.device,
		dtype: torch.dtype,
	) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		if trait_level is None:
			level = torch.zeros(B, C, device=device, dtype=dtype)
		else:
			level = self._trait7_from_any(trait_level).to(device=device, dtype=dtype)
			if level.ndim == 1:
				level = level.unsqueeze(0).expand(B, C)
			elif level.shape[0] != B:
				level = level.expand(B, C)
		if ref_level is None:
			level_z = level
		else:
			ref = self._trait7_from_any(ref_level).to(device=device, dtype=dtype)
			if ref.ndim == 1:
				ref = ref.unsqueeze(0).expand(B, C)
			elif ref.shape[0] != B:
				ref = ref.expand(B, C)
			level_z = level - ref
		saturation = torch.tanh(level_z.abs())
		return level, level_z, saturation

	def forward(
		self,
		delta_Z: torch.Tensor,
		head_aux: dict[str, torch.Tensor] | None = None,
		trait_level: torch.Tensor | None = None,
		ref_level: torch.Tensor | None = None,
		return_aux: bool = False,
	):
		if delta_Z.ndim != 3 or delta_Z.shape[-1] != self.n_channels:
			raise ValueError(f"delta_Z must be [B,K,7]; got {tuple(delta_Z.shape)}")
		B, _, C = delta_Z.shape
		device, dtype = delta_Z.device, delta_Z.dtype
		z = delta_Z.transpose(1, 2)  # [B,7,K]
		if head_aux is not None and "band_evidence" in head_aux:
			e = head_aux["band_evidence"].transpose(1, 2).to(device=device, dtype=dtype)
		else:
			e = z
		if head_aux is not None and "weighted_signed" in head_aux:
			weighted_signed = head_aux["weighted_signed"].to(device=device, dtype=dtype)
		else:
			weighted_signed = e.mean(dim=-1)
		if head_aux is not None and "weighted_abs" in head_aux:
			weighted_abs = head_aux["weighted_abs"].to(device=device, dtype=dtype)
		else:
			weighted_abs = e.abs().mean(dim=-1)

		z_mean = z.mean(dim=-1)
		z_std = z.std(dim=-1, unbiased=False)
		z_abs = z.abs().mean(dim=-1)
		e_mean = e.mean(dim=-1)
		e_std = e.std(dim=-1, unbiased=False)
		e_abs = e.abs().mean(dim=-1)
		eye = torch.eye(C, device=device, dtype=torch.bool).unsqueeze(0)
		off = weighted_abs.unsqueeze(1).expand(B, C, C).masked_fill(eye, -1.0)
		offmax_abs = off.max(dim=-1).values.clamp_min(0.0)
		margin_abs = weighted_abs - offmax_abs

		base_features = torch.stack(
			[
				z_mean, z_std, z_abs,
				e_mean, e_std, e_abs,
				weighted_signed, margin_abs,
			],
			dim=-1,
		)
		level, level_z, saturation = self._level_features(
			trait_level, ref_level, B, C, device, dtype,
		)
		level_features = torch.stack(
			[
				weighted_abs,
				weighted_signed,
				level,
				level_z,
				saturation,
				weighted_abs * level_z,
				weighted_abs * saturation,
				weighted_signed * level_z,
			],
			dim=-1,
		)
		base_raw = self.base_mlp(base_features).squeeze(-1)
		level_raw = self.level_mlp(level_features).squeeze(-1)
		gate = torch.sigmoid(self.gate_logits).to(device=device, dtype=dtype)
		a_raw = base_raw + gate.unsqueeze(0) * level_raw
		a_hat = 1.0 + self.a_range * torch.tanh(a_raw)
		aux = {
			"base_features": base_features,
			"level_features": level_features,
			"base_raw": base_raw,
			"level_raw": level_raw,
			"gate": gate,
			"a_raw": a_raw,
			"a_hat": a_hat,
			"weighted_abs": weighted_abs,
			"weighted_signed": weighted_signed,
			"offmax_abs": offmax_abs,
			"margin_abs": margin_abs,
			"trait_level": level,
			"trait_level_z": level_z,
			"saturation": saturation,
		}
		if return_aux:
			return a_hat, aux
		return a_hat


class StructuredEncoderV11_TraitSMC(StructuredEncoderV10_VAE):
	"""V11: V10 + Trait-Conditional SMC branch (Stage A channel identifiability).

	Extends V10 with:
	  - :class:`TraitSMCBranch`: projects ``group_states [B,K,D]`` →
	    ``Z [B,K,7]`` using group-structured projectors that mirror the encoder
	    head groups (str / pig / cw / comp).
	  - :class:`DeltaTraitHead`: projects ``delta_Z [B,K,7]`` →
	    ``delta_traits_hat [B,7]``.
	  - :meth:`_get_group_states`: minimal path (input_proj → motif_ctx only)
	    used by Stage A to avoid running spec_sa / trait queries for every
	    counterfactual pair.
	  - :meth:`forward_cfact_pair`: dedicated Stage A training method.

	The ``mu`` / ``logvar`` / ``kl`` paths are completely unchanged.
	The SMC branch does **not** affect trait mean predictions.
	``forward(x)`` is drop-in compatible with V10.

	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] (unchanged).
	"""

	def __init__(self, **kwargs):
		n_groups       = int(kwargs.pop("n_groups",       80))
		d_hidden_delta = int(kwargs.pop("d_hidden_delta", 32))
		super().__init__(**kwargs)
		d_model = kwargs.get("d_model", 128)
		self.trait_smc        = TraitSMCBranch(d_model=d_model)
		self.delta_trait_head = DeltaTraitHead(
			n_groups=n_groups, n_channels=7, d_hidden=d_hidden_delta,
		)

	def _get_group_states(
		self,
		x: torch.Tensor,
		r_residual: torch.Tensor | None = None,
	) -> torch.Tensor:
		"""Minimal encoder path: returns only ``group_states [B, K, D]``.

		Runs ``input_proj → pre_sa_norm → motif_ctx`` only.
		No spec_sa, no trait queries, no heads — much faster than a full
		forward when the caller only needs SMC node states for Stage A.
		Gradient flows back through ``motif_ctx`` so the physics alignment
		can update ``SpecMotifContext`` at the stage A learning rate.
		"""
		pad_mask     = (x.squeeze(1) < 0)
		x_clean      = x.masked_fill(pad_mask.unsqueeze(1), 0.0)
		tokens        = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)
		_, motif_aux  = self.motif_ctx(
			x_clean, tokens_normed,
			pad_mask=pad_mask,
			r_residual=r_residual,
			return_motif_aux=True,
		)
		return motif_aux["group_states"]   # [B, K, D]

	def forward(
		self,
		x: torch.Tensor,
		return_kl: bool = False,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
		r_residual: torch.Tensor | None = None,
	):
		"""V10-compatible forward.

		When ``return_aux=True``, adds ``trait_nodes [B, K, 7]`` to the aux
		dict.  The trait_nodes are computed with ``torch.no_grad()`` so they
		do **not** affect the mu gradient path in normal training.  Use
		:meth:`forward_cfact_pair` to get differentiable trait_nodes for
		Stage A channel-identifiability training.
		"""
		result = super().forward(
			x,
			return_kl=return_kl,
			return_aux=return_aux,
			return_band_prior_loss=return_band_prior_loss,
			r_residual=r_residual,
		)
		if not return_aux:
			return result
		if return_band_prior_loss:
			aux, prior_loss = result
		else:
			aux      = result
			prior_loss = None
		# Compute trait_nodes without backprop (diagnostic / aux only).
		with torch.no_grad():
			Z = self.trait_smc(aux["group_states"].detach())
		aux["trait_nodes"] = Z   # [B, K, 7]
		return (aux, prior_loss) if return_band_prior_loss else aux

	def forward_cfact_pair(
		self,
		x_base: torch.Tensor,
		x_pert: torch.Tensor,
		r_residual_base: torch.Tensor | None = None,
		r_residual_pert: torch.Tensor | None = None,
	) -> torch.Tensor:
		"""Dedicated Stage A training path for channel identifiability.

		Uses the minimal :meth:`_get_group_states` path (motif_ctx only) so
		the cfact gradient does **not** flow through spec_sa / trait heads.

		Gradient path::

			L_cfact → DeltaTraitHead → delta_Z → TraitSMCBranch
			        → group_states → motif_ctx

		mu / logvar / trait heads receive zero gradient from this call.

		Args:
			x_base: [B, 1, 2001] base spectra from PROSPECT-PRO decoder
			x_pert: [B, 1, 2001] perturbed spectra (one trait changed)
			r_residual_base / r_residual_pert: optional residual channel
		Returns:
			delta_traits_hat: [B, 7]  signed prediction in (-1, 1)
		"""
		gs_base  = self._get_group_states(x_base, r_residual_base)  # [B, K, D]
		gs_pert  = self._get_group_states(x_pert, r_residual_pert)   # [B, K, D]
		Z_base   = self.trait_smc(gs_base)                           # [B, K, 7]
		Z_pert   = self.trait_smc(gs_pert)                           # [B, K, 7]
		delta_Z  = Z_pert - Z_base                                   # [B, K, 7]
		return self.delta_trait_head(delta_Z)                        # [B, 7]


class StructuredEncoderV12a_TraitSMC(StructuredEncoderV11_TraitSMC):
	"""V12a: V11 TraitSMC with fixed-window delta readout.

	The encoder, mu/logvar heads, relation-SMC scores, and TraitSMCBranch are
	unchanged from V11.  Only ``delta_trait_head`` is replaced so Stage A no
	longer collapses ``delta_Z [B,K,7]`` with a uniform mean over K.
	"""

	def __init__(self, **kwargs):
		n_groups = int(kwargs.get("n_groups", 80))
		d_hidden_delta = int(kwargs.get("d_hidden_delta", 32))
		super().__init__(**kwargs)
		self.delta_trait_head = WindowedDeltaTraitHead(
			n_groups=n_groups, n_channels=7, d_hidden=d_hidden_delta,
		)


class StructuredEncoderV12d_TraitSMC(StructuredEncoderV11_TraitSMC):
	"""V12d: V11 TraitSMC with learnable soft band-evidence readout.

	This variant keeps the same encoder and TraitSMCBranch as V11, but replaces
	the Stage A delta readout with :class:`BandEvidenceDeltaHead`.
	"""

	def __init__(self, **kwargs):
		n_groups = int(kwargs.get("n_groups", 80))
		d_hidden_delta = int(kwargs.get("d_hidden_delta", 32))
		delta_kernel_size = int(kwargs.pop("delta_kernel_size", 5))
		attn_prior_strength = float(kwargs.pop("attn_prior_strength", 2.0))
		super().__init__(**kwargs)
		self.delta_trait_head = BandEvidenceDeltaHead(
			n_groups=n_groups,
			n_channels=7,
			d_hidden=d_hidden_delta,
			kernel_size=delta_kernel_size,
			prior_strength=attn_prior_strength,
		)


class StructuredEncoderV13_TraitSMC(StructuredEncoderV12d_TraitSMC):
	"""V13: V12d + trait-level gated affine-scale diagnostic head.

	V13 keeps the V12d encoder / TraitSMC / band-evidence readout unchanged and
	adds :class:`TraitLevelGatedAHead`.  This makes V12d checkpoints loadable
	with ``strict=False`` while exposing a small trainable/calibratable head for
	``a_hat`` diagnostics.
	"""

	def __init__(self, **kwargs):
		n_groups = int(kwargs.get("n_groups", 80))
		d_hidden_a = int(kwargs.pop("d_hidden_a", kwargs.get("d_hidden_delta", 32)))
		a_range = float(kwargs.pop("a_range", 1.25))
		super().__init__(**kwargs)
		self.trait_level_a_head = TraitLevelGatedAHead(
			n_groups=n_groups,
			n_channels=7,
			d_hidden=d_hidden_a,
			a_range=a_range,
		)

	def estimate_a_from_delta(
		self,
		delta_Z: torch.Tensor,
		trait_level: torch.Tensor | None = None,
		ref_level: torch.Tensor | None = None,
		return_aux: bool = False,
	):
		"""Estimate ``a_hat [B,7]`` from ``delta_Z`` and optional trait level."""
		head_aux = None
		if hasattr(self, "delta_trait_head") and isinstance(self.delta_trait_head, BandEvidenceDeltaHead):
			if self.delta_trait_head.last_aux is not None:
				head_aux = self.delta_trait_head.last_aux
		return self.trait_level_a_head(
			delta_Z,
			head_aux=head_aux,
			trait_level=trait_level,
			ref_level=ref_level,
			return_aux=return_aux,
		)

	def estimate_a_from_pair(
		self,
		x_base: torch.Tensor,
		x_pert: torch.Tensor,
		trait_level: torch.Tensor | None = None,
		ref_level: torch.Tensor | None = None,
		r_residual_base: torch.Tensor | None = None,
		r_residual_pert: torch.Tensor | None = None,
		return_aux: bool = False,
	):
		"""Compute V12d ``delta_hat`` and V13 ``a_hat`` for a cfact pair."""
		gs_base = self._get_group_states(x_base, r_residual_base)
		gs_pert = self._get_group_states(x_pert, r_residual_pert)
		Z_base = self.trait_smc(gs_base)
		Z_pert = self.trait_smc(gs_pert)
		delta_Z = Z_pert - Z_base
		if isinstance(self.delta_trait_head, BandEvidenceDeltaHead):
			delta_hat, delta_aux = self.delta_trait_head(delta_Z, return_aux=True)
		else:
			delta_hat = self.delta_trait_head(delta_Z)
			delta_aux = None
		a_hat, a_aux = self.trait_level_a_head(
			delta_Z,
			head_aux=delta_aux,
			trait_level=trait_level,
			ref_level=ref_level,
			return_aux=True,
		)
		if return_aux:
			return {
				"delta_hat": delta_hat,
				"a_hat": a_hat,
				"delta_Z": delta_Z,
				"Z_base": Z_base,
				"Z_pert": Z_pert,
				"delta_aux": delta_aux,
				"a_aux": a_aux,
			}
		return delta_hat, a_hat

	def forward_cfact_pair_with_a(
		self,
		x_base: torch.Tensor,
		x_pert: torch.Tensor,
		trait_level: torch.Tensor | None = None,
		ref_level: torch.Tensor | None = None,
		r_residual_base: torch.Tensor | None = None,
		r_residual_pert: torch.Tensor | None = None,
	):
		"""Compatibility helper returning ``(delta_hat, a_hat)``."""
		return self.estimate_a_from_pair(
			x_base,
			x_pert,
			trait_level=trait_level,
			ref_level=ref_level,
			r_residual_base=r_residual_base,
			r_residual_pert=r_residual_pert,
			return_aux=False,
		)


class LocalSpectralAttentionAdapter(nn.Module):
	"""Overlapping wavelength-local attention tokens for Exp9d.

	The adapter places ``n_groups`` anchors on the 400--2400 nm grid.  Each
	anchor attends only to a centred ``+/- radius_nm`` window and returns one
	``d_model`` token.  The caller adds these tokens through a zero-initialised
	residual gate, so an Exp9d wrapper is exactly equivalent to its A2 source at
	step zero.
	"""

	def __init__(
		self,
		d_model: int = 128,
		n_groups: int = 80,
		n_tokens: int = 2001,
		radius_nm: int = 25,
		attention_dim: int = 32,
	):
		super().__init__()
		self.d_model = int(d_model)
		self.n_groups = int(n_groups)
		self.n_tokens = int(n_tokens)
		self.radius_nm = int(radius_nm)
		if self.radius_nm < 1:
			raise ValueError("radius_nm must be positive.")

		boundaries = torch.linspace(
			0, self.n_tokens, self.n_groups + 1,
		).round().long()
		centres = torch.stack([
			(boundaries[k] + boundaries[k + 1] - 1) // 2
			for k in range(self.n_groups)
		])
		offsets = torch.arange(-self.radius_nm, self.radius_nm + 1)
		raw_index = centres[:, None] + offsets[None, :]
		valid_index = (raw_index >= 0) & (raw_index < self.n_tokens)
		window_index = raw_index.clamp(0, self.n_tokens - 1)
		relative_nm = offsets.float() / float(self.radius_nm)
		centre_unit = centres.float() / max(self.n_tokens - 1, 1)
		centre_unit = 2.0 * centre_unit - 1.0
		frequencies = torch.tensor([1.0, 2.0, 4.0, 8.0])
		phase = torch.pi * centre_unit[:, None] * frequencies[None, :]
		position_features = torch.cat([phase.sin(), phase.cos()], dim=-1)

		self.register_buffer("group_centres_index", centres)
		self.register_buffer("window_index", window_index)
		self.register_buffer("valid_index", valid_index)
		self.register_buffer("relative_nm", relative_nm)
		self.register_buffer("position_features", position_features)

		self.key_proj = nn.Linear(2, attention_dim)
		self.value_proj = nn.Linear(2, d_model)
		self.group_query = nn.Parameter(torch.empty(n_groups, attention_dim))
		self.position_query = nn.Linear(8, attention_dim, bias=False)
		self.position_value = nn.Linear(8, d_model, bias=False)
		self.out_proj = nn.Linear(d_model, d_model)
		self.out_norm = nn.LayerNorm(d_model)
		self.last_attention: torch.Tensor | None = None
		self._reset_parameters()

	def _reset_parameters(self) -> None:
		nn.init.normal_(self.group_query, std=0.02)
		for layer in (
			self.key_proj,
			self.value_proj,
			self.position_query,
			self.position_value,
			self.out_proj,
		):
			if hasattr(layer, "weight"):
				nn.init.xavier_uniform_(layer.weight)
			if getattr(layer, "bias", None) is not None:
				nn.init.zeros_(layer.bias)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		if x.ndim != 3 or x.shape[1] != 1 or x.shape[2] != self.n_tokens:
			raise ValueError(
				f"Expected x [B,1,{self.n_tokens}], got {tuple(x.shape)}."
			)
		pad_mask = x.squeeze(1) < 0
		x_clean = x.squeeze(1).masked_fill(pad_mask, 0.0)
		index = self.window_index
		values = x_clean[:, index]  # [B,K,W]
		coverage = (
			~pad_mask[:, index]
			& self.valid_index.unsqueeze(0)
		)
		relative = self.relative_nm.view(1, 1, -1).expand_as(values)
		features = torch.stack([values, relative], dim=-1)

		keys = self.key_proj(features)
		projected_values = self.value_proj(features)
		position = self.position_features.to(
			device=x.device, dtype=x.dtype,
		)
		query = (
			self.group_query
			+ self.position_query(position)
		)
		logits = torch.einsum(
			"bkwa,ka->bkw", keys, query,
		) / max(keys.shape[-1], 1) ** 0.5
		logits = logits.masked_fill(~coverage, -1e4)
		attention = torch.softmax(logits, dim=-1) * coverage.to(logits.dtype)
		attention = attention / attention.sum(
			dim=-1, keepdim=True,
		).clamp_min(1e-8)
		local = torch.einsum(
			"bkw,bkwd->bkd", attention, projected_values,
		)
		local = local + self.position_value(position).unsqueeze(0)
		local = self.out_norm(self.out_proj(local))
		local = local * coverage.any(dim=-1).unsqueeze(-1).to(local.dtype)
		self.last_attention = attention.detach().mean(dim=0)
		return local


class NonOverlappingSpectralGSE(nn.Module):
	"""Fixed 80 x 25 non-overlapping group-wise spectral embedding.

	The 400--2399 nm samples are partitioned exactly once into 80 ordered
	25-point groups.  The inclusive 2400 nm endpoint is deliberately excluded
	and recorded in ``dropped_index``.  Each group is encoded independently by
	shared parameters, so the output token at index ``k`` retains an unambiguous
	wavelength-group identity before any cross-group mixing.

	``mode`` defines the pre-registered Exp9e ablation:

	``raw``
		Use only the 25 ordered reflectance samples (E1).
	``shape``
		Add centered reflectance, first/second differences, a local continuum
		residual, and relative position (E2).
	``shape_query``
		Add a wavelength-conditioned within-group query and controlled identity
		residual on top of the E2 ordered embedding (E3).
	"""

	MODES = ("raw", "shape", "shape_query")

	def __init__(
		self,
		d_model: int = 128,
		n_groups: int = 80,
		group_width: int = 25,
		n_tokens: int = 2001,
		attention_dim: int = 32,
		mode: str = "raw",
	):
		super().__init__()
		self.d_model = int(d_model)
		self.n_groups = int(n_groups)
		self.group_width = int(group_width)
		self.n_tokens = int(n_tokens)
		self.attention_dim = int(attention_dim)
		self.mode = str(mode)
		if self.mode not in self.MODES:
			raise ValueError(
				f"mode must be one of {self.MODES}, got {self.mode!r}."
			)
		if self.n_groups * self.group_width != self.n_tokens - 1:
			raise ValueError(
				"Non-overlapping contract requires "
				"n_groups * group_width == n_tokens - 1; got "
				f"{self.n_groups} * {self.group_width} != "
				f"{self.n_tokens} - 1."
			)

		used = torch.arange(
			self.n_groups * self.group_width, dtype=torch.long,
		).reshape(self.n_groups, self.group_width)
		dropped = torch.arange(
			self.n_groups * self.group_width,
			self.n_tokens,
			dtype=torch.long,
		)
		relative = torch.linspace(-1.0, 1.0, self.group_width)
		centres = used.float().mean(dim=1)
		centre_unit = 2.0 * centres / max(self.n_tokens - 1, 1) - 1.0
		frequencies = torch.tensor([1.0, 2.0, 4.0, 8.0])
		phase = torch.pi * centre_unit[:, None] * frequencies[None, :]
		position_features = torch.cat([phase.sin(), phase.cos()], dim=-1)
		self.register_buffer("partition_index", used)
		self.register_buffer("dropped_index", dropped)
		self.register_buffer("relative_position", relative)
		self.register_buffer("group_centres_index", centres)
		self.register_buffer("position_features", position_features)

		self.n_input_features = 1 if self.mode == "raw" else 6
		flat_dim = self.group_width * self.n_input_features
		self.ordered_proj = nn.Linear(flat_dim, self.d_model)
		self.out_norm = nn.LayerNorm(self.d_model)

		self.point_proj: nn.Module | None = None
		self.key_proj: nn.Module | None = None
		self.value_proj: nn.Module | None = None
		self.position_query: nn.Module | None = None
		self.position_value: nn.Module | None = None
		self.group_query_correction: nn.Parameter | None = None
		self.group_identity_correction: nn.Parameter | None = None
		self.query_gate: nn.Parameter | None = None
		self.identity_gate: nn.Parameter | None = None
		if self.mode == "shape_query":
			self.point_proj = nn.Linear(self.n_input_features, self.d_model)
			self.key_proj = nn.Linear(
				self.d_model, self.attention_dim, bias=False,
			)
			self.value_proj = nn.Linear(
				self.d_model, self.d_model, bias=False,
			)
			self.position_query = nn.Linear(
				8, self.attention_dim, bias=False,
			)
			self.position_value = nn.Linear(8, self.d_model, bias=False)
			self.group_query_correction = nn.Parameter(
				torch.zeros(self.n_groups, self.attention_dim)
			)
			self.group_identity_correction = nn.Parameter(
				torch.zeros(self.n_groups, self.d_model)
			)
			# E3 starts from its ordered E2-like path; query/identity additions
			# enter gradually instead of dominating at initialization.
			self.query_gate = nn.Parameter(torch.zeros(()))
			self.identity_gate = nn.Parameter(torch.zeros(()))

		self.last_attention: torch.Tensor | None = None
		self.last_group_coverage: torch.Tensor | None = None
		self._reset_parameters()

	def _reset_parameters(self) -> None:
		nn.init.xavier_uniform_(self.ordered_proj.weight)
		nn.init.zeros_(self.ordered_proj.bias)
		for layer in (
			self.point_proj,
			self.key_proj,
			self.value_proj,
			self.position_query,
			self.position_value,
		):
			if isinstance(layer, nn.Linear):
				nn.init.xavier_uniform_(layer.weight)
				if layer.bias is not None:
					nn.init.zeros_(layer.bias)

	def _partition(
		self, x: torch.Tensor,
	) -> tuple[torch.Tensor, torch.Tensor]:
		if x.ndim != 3 or x.shape[1] != 1 or x.shape[2] != self.n_tokens:
			raise ValueError(
				f"Expected x [B,1,{self.n_tokens}], got {tuple(x.shape)}."
			)
		flat = x[:, 0, : self.n_groups * self.group_width]
		valid = flat >= 0
		values = flat.masked_fill(~valid, 0.0).reshape(
			len(x), self.n_groups, self.group_width,
		)
		valid = valid.reshape(len(x), self.n_groups, self.group_width)
		return values, valid

	def _shape_features(
		self,
		values: torch.Tensor,
		valid: torch.Tensor,
	) -> torch.Tensor:
		valid_f = valid.to(values.dtype)
		count = valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
		mean = (values * valid_f).sum(dim=-1, keepdim=True) / count
		centered = (values - mean) * valid_f

		pair_valid = valid[..., 1:] & valid[..., :-1]
		pair_diff = (values[..., 1:] - values[..., :-1])
		pair_diff = pair_diff * pair_valid.to(values.dtype)
		first = torch.zeros_like(values)
		first[..., 0] = pair_diff[..., 0]
		first[..., -1] = pair_diff[..., -1]
		if self.group_width > 2:
			left = pair_diff[..., :-1]
			right = pair_diff[..., 1:]
			left_ok = pair_valid[..., :-1]
			right_ok = pair_valid[..., 1:]
			denom = (
				left_ok.to(values.dtype) + right_ok.to(values.dtype)
			).clamp_min(1.0)
			first[..., 1:-1] = (left + right) / denom
		first = first * valid_f

		second = torch.zeros_like(values)
		if self.group_width > 2:
			triple_valid = (
				valid[..., :-2]
				& valid[..., 1:-1]
				& valid[..., 2:]
			)
			second[..., 1:-1] = (
				values[..., 2:]
				- 2.0 * values[..., 1:-1]
				+ values[..., :-2]
			) * triple_valid.to(values.dtype)

		index = torch.arange(
			self.group_width, device=values.device,
		).view(1, 1, -1)
		first_index = valid.to(torch.int64).argmax(dim=-1)
		last_index = (
			index * valid.to(index.dtype)
		).amax(dim=-1)
		first_value = values.gather(
			-1, first_index.unsqueeze(-1),
		)
		last_value = values.gather(
			-1, last_index.unsqueeze(-1),
		)
		span = (last_index - first_index).to(values.dtype).unsqueeze(-1)
		fraction = (
			index.to(values.dtype) - first_index.to(values.dtype).unsqueeze(-1)
		) / span.clamp_min(1.0)
		fraction = fraction.clamp(0.0, 1.0)
		continuum = first_value + fraction * (last_value - first_value)
		continuum_residual = (values - continuum) * valid_f

		relative = self.relative_position.to(
			device=values.device, dtype=values.dtype,
		).view(1, 1, -1).expand_as(values)
		relative = relative * valid_f
		return torch.stack([
			values * valid_f,
			centered,
			first,
			second,
			continuum_residual,
			relative,
		], dim=-1)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		values, valid = self._partition(x)
		if self.mode == "raw":
			features = values.unsqueeze(-1)
		else:
			features = self._shape_features(values, valid)
		ordered = self.ordered_proj(features.flatten(start_dim=2))

		if self.mode == "shape_query":
			assert isinstance(self.point_proj, nn.Linear)
			assert isinstance(self.key_proj, nn.Linear)
			assert isinstance(self.value_proj, nn.Linear)
			assert isinstance(self.position_query, nn.Linear)
			assert isinstance(self.position_value, nn.Linear)
			assert self.group_query_correction is not None
			assert self.group_identity_correction is not None
			assert self.query_gate is not None
			assert self.identity_gate is not None
			points = F.gelu(self.point_proj(features))
			keys = self.key_proj(points)
			projected_values = self.value_proj(points)
			position = self.position_features.to(
				device=x.device, dtype=x.dtype,
			)
			query = (
				self.position_query(position)
				+ self.group_query_correction
			)
			logits = torch.einsum(
				"bkwa,ka->bkw", keys, query,
			) / max(self.attention_dim, 1) ** 0.5
			logits = logits.masked_fill(~valid, -1e4)
			attention = torch.softmax(logits, dim=-1)
			attention = attention * valid.to(attention.dtype)
			attention = attention / attention.sum(
				dim=-1, keepdim=True,
			).clamp_min(1e-8)
			pooled = torch.einsum(
				"bkw,bkwd->bkd", attention, projected_values,
			)
			identity = (
				self.position_value(position)
				+ self.group_identity_correction
			).unsqueeze(0)
			ordered = (
				ordered
				+ torch.tanh(self.query_gate) * pooled
				+ torch.tanh(self.identity_gate) * identity
			)
			self.last_attention = attention.detach().mean(dim=0)
		else:
			self.last_attention = None

		group_coverage = valid.any(dim=-1)
		tokens = self.out_norm(ordered)
		tokens = tokens * group_coverage.unsqueeze(-1).to(tokens.dtype)
		self.last_group_coverage = group_coverage.detach().float().mean(dim=0)
		return tokens


class PhysicsSparseTraitSMC(TraitSMCBranch):
	"""A2 TraitSMC plus zero-gated, trait-specific sparse group mixing.

	Every group keeps short-range neighbours.  Additional all-to-all edges are
	allowed only inside the trait's frozen physical windows.  Non-prior edges
	remain reachable through a finite negative bias and a weak learned global
	summary, rather than an irreversible ``-inf`` mask.
	"""

	def __init__(
		self,
		base_branch: TraitSMCBranch,
		n_groups: int = 80,
		attention_dim: int = 32,
		adapter_dim: int = 32,
		local_group_radius: int = 2,
		soft_penalty: float = 4.0,
		enabled: bool = True,
	):
		d_model = int(base_branch.str_proj.in_features)
		super().__init__(d_model=d_model)
		self.load_state_dict(base_branch.state_dict(), strict=True)
		self.n_groups = int(n_groups)
		self.local_group_radius = int(local_group_radius)
		self.enabled = bool(enabled)

		position_features = self._position_features(self.n_groups)
		window_mask = WindowedDeltaTraitHead._build_window_mask(
			self.n_groups, self.N_CHANNELS,
		).bool()
		group_index = torch.arange(self.n_groups)
		local_edges = (
			(group_index[:, None] - group_index[None, :]).abs()
			<= self.local_group_radius
		)
		physics_edges = (
			window_mask[:, :, None] & window_mask[:, None, :]
		)
		allowed_edges = physics_edges | local_edges.unsqueeze(0)
		self.register_buffer("position_features", position_features)
		self.register_buffer("physics_window_mask", window_mask)
		self.register_buffer("allowed_edges", allowed_edges)

		self.position_proj = nn.Linear(8, d_model, bias=False)
		self.pre_norm = nn.LayerNorm(d_model)
		self.query_proj = nn.Linear(d_model, attention_dim, bias=False)
		self.key_proj = nn.Linear(d_model, attention_dim, bias=False)
		self.value_proj = nn.Linear(d_model, d_model, bias=False)
		self.trait_query = nn.Parameter(
			torch.empty(self.N_CHANNELS, attention_dim)
		)
		self.soft_penalty = nn.Parameter(
			torch.full((self.N_CHANNELS,), float(soft_penalty))
		)
		self.escape_logit = nn.Parameter(
			torch.full((self.N_CHANNELS,), -4.0)
		)
		self.residual_gate = nn.Parameter(torch.zeros(self.N_CHANNELS))
		self.adapters = nn.ModuleList([
			nn.Sequential(
				nn.LayerNorm(d_model),
				nn.Linear(d_model, adapter_dim),
				nn.GELU(),
				nn.Linear(adapter_dim, 1),
			)
			for _ in range(self.N_CHANNELS)
		])
		self.last_aux: dict[str, torch.Tensor] | None = None
		self._reset_sparse_parameters()

	@staticmethod
	def _position_features(n_groups: int) -> torch.Tensor:
		centre = (
			torch.arange(n_groups, dtype=torch.float32) + 0.5
		) / float(n_groups)
		centre = 2.0 * centre - 1.0
		frequencies = torch.tensor([1.0, 2.0, 4.0, 8.0])
		phase = torch.pi * centre[:, None] * frequencies[None, :]
		return torch.cat([phase.sin(), phase.cos()], dim=-1)

	def _reset_sparse_parameters(self) -> None:
		nn.init.normal_(self.trait_query, std=0.02)
		for layer in (
			self.position_proj,
			self.query_proj,
			self.key_proj,
			self.value_proj,
		):
			nn.init.xavier_uniform_(layer.weight)
		for adapter in self.adapters:
			for layer in adapter:
				if isinstance(layer, nn.Linear):
					nn.init.normal_(layer.weight, std=0.01)
					nn.init.zeros_(layer.bias)

	def forward(self, group_states: torch.Tensor) -> torch.Tensor:
		base_z = super().forward(group_states)
		if not self.enabled:
			self.last_aux = None
			return base_z
		if group_states.shape[1] != self.n_groups:
			raise ValueError(
				f"Expected K={self.n_groups}, got K={group_states.shape[1]}."
			)
		position = self.position_proj(
			self.position_features.to(
				device=group_states.device, dtype=group_states.dtype,
			)
		)
		nodes = self.pre_norm(group_states + position.unsqueeze(0))
		q_base = self.query_proj(nodes)
		query = q_base[:, None, :, :] + self.trait_query[None, :, None, :]
		key = self.key_proj(nodes)
		value = self.value_proj(nodes)
		logits = torch.einsum(
			"btia,bja->btij", query, key,
		) / max(key.shape[-1], 1) ** 0.5
		penalty = F.softplus(self.soft_penalty).view(1, -1, 1, 1)
		allowed = self.allowed_edges.unsqueeze(0)
		logits = logits - (~allowed).to(logits.dtype) * penalty
		attention = torch.softmax(logits, dim=-1)
		context = torch.einsum("btij,bjd->btid", attention, value)
		global_context = value.mean(dim=1)[:, None, None, :].expand_as(context)
		escape = torch.sigmoid(self.escape_logit).view(1, -1, 1, 1)
		context = (1.0 - escape) * context + escape * global_context
		delta_channels = torch.cat([
			adapter(context[:, trait]).squeeze(-1).unsqueeze(-1)
			for trait, adapter in enumerate(self.adapters)
		], dim=-1)
		gate = torch.tanh(self.residual_gate).view(1, 1, -1)
		z = base_z + gate * delta_channels
		self.last_aux = {
			"attention": attention.detach().mean(dim=0),
			"escape": escape.detach().view(-1),
			"residual_gate": gate.detach().view(-1),
			"delta_channels": delta_channels.detach(),
		}
		return z


class Exp9dAlignmentEncoder(nn.Module):
	"""Residual architecture wrapper used by the replaceable Exp9d protocol.

	The complete A2 encoder is retained as a frozen source model.  Normal trait
	inversion delegates to that source model, while the counterfactual
	``_get_group_states -> trait_smc -> delta_trait_head`` interface receives
	optional local-token and physics-sparse residual adapters.
	"""

	def __init__(
		self,
		a2_encoder: StructuredEncoderV12d_TraitSMC,
		use_local_attention: bool,
		use_physics_sparse: bool,
		local_radius_nm: int = 25,
		local_group_radius: int = 2,
	):
		super().__init__()
		self.use_local_attention = bool(use_local_attention)
		self.use_physics_sparse = bool(use_physics_sparse)
		self.base_encoder = copy.deepcopy(a2_encoder)
		for parameter in self.base_encoder.parameters():
			parameter.requires_grad_(False)

		d_model = int(a2_encoder.trait_smc.str_proj.in_features)
		n_groups = int(a2_encoder.delta_trait_head.window_mask.shape[1])
		n_tokens = int(a2_encoder.pos_embed.shape[1])
		self.local_attention = LocalSpectralAttentionAdapter(
			d_model=d_model,
			n_groups=n_groups,
			n_tokens=n_tokens,
			radius_nm=local_radius_nm,
		)
		self.local_gate = nn.Parameter(torch.zeros(()))
		self.trait_smc = PhysicsSparseTraitSMC(
			a2_encoder.trait_smc,
			n_groups=n_groups,
			local_group_radius=local_group_radius,
			enabled=self.use_physics_sparse,
		)
		self.delta_trait_head = copy.deepcopy(a2_encoder.delta_trait_head)
		for parameter in self.delta_trait_head.parameters():
			parameter.requires_grad_(False)
		self.configure_trainable_parameters()

	def configure_trainable_parameters(self) -> None:
		for parameter in self.local_attention.parameters():
			parameter.requires_grad_(self.use_local_attention)
		self.local_gate.requires_grad_(self.use_local_attention)

		frozen_projection_prefixes = (
			"str_proj.", "pig_proj.", "cw_proj.", "comp_proj.",
		)
		for name, parameter in self.trait_smc.named_parameters():
			is_base_projection = name.startswith(frozen_projection_prefixes)
			parameter.requires_grad_(
				self.use_physics_sparse and not is_base_projection
			)

	def _get_group_states(
		self,
		x: torch.Tensor,
		r_residual: torch.Tensor | None = None,
	) -> torch.Tensor:
		group_states = self.base_encoder._get_group_states(x, r_residual)
		if self.use_local_attention:
			local = self.local_attention(x)
			group_states = (
				group_states + torch.tanh(self.local_gate) * local
			)
		return group_states

	def forward(self, *args, **kwargs):
		result = self.base_encoder(*args, **kwargs)
		if not bool(kwargs.get("return_aux", False)):
			return result

		return_band_prior_loss = bool(
			kwargs.get("return_band_prior_loss", False)
		)
		if return_band_prior_loss:
			aux, prior_loss = result
		else:
			aux = result
			prior_loss = None
		x = args[0] if args else kwargs.get("x")
		if x is None:
			raise ValueError("Exp9d forward(return_aux=True) requires x.")
		r_residual = kwargs.get("r_residual", None)
		group_states = self._get_group_states(x, r_residual)
		aux["group_states"] = group_states
		aux["trait_nodes"] = self.trait_smc(group_states)
		return (aux, prior_loss) if return_band_prior_loss else aux

	def train(self, mode: bool = True):
		super().train(mode)
		# A2 is a deterministic frozen anchor even while residual adapters train.
		self.base_encoder.eval()
		self.delta_trait_head.eval()
		return self

	def architecture_diagnostics(self) -> dict[str, torch.Tensor]:
		result = {
			"local_gate": torch.tanh(self.local_gate).detach(),
			"local_attention": (
				None if self.local_attention.last_attention is None
				else self.local_attention.last_attention.detach()
			),
		}
		if self.trait_smc.last_aux is not None:
			result.update({
				f"sparse_{key}": value
				for key, value in self.trait_smc.last_aux.items()
			})
		return result


class Exp9eNonOverlappingGSEEncoder(nn.Module):
	"""Exp9e wrapper that replaces A2 group states with fixed 80 x 25 tokens.

	Normal trait inversion still delegates to the frozen A2 model.  The
	TraitSMC counterfactual path either uses the frozen D2 group states (E0) or
	directly substitutes a :class:`NonOverlappingSpectralGSE` tokenizer
	(E1--E3).  The trained D2 physics-sparse branch and delta readout are frozen,
	so only the new tokenizer is optimized in E1--E3.
	"""

	def __init__(
		self,
		d2_encoder: Exp9dAlignmentEncoder,
		tokenizer_mode: str | None,
		group_width: int = 25,
		attention_dim: int = 32,
	):
		super().__init__()
		if not bool(d2_encoder.use_physics_sparse):
			raise ValueError("Exp9e requires a physics-sparse D2 source.")
		if bool(d2_encoder.use_local_attention):
			raise ValueError(
				"Exp9e source must be D2 physics-sparse without the old "
				"overlapping local-attention adapter."
			)
		self.tokenizer_mode = tokenizer_mode
		self.base_encoder = copy.deepcopy(d2_encoder.base_encoder)
		for parameter in self.base_encoder.parameters():
			parameter.requires_grad_(False)

		d_model = int(d2_encoder.trait_smc.str_proj.in_features)
		n_groups = int(d2_encoder.trait_smc.n_groups)
		n_tokens = int(d2_encoder.base_encoder.pos_embed.shape[1])
		self.local_tokenizer = (
			None if tokenizer_mode is None
			else NonOverlappingSpectralGSE(
				d_model=d_model,
				n_groups=n_groups,
				group_width=group_width,
				n_tokens=n_tokens,
				attention_dim=attention_dim,
				mode=tokenizer_mode,
			)
		)
		self.trait_smc = copy.deepcopy(d2_encoder.trait_smc)
		self.delta_trait_head = copy.deepcopy(d2_encoder.delta_trait_head)
		for module in (self.trait_smc, self.delta_trait_head):
			for parameter in module.parameters():
				parameter.requires_grad_(False)

	def configure_trainable_parameters(self) -> None:
		if self.local_tokenizer is not None:
			for parameter in self.local_tokenizer.parameters():
				parameter.requires_grad_(True)

	def _get_group_states(
		self,
		x: torch.Tensor,
		r_residual: torch.Tensor | None = None,
	) -> torch.Tensor:
		if self.local_tokenizer is None:
			return self.base_encoder._get_group_states(x, r_residual)
		return self.local_tokenizer(x)

	def forward(self, *args, **kwargs):
		result = self.base_encoder(*args, **kwargs)
		if not bool(kwargs.get("return_aux", False)):
			return result
		return_band_prior_loss = bool(
			kwargs.get("return_band_prior_loss", False)
		)
		if return_band_prior_loss:
			aux, prior_loss = result
		else:
			aux = result
			prior_loss = None
		x = args[0] if args else kwargs.get("x")
		if x is None:
			raise ValueError("Exp9e forward(return_aux=True) requires x.")
		r_residual = kwargs.get("r_residual", None)
		group_states = self._get_group_states(x, r_residual)
		aux["group_states"] = group_states
		aux["trait_nodes"] = self.trait_smc(group_states)
		return (aux, prior_loss) if return_band_prior_loss else aux

	def train(self, mode: bool = True):
		super().train(mode)
		self.base_encoder.eval()
		self.trait_smc.eval()
		self.delta_trait_head.eval()
		return self

	def architecture_diagnostics(self) -> dict[str, torch.Tensor | None]:
		if self.local_tokenizer is None:
			return {
				"tokenizer_mode": None,
				"group_coverage": None,
				"local_attention": None,
			}
		return {
			"tokenizer_mode": self.tokenizer_mode,
			"group_coverage": self.local_tokenizer.last_group_coverage,
			"local_attention": self.local_tokenizer.last_attention,
			"query_gate": (
				None
				if self.local_tokenizer.query_gate is None
				else torch.tanh(
					self.local_tokenizer.query_gate,
				).detach()
			),
			"identity_gate": (
				None
				if self.local_tokenizer.identity_gate is None
				else torch.tanh(
					self.local_tokenizer.identity_gate,
				).detach()
			),
		}


EXP9G_TRAITS: tuple[str, ...] = (
	"N", "Cab", "Car", "Cw", "Prot", "CBC",
)
EXP9G_C7_INDEX: tuple[int, ...] = (0, 1, 2, 4, 5, 6)


class Exp9gIndependentTraitSMC(nn.Module):
	"""Six-channel TraitSMC learned directly in the ordered GSE basis.

	The module intentionally does not inherit A2/D2 latent projectors.  It keeps
	the wavelength-order and physical-window buffers, while learning a new
	``D -> trait`` interface for the six counterfactual-eligible traits.
	"""

	N_CHANNELS: int = len(EXP9G_TRAITS)

	def __init__(
		self,
		d_model: int = 128,
		n_groups: int = 80,
		attention_dim: int = 32,
		adapter_dim: int = 32,
		local_group_radius: int = 2,
		soft_penalty: float = 4.0,
		enabled_sparse: bool = True,
	):
		super().__init__()
		self.d_model = int(d_model)
		self.n_groups = int(n_groups)
		self.attention_dim = int(attention_dim)
		self.local_group_radius = int(local_group_radius)
		self.enabled_sparse = bool(enabled_sparse)

		self.input_norm = nn.LayerNorm(self.d_model)
		self.base_projector = nn.Linear(self.d_model, self.N_CHANNELS)

		position_features = self._position_features(self.n_groups)
		window_mask_c7 = WindowedDeltaTraitHead._build_window_mask(
			self.n_groups, 7,
		)
		window_mask = window_mask_c7[list(EXP9G_C7_INDEX)].bool()
		group_index = torch.arange(self.n_groups)
		local_edges = (
			(group_index[:, None] - group_index[None, :]).abs()
			<= self.local_group_radius
		)
		physics_edges = (
			window_mask[:, :, None] & window_mask[:, None, :]
		)
		allowed_edges = physics_edges | local_edges.unsqueeze(0)
		self.register_buffer("position_features", position_features)
		self.register_buffer("physics_window_mask", window_mask)
		self.register_buffer("local_edges", local_edges)
		self.register_buffer("physics_edges", physics_edges)
		self.register_buffer("allowed_edges", allowed_edges)

		self.position_proj = nn.Linear(8, self.d_model, bias=False)
		self.pre_norm = nn.LayerNorm(self.d_model)
		self.query_proj = nn.Linear(
			self.d_model, self.attention_dim, bias=False,
		)
		self.key_proj = nn.Linear(
			self.d_model, self.attention_dim, bias=False,
		)
		self.value_proj = nn.Linear(
			self.d_model, self.d_model, bias=False,
		)
		self.trait_query = nn.Parameter(torch.empty(
			self.N_CHANNELS, self.attention_dim,
		))
		self.soft_penalty = nn.Parameter(torch.full(
			(self.N_CHANNELS,), float(soft_penalty),
		))
		self.escape_logit = nn.Parameter(torch.full(
			(self.N_CHANNELS,), -4.0,
		))
		self.residual_gate = nn.Parameter(torch.zeros(self.N_CHANNELS))
		self.adapters = nn.ModuleList([
			nn.Sequential(
				nn.LayerNorm(self.d_model),
				nn.Linear(self.d_model, adapter_dim),
				nn.GELU(),
				nn.Linear(adapter_dim, 1),
			)
			for _ in range(self.N_CHANNELS)
		])
		self.last_aux: dict[str, torch.Tensor] | None = None
		self._reset_parameters()

	@staticmethod
	def _position_features(n_groups: int) -> torch.Tensor:
		centre = (
			torch.arange(n_groups, dtype=torch.float32) + 0.5
		) / float(n_groups)
		centre = 2.0 * centre - 1.0
		frequencies = torch.tensor([1.0, 2.0, 4.0, 8.0])
		phase = torch.pi * centre[:, None] * frequencies[None, :]
		return torch.cat([phase.sin(), phase.cos()], dim=-1)

	def _reset_parameters(self) -> None:
		nn.init.normal_(self.base_projector.weight, std=0.01)
		nn.init.zeros_(self.base_projector.bias)
		nn.init.normal_(self.trait_query, std=0.02)
		for layer in (
			self.position_proj,
			self.query_proj,
			self.key_proj,
			self.value_proj,
		):
			nn.init.xavier_uniform_(layer.weight)
		for adapter in self.adapters:
			for layer in adapter:
				if isinstance(layer, nn.Linear):
					nn.init.normal_(layer.weight, std=0.01)
					nn.init.zeros_(layer.bias)

	def forward(self, group_states: torch.Tensor) -> torch.Tensor:
		if group_states.ndim != 3:
			raise ValueError(
				f"Expected group_states [B,K,D], got {tuple(group_states.shape)}."
			)
		if group_states.shape[1:] != (self.n_groups, self.d_model):
			raise ValueError(
				f"Expected group_states [B,{self.n_groups},{self.d_model}], "
				f"got {tuple(group_states.shape)}."
			)
		base_z = self.base_projector(self.input_norm(group_states))
		if not self.enabled_sparse:
			self.last_aux = None
			return base_z

		position = self.position_proj(
			self.position_features.to(
				device=group_states.device, dtype=group_states.dtype,
			)
		)
		nodes = self.pre_norm(group_states + position.unsqueeze(0))
		q_base = self.query_proj(nodes)
		query = q_base[:, None, :, :] + self.trait_query[None, :, None, :]
		key = self.key_proj(nodes)
		value = self.value_proj(nodes)
		logits = torch.einsum(
			"btia,bja->btij", query, key,
		) / max(self.attention_dim, 1) ** 0.5
		penalty = F.softplus(self.soft_penalty).view(1, -1, 1, 1)
		allowed = self.allowed_edges.unsqueeze(0)
		logits = logits - (~allowed).to(logits.dtype) * penalty
		attention = torch.softmax(logits, dim=-1)
		context = torch.einsum("btij,bjd->btid", attention, value)
		global_context = value.mean(dim=1)[:, None, None, :].expand_as(context)
		escape = torch.sigmoid(self.escape_logit).view(1, -1, 1, 1)
		context = (1.0 - escape) * context + escape * global_context
		delta_channels = torch.cat([
			adapter(context[:, trait]).squeeze(-1).unsqueeze(-1)
			for trait, adapter in enumerate(self.adapters)
		], dim=-1)
		gate = torch.tanh(self.residual_gate).view(1, 1, -1)
		z = base_z + gate * delta_channels

		local_mask = self.local_edges[None, None, :, :].to(attention.dtype)
		physics_mask = self.physics_edges[None, :, :, :].to(attention.dtype)
		local_mass = (attention * local_mask).sum(-1).mean((0, 2))
		physics_mass = (attention * physics_mask).sum(-1).mean((0, 2))
		self.last_aux = {
			"attention": attention.detach().mean(dim=0),
			"local_attention_mass": local_mass.detach(),
			"physics_attention_mass": physics_mass.detach(),
			"escape": escape.detach().view(-1),
			"residual_gate": gate.detach().view(-1),
			"delta_channels": delta_channels.detach(),
		}
		return z


class Exp9gIndependentDeltaHead(nn.Module):
	"""Six-channel K-wise counterfactual evidence head for Exp9g."""

	N_CHANNELS: int = len(EXP9G_TRAITS)

	def __init__(
		self,
		n_groups: int = 80,
		d_hidden: int = 32,
		kernel_size: int = 5,
		prior_strength: float = 2.0,
	):
		super().__init__()
		if kernel_size % 2 == 0:
			raise ValueError("kernel_size must be odd.")
		self.n_groups = int(n_groups)
		self.n_channels = self.N_CHANNELS
		self.kernel_size = int(kernel_size)
		self.prior_strength = float(prior_strength)

		window_mask_c7 = WindowedDeltaTraitHead._build_window_mask(
			self.n_groups, 7,
		)
		window_mask = window_mask_c7[list(EXP9G_C7_INDEX)]
		attention_prior = self._build_attention_prior(window_mask)
		self.register_buffer("window_mask", window_mask)
		self.register_buffer("attention_prior", attention_prior)

		padding = self.kernel_size // 2
		self.depthwise = nn.Conv1d(
			self.n_channels,
			self.n_channels,
			kernel_size=self.kernel_size,
			padding=padding,
			groups=self.n_channels,
		)
		self.mix = nn.Sequential(
			nn.Conv1d(self.n_channels, d_hidden, kernel_size=1),
			nn.GELU(),
			nn.Conv1d(d_hidden, self.n_channels, kernel_size=1),
		)
		self.attn_logits = nn.Parameter(torch.log(
			attention_prior.clamp_min(1e-6)
		))
		self.last_aux: dict[str, torch.Tensor] | None = None
		self._reset_parameters()

	@staticmethod
	def _build_attention_prior(window_mask: torch.Tensor) -> torch.Tensor:
		n_groups = window_mask.shape[1]
		base = torch.full_like(window_mask, 1.0 / max(n_groups, 1))
		on = window_mask / window_mask.sum(
			dim=-1, keepdim=True,
		).clamp_min(1.0)
		return 0.15 * base + 0.85 * on

	def _reset_parameters(self) -> None:
		nn.init.dirac_(self.depthwise.weight)
		nn.init.zeros_(self.depthwise.bias)
		for layer in self.mix:
			if isinstance(layer, nn.Conv1d):
				nn.init.normal_(layer.weight, std=0.01)
				nn.init.zeros_(layer.bias)

	def attention(self) -> torch.Tensor:
		logits = self.attn_logits
		if self.prior_strength:
			prior = self.attention_prior.to(
				device=logits.device, dtype=logits.dtype,
			).clamp_min(1e-6)
			logits = logits + self.prior_strength * prior.log()
		return torch.softmax(logits, dim=-1)

	def forward(
		self,
		delta_z: torch.Tensor,
		return_aux: bool = False,
	):
		if delta_z.ndim != 3 or delta_z.shape[1:] != (
			self.n_groups, self.n_channels,
		):
			raise ValueError(
				f"Expected delta_z [B,{self.n_groups},{self.n_channels}], "
				f"got {tuple(delta_z.shape)}."
			)
		evidence = self.depthwise(delta_z.transpose(1, 2))
		evidence = F.gelu(evidence)
		evidence = self.mix(evidence)
		attention = self.attention().to(
			device=evidence.device, dtype=evidence.dtype,
		)
		delta_hat = torch.tanh(
			(evidence * attention.unsqueeze(0)).sum(dim=-1)
		)
		aux = {
			"band_evidence": evidence.transpose(1, 2),
			"attention": attention,
			"window_mask": self.window_mask.to(
				device=evidence.device, dtype=evidence.dtype,
			),
		}
		self.last_aux = aux
		if return_aux:
			return delta_hat, aux
		return delta_hat

	def regularization_losses(self) -> dict[str, torch.Tensor]:
		attention = self.attention()
		prior = self.attention_prior.to(
			device=attention.device, dtype=attention.dtype,
		).clamp_min(1e-6)
		safe = attention.clamp_min(1e-6)
		kl_to_prior = (
			safe * (safe.log() - prior.log())
		).sum(dim=-1).mean()
		entropy = -(safe * safe.log()).sum(dim=-1).mean()
		max_entropy = torch.log(
			attention.new_tensor(float(self.n_groups))
		)
		entropy_band = (
			entropy - 0.35 * max_entropy
		).square()
		return {
			"attn_prior": kl_to_prior,
			"attn_entropy": entropy_band,
		}


class Exp9gIndependentGSEEncoder(nn.Module):
	"""Independent six-trait GSE auxiliary branch.

	The branch contains no V12d/A2 latent modules.  The main predictor is loaded
	and frozen separately by the experiment notebook.
	"""

	def __init__(
		self,
		tokenizer_mode: str = "shape_query",
		use_physics_sparse: bool = True,
		d_model: int = 128,
		n_groups: int = 80,
		group_width: int = 25,
		n_tokens: int = 2001,
		attention_dim: int = 32,
		local_group_radius: int = 2,
		d_hidden_delta: int = 32,
	):
		super().__init__()
		if tokenizer_mode not in ("shape", "shape_query"):
			raise ValueError(
				"Exp9g tokenizer_mode must be 'shape' or 'shape_query'."
			)
		self.tokenizer_mode = str(tokenizer_mode)
		self.use_physics_sparse = bool(use_physics_sparse)
		self.local_tokenizer = NonOverlappingSpectralGSE(
			d_model=d_model,
			n_groups=n_groups,
			group_width=group_width,
			n_tokens=n_tokens,
			attention_dim=attention_dim,
			mode=self.tokenizer_mode,
		)
		self.trait_smc = Exp9gIndependentTraitSMC(
			d_model=d_model,
			n_groups=n_groups,
			attention_dim=attention_dim,
			local_group_radius=local_group_radius,
			enabled_sparse=self.use_physics_sparse,
		)
		self.delta_trait_head = Exp9gIndependentDeltaHead(
			n_groups=n_groups,
			d_hidden=d_hidden_delta,
		)

	def _get_group_states(
		self,
		x: torch.Tensor,
		r_residual: torch.Tensor | None = None,
	) -> torch.Tensor:
		del r_residual
		return self.local_tokenizer(x)

	def forward_branch(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
		group_states = self._get_group_states(x)
		z = self.trait_smc(group_states)
		return {
			"group_states": group_states,
			"trait_nodes": z,
		}

	def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
		return self.forward_branch(x)

	def architecture_diagnostics(self) -> dict[str, torch.Tensor | None]:
		sparse = self.trait_smc.last_aux
		return {
			"tokenizer_mode": self.tokenizer_mode,
			"use_physics_sparse": torch.tensor(
				int(self.use_physics_sparse),
				device=self.trait_smc.residual_gate.device,
			),
			"group_coverage": self.local_tokenizer.last_group_coverage,
			"within_group_attention": self.local_tokenizer.last_attention,
			"query_gate": (
				None
				if self.local_tokenizer.query_gate is None
				else torch.tanh(self.local_tokenizer.query_gate).detach()
			),
			"identity_gate": (
				None
				if self.local_tokenizer.identity_gate is None
				else torch.tanh(self.local_tokenizer.identity_gate).detach()
			),
			"local_attention_mass": (
				None if sparse is None
				else sparse["local_attention_mass"]
			),
			"physics_attention_mass": (
				None if sparse is None
				else sparse["physics_attention_mass"]
			),
			"escape": None if sparse is None else sparse["escape"],
			"residual_gate": (
				None if sparse is None else sparse["residual_gate"]
			),
		}


__all__ = [
	"Tensor",
	"VAEHead",
	"StructuredEncoderV5_VAE",
	"StructuredEncoderV6_VAE",
	"StructuredEncoderV9_VAE",
	"StructuredEncoderV10_VAE",
	"TraitSMCBranch",
	"DeltaTraitHead",
	"WindowedDeltaTraitHead",
	"BandEvidenceDeltaHead",
	"TraitLevelGatedAHead",
	"StructuredEncoderV11_TraitSMC",
	"StructuredEncoderV12a_TraitSMC",
	"StructuredEncoderV12d_TraitSMC",
	"StructuredEncoderV13_TraitSMC",
	"LocalSpectralAttentionAdapter",
	"NonOverlappingSpectralGSE",
	"PhysicsSparseTraitSMC",
	"Exp9dAlignmentEncoder",
	"Exp9eNonOverlappingGSEEncoder",
	"Exp9gIndependentTraitSMC",
	"Exp9gIndependentDeltaHead",
	"Exp9gIndependentGSEEncoder",
	"EXP9G_TRAITS",
	"EXP9G_C7_INDEX",
	"_TRAIT_K_TO_C7",
	"_C7_TO_TRAIT_K",
	"_C7_GROUPS",
	"_TRAIT_K_TO_GROUP",
]

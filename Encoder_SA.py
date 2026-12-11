import math
import torch
import torch.nn as nn
import torch.nn.functional as F


Tensor = torch.FloatTensor

# ---------------------------------------------------------------------------
# Module-level helpers shared by V1 and V2/V3 pair-bias variants
# ---------------------------------------------------------------------------

_N_PAIR_BINS = 32  # number of log-spaced distance buckets for pair-distance bias


def _build_pair_dist_bins(n_tokens: int = 2001) -> torch.Tensor:
	"""Precompute [N, N] int16 bucket indices for pairwise wavelength distance.

	``_N_PAIR_BINS`` log-spaced buckets cover distances 0 – (n_tokens-1).
	Bucket 0 = same wavelength (dist=0); higher buckets = larger distances.
	Memory: 2001×2001×2 bytes ≈ 8 MB (int16).
	"""
	pos = torch.arange(n_tokens, dtype=torch.float32)
	dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs()
	upper = math.log10(n_tokens - 1)
	boundaries = torch.logspace(0.0, upper, _N_PAIR_BINS - 1)
	bins = torch.bucketize(dist, boundaries)
	return bins.to(torch.int16)


class RegressionHead(nn.Module):
	"""
	Deterministic regression head over normalised traits.

	Output is bounded to (0, 1) so it remains compatible with the existing
	trait normalisation scheme used by the PINN notebooks.
	"""

	def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
		super().__init__()
		self.net = nn.Sequential(
			nn.Dropout(p=dropout),
			nn.Linear(in_dim, out_dim),
			nn.Sigmoid(),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.net(x)


class StructuredEncoderV1(nn.Module):
	"""
	Pure self-attention spectral encoder (400-2400 nm -> 8 PROSPECT-PRO traits).

	Key design choices
	------------------
	1. Per-wavelength linear projection (no CNN).
	2. Spectral self-attention (1 Transformer encoder layer, pre-LN).
	3. Global learnable positional embedding (2001 positions).
	4. Independent cross-attention per query (pigments / comp / structure / residual).
	5. Deterministic regression heads without variational outputs.

	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [B, 8]
	"""

	VIS_END = 350
	NIR_END = 900
	N_TOKENS = 2001

	def __init__(
		self,
		d_model: int = 128,
		num_heads: int = 4,
		attn_dropout: float = 0.1,
		head_dropout: float = 0.1,
		sa_ffn_dim: int = 256,
		sa_dropout: float = 0.1,
		use_pair_bias: bool = False,
	):
		super().__init__()
		self.use_pair_bias = use_pair_bias

		self.input_proj = nn.Linear(1, d_model)
		self.pre_sa_norm = nn.LayerNorm(d_model)
		self.spec_sa = nn.TransformerEncoderLayer(
			d_model=d_model,
			nhead=num_heads,
			dim_feedforward=sa_ffn_dim,
			dropout=sa_dropout,
			activation="gelu",
			batch_first=True,
			norm_first=True,
		)

		self.pos_embed = nn.Parameter(torch.zeros(1, self.N_TOKENS, d_model))
		nn.init.trunc_normal_(self.pos_embed, std=0.02)

		self.q_pig = nn.Parameter(torch.randn(1, 1, d_model))
		self.q_comp = nn.Parameter(torch.randn(1, 1, d_model))
		self.q_str = nn.Parameter(torch.randn(1, 1, d_model))
		self.q_res = nn.Parameter(torch.randn(1, 1, d_model))

		def _attn() -> nn.MultiheadAttention:
			return nn.MultiheadAttention(
				embed_dim=d_model,
				num_heads=num_heads,
				dropout=attn_dropout,
				batch_first=True,
			)

		self.attn_pig = _attn()
		self.attn_comp = _attn()
		self.attn_str = _attn()
		self.attn_res = _attn()

		self.latent_norm_pig = nn.LayerNorm(d_model)
		self.latent_norm_comp = nn.LayerNorm(d_model)
		self.latent_norm_str = nn.LayerNorm(d_model)
		self.latent_norm_res = nn.LayerNorm(d_model)

		self.head_pig = RegressionHead(d_model * 2, 4, dropout=head_dropout)
		self.head_comp = RegressionHead(d_model * 2, 3, dropout=head_dropout)
		self.head_str = RegressionHead(d_model * 2, 1, dropout=head_dropout)

		# --- Stage 3: optional pair-distance bias for spectral self-attention ---
		if use_pair_bias:
			self.register_buffer("_dist_bins", _build_pair_dist_bins())
			self.pair_bias_log = nn.Parameter(torch.zeros(_N_PAIR_BINS))

	def _encode(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None):
		"""Shared token encoding used by the forward path.

		Args:
			x        : [B, 1, 2001]  spectral input. Positions filled with -1
			           indicate missing wavelengths (e.g. Gitelson 400-800 nm).
			pad_mask : [B, 2001] bool tensor, True = position is padding.
			           Inferred from x < 0 when not supplied.
		"""
		batch_size = x.size(0)

		# Detect -1-padded positions and zero them before projection.
		if pad_mask is None:
			pad_mask = (x.squeeze(1) < 0)  # [B, 2001]
		x_clean = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

		tokens = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)
		if self.use_pair_bias:
			# tanh * scale: bounded in (-scale, scale), gradient always flows.
			# Prevents pair_bias_log from exploding and producing NaN in softmax.
			pair_attn_bias = self.pair_bias_log[self._dist_bins.long()].tanh() * 10.0
			tokens_sa = self.spec_sa(
				tokens_normed,
				src_mask=pair_attn_bias,
				src_key_padding_mask=pad_mask,
			)
		else:
			tokens_sa = self.spec_sa(tokens_normed, src_key_padding_mask=pad_mask)

		q_pig = self.q_pig.expand(batch_size, -1, -1)
		q_comp = self.q_comp.expand(batch_size, -1, -1)
		q_str = self.q_str.expand(batch_size, -1, -1)
		q_res = self.q_res.expand(batch_size, -1, -1)

		h_pig, aw_pig = self.attn_pig(q_pig, tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_comp, aw_comp = self.attn_comp(q_comp, tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_str, aw_str = self.attn_str(q_str, tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_res, aw_res = self.attn_res(q_res, tokens_sa, tokens_sa, key_padding_mask=pad_mask)

		h_pig = self.latent_norm_pig(h_pig.squeeze(1))
		h_comp = self.latent_norm_comp(h_comp.squeeze(1))
		h_str = self.latent_norm_str(h_str.squeeze(1))
		h_res = self.latent_norm_res(h_res.squeeze(1))

		return (
			h_pig,
			h_comp,
			h_str,
			h_res,
			aw_pig,
			aw_comp,
			aw_str,
			aw_res,
			tokens_normed,
			tokens,
		)

	def forward(self, x: torch.Tensor, return_aux: bool = False):
		"""
		Args:
			x          : [B, 1, 2001]
			return_aux : returns full diagnostic dict
		"""
		(
			h_pig,
			h_comp,
			h_str,
			h_res,
			aw_pig,
			aw_comp,
			aw_str,
			aw_res,
			tokens_normed,
			tokens,
		) = self._encode(x)

		y_pig = self.head_pig(torch.cat([h_pig, h_res], dim=1))
		y_comp = self.head_comp(torch.cat([h_comp, h_res], dim=1))
		y_str = self.head_str(torch.cat([h_str, h_res], dim=1))

		y = torch.cat([y_str, y_pig, y_comp], dim=1)

		if return_aux:
			return {
				"traits": y,
				"h_pig": h_pig,
				"h_comp": h_comp,
				"h_str": h_str,
				"h_res": h_res,
				"attn_pig": aw_pig,
				"attn_comp": aw_comp,
				"attn_str": aw_str,
				"attn_res": aw_res,
				"tokens_pre_attn": tokens_normed,
				"tokens_with_pos": tokens,
			}
		return y


EncoderSA = StructuredEncoderV1


# ---------------------------------------------------------------------------
# Ablation Variant 1 — No Residual Query
# ---------------------------------------------------------------------------

class StructuredEncoderV1_NoRes(nn.Module):
	"""
	Ablation: remove q_res entirely.  Each regression head operates only on
	its own task-specific cross-attention output, making it strictly
	independent.  Head input dimension shrinks from 2*d_model to d_model.

	Use this as the lower-bound baseline: no shared context at all.
	"""

	VIS_END = 350
	NIR_END = 900
	N_TOKENS = 2001

	def __init__(
		self,
		d_model: int = 128,
		num_heads: int = 4,
		attn_dropout: float = 0.1,
		head_dropout: float = 0.1,
		sa_ffn_dim: int = 256,
		sa_dropout: float = 0.1,
	):
		super().__init__()

		self.input_proj = nn.Linear(1, d_model)
		self.pre_sa_norm = nn.LayerNorm(d_model)
		self.spec_sa = nn.TransformerEncoderLayer(
			d_model=d_model,
			nhead=num_heads,
			dim_feedforward=sa_ffn_dim,
			dropout=sa_dropout,
			activation="gelu",
			batch_first=True,
			norm_first=True,
		)

		self.pos_embed = nn.Parameter(torch.zeros(1, self.N_TOKENS, d_model))
		nn.init.trunc_normal_(self.pos_embed, std=0.02)

		self.q_pig  = nn.Parameter(torch.randn(1, 1, d_model))
		self.q_comp = nn.Parameter(torch.randn(1, 1, d_model))
		self.q_str  = nn.Parameter(torch.randn(1, 1, d_model))

		def _attn() -> nn.MultiheadAttention:
			return nn.MultiheadAttention(
				embed_dim=d_model,
				num_heads=num_heads,
				dropout=attn_dropout,
				batch_first=True,
			)

		self.attn_pig  = _attn()
		self.attn_comp = _attn()
		self.attn_str  = _attn()

		self.latent_norm_pig  = nn.LayerNorm(d_model)
		self.latent_norm_comp = nn.LayerNorm(d_model)
		self.latent_norm_str  = nn.LayerNorm(d_model)

		# in_dim = d_model (no residual concat)
		self.head_pig  = RegressionHead(d_model, 4, dropout=head_dropout)
		self.head_comp = RegressionHead(d_model, 3, dropout=head_dropout)
		self.head_str  = RegressionHead(d_model, 1, dropout=head_dropout)

	def forward(self, x: torch.Tensor, return_aux: bool = False):
		"""
		Args:
			x          : [B, 1, 2001]
			return_aux : returns full diagnostic dict
		"""
		batch_size = x.size(0)

		# Detect -1-padded positions and zero them before projection.
		pad_mask = (x.squeeze(1) < 0)  # [B, 2001]
		x_clean = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

		tokens = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)
		tokens_sa = self.spec_sa(tokens_normed, src_key_padding_mask=pad_mask)

		q_pig  = self.q_pig.expand(batch_size, -1, -1)
		q_comp = self.q_comp.expand(batch_size, -1, -1)
		q_str  = self.q_str.expand(batch_size, -1, -1)

		h_pig,  aw_pig  = self.attn_pig (q_pig,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_comp, aw_comp = self.attn_comp(q_comp, tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_str,  aw_str  = self.attn_str (q_str,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)

		h_pig  = self.latent_norm_pig (h_pig .squeeze(1))
		h_comp = self.latent_norm_comp(h_comp.squeeze(1))
		h_str  = self.latent_norm_str (h_str .squeeze(1))

		y_pig  = self.head_pig (h_pig)
		y_comp = self.head_comp(h_comp)
		y_str  = self.head_str (h_str)

		y = torch.cat([y_str, y_pig, y_comp], dim=1)

		if return_aux:
			return {
				"traits": y,
				"h_pig": h_pig, "h_comp": h_comp, "h_str": h_str,
				"attn_pig": aw_pig, "attn_comp": aw_comp, "attn_str": aw_str,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
			}
		return y


# ---------------------------------------------------------------------------
# Ablation Variant 2 — Gated Residual Query
# ---------------------------------------------------------------------------

class StructuredEncoderV1_GatedRes(StructuredEncoderV1):
	"""
	Ablation: replace the fixed residual concat with a per-head learnable
	scalar gate.

		head_input = [h_task,  sigmoid(gate) * h_res]

	Gates are initialised at -2.0 so sigmoid(-2) ≈ 0.12, i.e. residual
	contribution starts small and the model can learn to grow or suppress it.
	This lets us measure how much the residual query is actually *used*.

	Cw (water content) is treated independently: h_res is NOT concatenated
	for Cw; a dedicated head_cw maps only h_comp -> Cw.
	Prot and CBC still receive the gated residual via head_comp.
	"""

	def __init__(self, **kwargs):
		super().__init__(**kwargs)
		# scalar gates; sigmoid maps (-inf, +inf) -> (0, 1)
		self.gate_pig  = nn.Parameter(torch.full((), -2.0))
		self.gate_comp = nn.Parameter(torch.full((), -2.0))
		self.gate_str  = nn.Parameter(torch.full((), -2.0))
		# Cw has no residual: replace head_comp (3-out) with
		#   head_cw  (Cw alone,    d_model in,   1 out, no res)
		#   head_comp (Prot + CBC, d_model*2 in, 2 out, gated res)
		d_model      = kwargs.get('d_model', 128)
		head_dropout = kwargs.get('head_dropout', 0.1)
		self.head_cw   = RegressionHead(d_model,     1, dropout=head_dropout)
		self.head_comp = RegressionHead(d_model * 2, 2, dropout=head_dropout)

	def forward(self, x: torch.Tensor, return_aux: bool = False):
		(
			h_pig, h_comp, h_str, h_res,
			aw_pig, aw_comp, aw_str, aw_res,
			tokens_normed, tokens,
		) = self._encode(x)

		g_pig  = self.gate_pig .sigmoid()
		g_comp = self.gate_comp.sigmoid()
		g_str  = self.gate_str .sigmoid()

		y_pig  = self.head_pig (torch.cat([h_pig,  g_pig  * h_res], dim=1))
		y_cw   = self.head_cw  (h_comp)                                          # Cw: no residual
		y_rest = self.head_comp(torch.cat([h_comp, g_comp * h_res], dim=1))      # Prot + CBC
		y_comp = torch.cat([y_cw, y_rest], dim=1)
		y_str  = self.head_str (torch.cat([h_str,  g_str  * h_res], dim=1))

		y = torch.cat([y_str, y_pig, y_comp], dim=1)

		if return_aux:
			return {
				"traits": y,
				"h_pig": h_pig, "h_comp": h_comp, "h_str": h_str, "h_res": h_res,
				"attn_pig": aw_pig, "attn_comp": aw_comp, "attn_str": aw_str, "attn_res": aw_res,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
				"gate_pig":  g_pig .item(),
				"gate_comp": g_comp.item(),
				"gate_str":  g_str .item(),
			}
		return y


# ---------------------------------------------------------------------------
# Ablation Variant 3 — Soft Spectral Band Prior
# ---------------------------------------------------------------------------

class StructuredEncoderV1_SoftPrior(StructuredEncoderV1):
	"""
	Full residual-query encoder plus an optional soft spectral band prior loss.

	Physics-grounded attention priors:
	  q_pig  -> VIS  (tokens  0 : VIS_END=350)   [pigments absorb in visible]
	  q_str  -> NIR  (tokens  VIS_END : NIR_END)  [cell structure scatters NIR]
	  q_comp -> SWIR (tokens  NIR_END : 2001)     [Cw/Prot/CBC absorb in SWIR]

	Usage::
		y = model(x)                          # standard forward
		y, prior_loss = model(x, return_band_prior_loss=True)
		# scale and add to training loss:  loss = mse + lambda_bp * prior_loss

	prior_loss = (1 - frac_pig_in_VIS) + (1 - frac_str_in_NIR) + (1 - frac_comp_in_SWIR)
	Minimum = 0 (perfect focus), maximum = 3.

	Cw (water content) is treated independently: h_res is NOT concatenated
	for Cw; a dedicated head_cw maps only h_comp -> Cw.
	Prot and CBC still receive the full residual via head_comp.
	"""

	def __init__(self, **kwargs):
		super().__init__(**kwargs)
		# Cw has no residual: replace head_comp (3-out) with
		#   head_cw  (Cw alone,    d_model in,   1 out, no res)
		#   head_comp (Prot + CBC, d_model*2 in, 2 out, full res)
		d_model      = kwargs.get('d_model', 128)
		head_dropout = kwargs.get('head_dropout', 0.1)
		self.head_cw   = RegressionHead(d_model,     1, dropout=head_dropout)
		self.head_comp = RegressionHead(d_model * 2, 2, dropout=head_dropout)

	@staticmethod
	def _band_frac(aw: torch.Tensor, sl: slice) -> torch.Tensor:
		"""Mean fraction of attention weight in band ``sl`` across the batch."""
		if aw.dim() == 3:
			aw = aw.squeeze(1)            # [B, N_TOKENS]
		return aw[:, sl].sum(dim=-1).mean()

	def forward(
		self,
		x: torch.Tensor,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
	):
		(
			h_pig, h_comp, h_str, h_res,
			aw_pig, aw_comp, aw_str, aw_res,
			tokens_normed, tokens,
		) = self._encode(x)

		y_pig  = self.head_pig (torch.cat([h_pig,  h_res], dim=1))
		y_cw   = self.head_cw  (h_comp)                                      # Cw: no residual
		y_rest = self.head_comp(torch.cat([h_comp, h_res], dim=1))           # Prot + CBC
		y_comp = torch.cat([y_cw, y_rest], dim=1)
		y_str  = self.head_str (torch.cat([h_str,  h_res], dim=1))

		y = torch.cat([y_str, y_pig, y_comp], dim=1)

		prior_loss: torch.Tensor | None = None
		if return_band_prior_loss:
			vis  = slice(0,              self.VIS_END)
			nir  = slice(self.VIS_END,   self.NIR_END)
			swir = slice(self.NIR_END,   self.N_TOKENS)

			frac_pig  = self._band_frac(aw_pig,  vis)
			frac_str  = self._band_frac(aw_str,  nir)
			frac_comp = self._band_frac(aw_comp, swir)

			prior_loss = (1.0 - frac_pig) + (1.0 - frac_str) + (1.0 - frac_comp)

		aux = None
		if return_aux:
			aux = {
				"traits": y,
				"h_pig": h_pig, "h_comp": h_comp, "h_str": h_str, "h_res": h_res,
				"attn_pig": aw_pig, "attn_comp": aw_comp, "attn_str": aw_str, "attn_res": aw_res,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
			}

		if return_band_prior_loss:
			return (aux if return_aux else y), prior_loss
		return aux if return_aux else y


# ---------------------------------------------------------------------------
# V2 — Per-Trait Queries  (Stage 1: q_pig / q_comp / q_str → 8 trait queries)
# ---------------------------------------------------------------------------

class StructuredEncoderV2_TraitSpecific(nn.Module):
	"""
	Stage 1 of the AlphaFold-inspired refinement.

	Replaces the three group queries (q_pig / q_comp / q_str) with eight
	per-trait queries, one for each PROSPECT-PRO trait.

	Group → Trait mapping
	---------------------
	  q_pig  [Cab, Car, Anth, Brown] → q_Cab, q_Car, q_Anth, q_Brown
	  q_comp [Cw, Prot, CBC]         → q_Cw,  q_Prot, q_CBC
	  q_str  [N]                     → q_N

	Implementation
	--------------
	Each trait has its own independent MHA module with separate K/V projection
	matrices (``trait_attns``, a ModuleList of 8).  This is critical: a shared
	MHA would force all traits to project tokens into the same K/V subspace,
	limiting the model's ability to learn trait-specific spectral features
	(e.g. Cw water-absorption K/V vs. Cab red-edge K/V).  The per-trait query
	vectors are stored in ``trait_queries`` [1, 8, d_model] and indexed by i.

	Variants (``use_gated_res``)
	----------------------------
	  False (NoRes):    h_trait[i] → head_i(h_trait[i])
	  True  (GatedRes): a shared residual query adds global context; each
	                    trait gates its own residual contribution
	                    independently.  Gates are initialised to
	                    sigmoid(-2) ≈ 0.12 for most traits and
	                    sigmoid(-4) ≈ 0.018 for Cw, reflecting the
	                    NoRes-Cw experimental finding.

	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [B, 8]
	Trait index:   0   1    2    3     4      5    6     7
	"""

	TRAIT_NAMES = ["N", "Cab", "Car", "Anth", "Brown", "Cw", "Prot", "CBC"]
	N_TOKENS = 2001
	# Cw (index 5) starts with a much lower gate so residual is near-zero
	_GATE_INIT = [-2., -2., -2., -2., -2., -4., -2., -2.]
	# Stage 3: number of log-spaced distance buckets for pair bias
	N_PAIR_BINS = 32

	def __init__(
		self,
		d_model: int = 128,
		num_heads: int = 4,
		attn_dropout: float = 0.1,
		head_dropout: float = 0.1,
		sa_ffn_dim: int = 256,
		sa_dropout: float = 0.1,
		use_gated_res: bool = False,
		use_pair_bias: bool = False,
	):
		super().__init__()

		self.use_gated_res = use_gated_res
		self.use_pair_bias = use_pair_bias
		self.d_model = d_model

		# --- shared token encoder (same architecture as V1) ---
		self.input_proj = nn.Linear(1, d_model)
		self.pre_sa_norm = nn.LayerNorm(d_model)
		self.spec_sa = nn.TransformerEncoderLayer(
			d_model=d_model,
			nhead=num_heads,
			dim_feedforward=sa_ffn_dim,
			dropout=sa_dropout,
			activation="gelu",
			batch_first=True,
			norm_first=True,
		)
		self.pos_embed = nn.Parameter(torch.zeros(1, self.N_TOKENS, d_model))
		nn.init.trunc_normal_(self.pos_embed, std=0.02)

		# --- per-trait queries: [1, 8, d_model] ---
		self.trait_queries = nn.Parameter(torch.empty(1, 8, d_model))
		nn.init.trunc_normal_(self.trait_queries, std=0.02)

		# Independent MHA per trait — each has its own K/V projection matrices
		# so different traits can attend to different spectral subspaces.
		self.trait_attns = nn.ModuleList([
			nn.MultiheadAttention(
				embed_dim=d_model,
				num_heads=num_heads,
				dropout=attn_dropout,
				batch_first=True,
			)
			for _ in range(8)
		])
		# Per-trait LayerNorm (matches V1's per-group latent_norm_*)
		self.latent_norms = nn.ModuleList([
			nn.LayerNorm(d_model) for _ in range(8)
		])

		# --- optional shared residual query ---
		if use_gated_res:
			self.q_res = nn.Parameter(torch.empty(1, 1, d_model))
			nn.init.trunc_normal_(self.q_res, std=0.02)
			self.res_attn = nn.MultiheadAttention(
				embed_dim=d_model,
				num_heads=num_heads,
				dropout=attn_dropout,
				batch_first=True,
			)
			self.res_norm = nn.LayerNorm(d_model)
			# Per-trait scalar gates; Cw (index 5) starts near-zero
			self.trait_gates = nn.Parameter(torch.tensor(self._GATE_INIT))
			head_in = d_model * 2
		else:
			head_in = d_model

		# --- per-trait regression heads (each predicts 1 scalar) ---
		self.trait_heads = nn.ModuleList([
			RegressionHead(head_in, 1, dropout=head_dropout)
			for _ in range(8)
		])

		# --- Stage 2: per-trait soft band prior [8, 2001] ---
		# Registered as a non-trainable buffer so it moves with .to(device).
		self.register_buffer("band_prior", self._build_band_prior())

		# --- Stage 3: learnable pair-distance bias for spectral self-attention ---
		# pair_bias_log: [N_PAIR_BINS] learnable scalars, one per log-distance bucket.
		# Initialised to 0 so the model starts identical to V2 (no bias effect).
		# During forward, _dist_bins[i,j] indexes into pair_bias_log to produce
		# a [2001, 2001] additive bias passed as src_mask to spec_sa.
		if use_pair_bias:
			self.register_buffer("_dist_bins", self._build_dist_bins())
			self.pair_bias_log = nn.Parameter(
				torch.zeros(_N_PAIR_BINS), requires_grad=True
			)

	@staticmethod
	def _build_dist_bins() -> torch.Tensor:
		"""Delegate to module-level ``_build_pair_dist_bins``."""
		return _build_pair_dist_bins()

	@staticmethod
	def _build_band_prior() -> torch.Tensor:
		"""Return a [8, 2001] float32 mask of physically expected wavelength bands.

		Trait order: [N=0, Cab=1, Car=2, Anth=3, Brown=4, Cw=5, Prot=6, CBC=7]
		Wavelength:  index i  →  (400 + i) nm   (range 400–2400 nm)

		The mask is intentionally broad (not delta functions) to provide a soft
		guidance signal rather than a hard constraint.  Entries are 0 / 1;
		normalisation happens inside the loss computation.
		"""
		L = 2001
		prior = torch.zeros(8, L)

		def _fill(trait_idx: int, lo_nm: float, hi_nm: float) -> None:
			i0 = max(0, round(lo_nm - 400))
			i1 = min(L, round(hi_nm - 400) + 1)  # +1: include hi_nm
			prior[trait_idx, i0:i1] = 1.0

		# 0  N — NIR plateau (leaf structure)
		_fill(0, 700, 1300)

		# 1  Cab — blue absorption, red absorption, red-edge
		_fill(1, 430, 480)
		_fill(1, 640, 680)
		_fill(1, 700, 750)

		# 2  Car — blue-green visible (carotenoid absorption)
		_fill(2, 400, 550)

		# 3  Anth — green + red visible (anthocyanin)
		_fill(3, 500, 560)
		_fill(3, 600, 700)

		# 4  Brown — broad senescence-related visible
		_fill(4, 400, 700)

		# 5  Cw — liquid water absorption windows
		_fill(5,  940, 1000)   # ~970  nm
		_fill(5, 1160, 1260)   # ~1200 nm
		_fill(5, 1400, 1510)   # ~1450 nm
		_fill(5, 1880, 2010)   # ~1940 nm

		# 6  Prot — protein N–H combination bands (SWIR)
		_fill(6, 1480, 1600)   # ~1510–1570 nm
		_fill(6, 2040, 2180)   # ~2060–2130 nm
		_fill(6, 2220, 2360)   # ~2250–2310 nm

		# 7  CBC — cellulose / lignin / dry matter (SWIR)
		_fill(7, 1680, 1760)   # ~1710 nm lignin band
		_fill(7, 2000, 2120)   # ~2040–2100 nm
		_fill(7, 2200, 2400)   # ~2240–2380 nm

		return prior

	def forward(self, x: torch.Tensor, return_aux: bool = False,

				return_band_prior_loss: bool = False):
		"""
		Args:
			x                    : [B, 1, 2001]
			return_aux           : if True, return diagnostic dict instead of [B, 8]
			return_band_prior_loss: if True, also return a scalar band-prior loss
				``loss_band = mean_over_traits(1 - attention_mass_in_expected_band)``
				Range [0, 1].  Scale and add to training loss:
					``loss = mse + lambda_band * loss_band``
				Recommended lambda_band: 1e-4 – 1e-3.
				When True the method returns ``(y_or_aux, band_prior_loss)``.
		"""
		B = x.size(0)

		pad_mask = (x.squeeze(1) < 0)  # [B, 2001]
		x_clean = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

		# Token encoding
		tokens = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)
		# Stage 3: inject pair-distance bias into spectral self-attention
		if self.use_pair_bias:
			# _dist_bins: [N, N] int16 → index pair_bias_log → [N, N] float
			# tanh * scale: bounded in (-scale, scale), gradient always flows.
			# Prevents pair_bias_log from exploding and producing NaN in softmax.
			pair_attn_bias = self.pair_bias_log[self._dist_bins.long()].tanh() * 10.0  # [N, N]
			tokens_sa = self.spec_sa(
				tokens_normed,
				src_mask=pair_attn_bias,
				src_key_padding_mask=pad_mask,
			)
		else:
			tokens_sa = self.spec_sa(tokens_normed, src_key_padding_mask=pad_mask)

		# Per-trait independent cross-attention (each has its own K/V projection)
		h_list, aw_list = [], []
		for i in range(8):
			q_i = self.trait_queries[:, i:i+1, :].expand(B, -1, -1)  # [B, 1, D]
			h_i, aw_i = self.trait_attns[i](
				q_i, tokens_sa, tokens_sa, key_padding_mask=pad_mask
			)
			h_list.append(self.latent_norms[i](h_i.squeeze(1)))  # [B, D]
			aw_list.append(aw_i.squeeze(1))                       # [B, 2001]
		h_traits = torch.stack(h_list, dim=1)                   # [B, 8, D]
		aw_traits = torch.stack(aw_list, dim=1)                 # [B, 8, 2001]

		# Optional residual
		h_res, aw_res, gates = None, None, None
		if self.use_gated_res:
			q_res = self.q_res.expand(B, -1, -1)
			h_res, aw_res = self.res_attn(
				q_res, tokens_sa, tokens_sa, key_padding_mask=pad_mask
			)
			h_res = self.res_norm(h_res.squeeze(1))             # [B, D]
			gates = self.trait_gates.sigmoid()                  # [8]

		# Per-trait predictions
		trait_preds = []
		for i in range(8):
			h_t = h_traits[:, i, :]                             # [B, D]
			if self.use_gated_res:
				h_in = torch.cat([h_t, gates[i] * h_res], dim=1)
			else:
				h_in = h_t
			trait_preds.append(self.trait_heads[i](h_in))

		y = torch.cat(trait_preds, dim=1)                       # [B, 8]

		# --- Stage 2: soft band prior loss ---
		# aw_traits: [B, 8, 2001]  (head-averaged, sums to 1 along dim=-1)
		# band_prior: [8, 2001]  (0/1 mask, non-trainable buffer)
		band_loss: torch.Tensor | None = None
		if return_band_prior_loss:
			# attention mass inside expected band, per trait per sample: [B, 8]
			mass = (aw_traits * self.band_prior.unsqueeze(0)).sum(dim=-1)
			# mean over batch → [8], then mean over traits → scalar
			band_loss = (1.0 - mass.mean(dim=0)).mean()

		if return_aux:
			aux = {
				"traits": y,
				"h_traits": h_traits,       # [B, 8, D]
				"attn_traits": aw_traits,   # [B, 8, 2001]  (head-averaged)
				"tokens_pre_attn": tokens_normed,
				"tokens_with_pos": tokens,
			}
			if self.use_gated_res:
				aux.update({
					"h_res": h_res,
					"attn_res": aw_res,
					"trait_gates": {
						name: gates[i].item()
						for i, name in enumerate(self.TRAIT_NAMES)
					},
				})
			if return_band_prior_loss:
				aux["band_prior_loss"] = band_loss
				return aux, band_loss
			return aux
		if return_band_prior_loss:
			return y, band_loss
		return y


class StructuredEncoderV2_NoRes(StructuredEncoderV2_TraitSpecific):
	"""Convenience alias: per-trait queries, no residual (V2a / E1)."""
	def __init__(self, **kwargs):
		kwargs["use_gated_res"] = False
		kwargs["use_pair_bias"] = False
		super().__init__(**kwargs)


class StructuredEncoderV2_GatedRes(StructuredEncoderV2_TraitSpecific):
	"""Convenience alias: per-trait queries + per-trait gated residual (V2b / E2)."""
	def __init__(self, **kwargs):
		kwargs["use_gated_res"] = True
		kwargs["use_pair_bias"] = False
		super().__init__(**kwargs)


# ---------------------------------------------------------------------------
# V3 — Stage 3: Pair-Distance Bias Attention
# ---------------------------------------------------------------------------

class StructuredEncoderV3_NoRes(StructuredEncoderV2_TraitSpecific):
	"""
	Stage 3 (E4): per-trait independent MHA (V2) + pair-distance bias.

	The spectral self-attention score between token i and token j is:
		attn(i, j) = q_i · k_j / sqrt(d)  +  pair_bias_log[bucket(|i-j|)]

	32 log-spaced distance buckets cover 0–2000 nm.  ``pair_bias_log`` starts
	at zero so the model is identical to V2_NoRes at initialisation.
	"""
	def __init__(self, **kwargs):
		kwargs["use_gated_res"] = False
		kwargs["use_pair_bias"] = True
		super().__init__(**kwargs)


class StructuredEncoderV3_GatedRes(StructuredEncoderV1_GatedRes):
	"""
	Stage 3 + GatedRes using V1 group structure (E4b):
	q_pig / q_comp / q_str + pair-distance bias on spec_sa.

	Inherits V1's group MHA (pig/str/comp), which empirically outperforms
	the V2 per-trait MHA in the GatedRes setting.  Cw still has no residual
	(inherited from V1_GatedRes).

	Supports ``return_band_prior_loss=True`` (group-level prior, same physics
	as V1_SoftPrior: pig→VIS, str→NIR, comp→SWIR).
	"""
	def __init__(self, **kwargs):
		kwargs["use_pair_bias"] = True
		super().__init__(**kwargs)

	def forward(
		self,
		x: torch.Tensor,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
	):
		(
			h_pig, h_comp, h_str, h_res,
			aw_pig, aw_comp, aw_str, aw_res,
			tokens_normed, tokens,
		) = self._encode(x)

		g_pig  = self.gate_pig .sigmoid()
		g_comp = self.gate_comp.sigmoid()
		g_str  = self.gate_str .sigmoid()

		y_pig  = self.head_pig (torch.cat([h_pig,  g_pig  * h_res], dim=1))
		y_cw   = self.head_cw  (h_comp)                                      # Cw: no residual
		y_rest = self.head_comp(torch.cat([h_comp, g_comp * h_res], dim=1))  # Prot + CBC
		y_comp = torch.cat([y_cw, y_rest], dim=1)
		y_str  = self.head_str (torch.cat([h_str,  g_str  * h_res], dim=1))
		y = torch.cat([y_str, y_pig, y_comp], dim=1)

		prior_loss: torch.Tensor | None = None
		if return_band_prior_loss:
			# Group-level band prior (same physics as V1_SoftPrior)
			vis  = slice(0,            self.VIS_END)
			nir  = slice(self.VIS_END, self.NIR_END)
			swir = slice(self.NIR_END, self.N_TOKENS)

			def _frac(aw: torch.Tensor, sl: slice) -> torch.Tensor:
				a = aw.squeeze(1) if aw.dim() == 3 else aw
				return a[:, sl].sum(dim=-1).mean()

			prior_loss = (
				(1.0 - _frac(aw_pig,  vis))
				+ (1.0 - _frac(aw_str,  nir))
				+ (1.0 - _frac(aw_comp, swir))
			)

		if return_aux:
			aux = {
				"traits": y,
				"h_pig": h_pig, "h_comp": h_comp, "h_str": h_str, "h_res": h_res,
				"attn_pig": aw_pig, "attn_comp": aw_comp, "attn_str": aw_str, "attn_res": aw_res,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
				"gate_pig": g_pig.item(), "gate_comp": g_comp.item(), "gate_str": g_str.item(),
			}
			if return_band_prior_loss:
				return aux, prior_loss
			return aux
		if return_band_prior_loss:
			return y, prior_loss
		return y


# ---------------------------------------------------------------------------
# V4 — SpecMotifContext: sample-adaptive CNN motif pair relation
# ---------------------------------------------------------------------------

class SpecMotifContext(nn.Module):
	"""Sample-adaptive spectral motif context for V4 encoders.

	Detects local spectral motifs via CNN, compresses to representative groups,
	models group-level interactions via self-attention, then interpolates back
	to full resolution and adds as a gated residual to the token sequence.

	This replaces the static wavelength-distance bin approach of V3, making
	the pair relation *sample-adaptive* (driven by actual reflectance patterns
	rather than fixed wavelength distances) and avoiding src_mask NaN
	instability.

	Args:
		d_model     : token embedding dimension (default 128)
		n_motifs    : CNN output channels / motif detectors (default 16)
		n_groups    : number of spectral groups after pooling (default 40)
		n_tokens    : spectral sequence length (default 2001)
		num_heads   : heads for group self-attention (default 4)
		attn_dropout: dropout in group_sa (default 0.1)
	"""

	def __init__(
		self,
		d_model: int = 128,
		n_motifs: int = 16,
		n_groups: int = 80,
		n_tokens: int = 2001,
		num_heads: int = 4,
		attn_dropout: float = 0.1,
	):
		super().__init__()
		self.n_tokens = n_tokens
		self.n_motifs = n_motifs
		# Physical-window slices over 2001-band spectrum (400–2400 nm, index = wl – 400)
		# W0 VIS         400– 749 nm → [   0, 350)
		# W1 NIR         750–1299 nm → [ 350, 900)
		# W2 water-1450 1400–1500 nm → [1000,1101)
		# W3 water-1940 1850–1950 nm → [1450,1551)
		# W4 SWIR       1300–2400 nm → [ 900,2001)
		# Finer windows for Stage 1b counterfactual SMC alignment.
		self._window_slices: list[tuple[int, int]] = [
			(0,    150),   # W0: VIS blue/green 400-549 nm
			(150,  350),   # W1: VIS red-edge   550-749 nm
			(350,  900),   # W2: NIR plateau    750-1299 nm
			(1000, 1101),  # W3: water 1450     1400-1500 nm
			(1450, 1551),  # W4: water 1940     1850-1950 nm
			(1650, 1780),  # W5: protein SWIR   2050-2179 nm
			(1780, 1900),  # W6: cellulose SWIR 2180-2299 nm
			(1900, 2001),  # W7: late SWIR      2300-2400 nm
		]

		# Local motif detection: broad kernel followed by depthwise refinement
		self.motif_cnn = nn.Sequential(
			nn.Conv1d(1, n_motifs, kernel_size=51, padding=25),
			nn.GELU(),
			nn.Conv1d(n_motifs, n_motifs, kernel_size=11, padding=5, groups=n_motifs),
			nn.GELU(),
		)
		# 新增：处理残差光谱的独立 CNN（与 motif_cnn 结构相同，权重独立）
		self.residual_cnn = nn.Sequential(
			nn.Conv1d(1, n_motifs, kernel_size=51, padding=25),
			nn.GELU(),
			nn.Conv1d(n_motifs, n_motifs, kernel_size=11, padding=5, groups=n_motifs),
			nn.GELU(),
		)

		# Compress 2001 → n_groups representative wavelength groups
		self.group_pool = nn.AdaptiveAvgPool1d(n_groups)

		# Project motif features to d_model
		self.group_proj = nn.Linear(n_motifs, d_model)
		self.group_norm = nn.LayerNorm(d_model)

		# Group-level self-attention: model interactions between spectral groups
		self.group_sa = nn.MultiheadAttention(
			embed_dim=d_model,
			num_heads=num_heads,
			dropout=attn_dropout,
			batch_first=True,
		)

		# Project context back and apply LayerNorm
		self.ctx_proj = nn.Linear(d_model, d_model)
		self.ctx_norm = nn.LayerNorm(d_model)

		# Learnable scalar gate; sigmoid(-4) ≈ 0.018 so context starts near-zero.
		# The model can grow it toward 0 / positive if motif context proves useful.
		self.ctx_gate = nn.Parameter(torch.full((), -4.0))
		# 初始化 -6.0 → sigmoid ≈ 0.002，Stage 1 时残差几乎不贡献
		self.res_gate = nn.Parameter(torch.full((), -6.0))

	def forward(
		self,
		x_clean: torch.Tensor,
		tokens: torch.Tensor,
		pad_mask: torch.Tensor | None = None,
		r_residual: torch.Tensor | None = None,
		return_motif_aux: bool = False,
	) -> torch.Tensor | tuple[torch.Tensor, dict]:
		"""
		Args:
			x_clean : [B, 1, 2001]  zero-filled spectral input (no -1 padding)
			tokens  : [B, 2001, D]  token sequence (call BEFORE spec_sa so motif
			                         context shapes the attention Q/K/V)
			pad_mask: [B, 2001] bool, True = padding position.  When supplied,
			          pooling weights are re-normalised over valid positions only,
			          preventing zero-padded wavelengths (e.g. Gitelson 400-800 nm)
			          from diluting group means.
		Returns:
			[B, 2001, D]  tokens augmented with gated motif context
		"""
		# Detect local spectral motifs
		motifs = self.motif_cnn(x_clean)                             # [B, n_motifs, 2001]
		if r_residual is not None:
			motifs = motifs + self.res_gate.sigmoid() * self.residual_cnn(r_residual)

		# Zero out padded positions before pooling so that padding values do not
		# contribute to group means.  Full re-normalisation by valid_frac was tried
		# but amplified CNN boundary noise at valid/invalid edges (e.g. Gitelson),
		# leading to worse convergence.  Simple zero-fill is preferred.
		if pad_mask is not None:
			motifs = motifs.masked_fill(pad_mask.unsqueeze(1), 0.0)  # zero out padding
		pooled = self.group_pool(motifs).transpose(1, 2)             # [B, n_groups, n_motifs]

		# Project to d_model and normalise
		g = self.group_norm(self.group_proj(pooled))                 # [B, n_groups, D]

		# Model group-to-group interactions
		g_out, _ = self.group_sa(g, g, g)                           # [B, n_groups, D]

		# Upsample back to full sequence length
		ctx = F.interpolate(
			g_out.transpose(1, 2),                                   # [B, D, n_groups]
			size=self.n_tokens,
			mode='linear',
			align_corners=False,
		)                                                             # [B, D, 2001]

		# Project, normalise, and apply gated residual
		ctx = self.ctx_norm(self.ctx_proj(ctx.transpose(1, 2)))      # [B, 2001, D]
		tokens_out = tokens + self.ctx_gate.sigmoid() * ctx

		if not return_motif_aux:
			return tokens_out

		# ---- motif_window_mass ------------------------------------------------
		# Compute per-motif activation mass inside each physical window.
		# motifs is the post-pad-mask CNN output: zero in padded bands, so
		# spectra with limited wavelength coverage naturally get near-zero mass
		# in uncovered windows — physically correct behaviour.
		mp = motifs.abs()                                                # [B, M, 2001]
		_wm = [mp[:, :, s:e].mean(dim=-1) for s, e in self._window_slices]
		motif_window_mass = torch.stack(_wm, dim=-1)                    # [B, M, W]
		motif_window_prob = motif_window_mass / (
			motif_window_mass.sum(dim=-1, keepdim=True) + 1e-8
		)                                                                # [B, M, W]
		return tokens_out, {
			"motif_profile":     motifs,                    # [B, M, 2001]
			"motif_energy":      mp.amax(dim=-1),           # [B, M]
			"motif_window_mass": motif_window_mass,         # [B, M, W]
			"motif_window_prob": motif_window_prob,         # [B, M, W]
			"group_states":      g_out,                     # [B, n_groups, D]
		}


class StructuredEncoderV4_NoRes(StructuredEncoderV2_TraitSpecific):
	"""V4: per-trait queries + sample-adaptive SpecMotifContext (no residual query).

	Replaces V3's static wavelength-distance pair bias with a CNN-based motif
	context module that produces sample-adaptive token relationships driven by
	the actual reflectance spectrum.  No src_mask is used, eliminating the NaN
	instability observed in V3.

	Architecture::

		SpecMotifContext (CNN → group pool → group SA → interpolate → gated add)
		→ spec_sa (motif-conditioned self-attention)
		→ per-trait cross-attention (8 independent MHAs)
		→ per-trait regression heads

	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [B, 8]
	"""

	def __init__(self, **kwargs):
		kwargs["use_gated_res"] = False
		kwargs["use_pair_bias"] = False
		d_model      = kwargs.get("d_model", 128)
		num_heads    = kwargs.get("num_heads", 4)
		attn_dropout = kwargs.get("attn_dropout", 0.1)
		super().__init__(**kwargs)
		self.motif_ctx = SpecMotifContext(
			d_model=d_model,
			num_heads=num_heads,
			attn_dropout=attn_dropout,
		)

	def forward(
		self,
		x: torch.Tensor,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
	):
		B = x.size(0)

		pad_mask = (x.squeeze(1) < 0)                                # [B, 2001]
		x_clean  = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

		# Token encoding
		tokens        = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)

		# Sample-adaptive motif context injected BEFORE spec_sa so that
		# motif relations shape the attention Q/K/V computation.
		tokens_normed = self.motif_ctx(x_clean, tokens_normed, pad_mask=pad_mask)

		tokens_sa     = self.spec_sa(tokens_normed, src_key_padding_mask=pad_mask)

		# Per-trait independent cross-attention (each has its own K/V projection)
		h_list, aw_list = [], []
		for i in range(8):
			q_i = self.trait_queries[:, i:i+1, :].expand(B, -1, -1)  # [B, 1, D]
			h_i, aw_i = self.trait_attns[i](
				q_i, tokens_sa, tokens_sa, key_padding_mask=pad_mask
			)
			h_list.append(self.latent_norms[i](h_i.squeeze(1)))       # [B, D]
			aw_list.append(aw_i.squeeze(1))                            # [B, 2001]
		h_traits  = torch.stack(h_list,  dim=1)                       # [B, 8, D]
		aw_traits = torch.stack(aw_list, dim=1)                       # [B, 8, 2001]

		# Per-trait predictions (no residual in NoRes variant)
		trait_preds = []
		for i in range(8):
			trait_preds.append(self.trait_heads[i](h_traits[:, i, :]))
		y = torch.cat(trait_preds, dim=1)                             # [B, 8]

		# Soft band prior loss
		band_loss: torch.Tensor | None = None
		if return_band_prior_loss:
			mass      = (aw_traits * self.band_prior.unsqueeze(0)).sum(dim=-1)
			band_loss = (1.0 - mass.mean(dim=0)).mean()

		if return_aux:
			aux = {
				"traits": y,
				"h_traits": h_traits,
				"attn_traits": aw_traits,
				"tokens_pre_attn": tokens_normed,
				"tokens_with_pos": tokens,
			}
			if return_band_prior_loss:
				aux["band_prior_loss"] = band_loss
				return aux, band_loss
			return aux
		if return_band_prior_loss:
			return y, band_loss
		return y


class StructuredEncoderV4_GatedRes(StructuredEncoderV1_GatedRes):
	"""V4: V1 group queries + gated residual + sample-adaptive SpecMotifContext.

	Inherits V1_GatedRes (q_pig / q_comp / q_str group structure with per-head
	gates and Cw-no-residual design) and injects SpecMotifContext into the token
	encoding path.  No src_mask, no pair_bias_log.

	Architecture::

		SpecMotifContext (CNN → group pool → group SA → interpolate → gated add)
		→ spec_sa (motif-conditioned self-attention)
		→ group cross-attention (pig / comp / str / res)
		→ gated regression heads

	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [B, 8]
	"""

	def __init__(self, **kwargs):
		kwargs["use_pair_bias"] = False
		d_model      = kwargs.get("d_model", 128)
		num_heads    = kwargs.get("num_heads", 4)
		attn_dropout = kwargs.get("attn_dropout", 0.1)
		super().__init__(**kwargs)
		self.motif_ctx = SpecMotifContext(
			d_model=d_model,
			num_heads=num_heads,
			attn_dropout=attn_dropout,
		)

	def _encode(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None):
		"""Override V1._encode to inject motif context before spec_sa."""
		batch_size = x.size(0)

		if pad_mask is None:
			pad_mask = (x.squeeze(1) < 0)                             # [B, 2001]
		x_clean = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

		tokens        = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)

		# Sample-adaptive motif context injected BEFORE spec_sa so that
		# motif relations shape the attention Q/K/V computation.
		tokens_normed = self.motif_ctx(x_clean, tokens_normed, pad_mask=pad_mask)

		tokens_sa     = self.spec_sa(tokens_normed, src_key_padding_mask=pad_mask)

		q_pig  = self.q_pig .expand(batch_size, -1, -1)
		q_comp = self.q_comp.expand(batch_size, -1, -1)
		q_str  = self.q_str .expand(batch_size, -1, -1)
		q_res  = self.q_res .expand(batch_size, -1, -1)

		h_pig,  aw_pig  = self.attn_pig (q_pig,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_comp, aw_comp = self.attn_comp(q_comp, tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_str,  aw_str  = self.attn_str (q_str,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)
		h_res,  aw_res  = self.attn_res (q_res,  tokens_sa, tokens_sa, key_padding_mask=pad_mask)

		h_pig  = self.latent_norm_pig (h_pig .squeeze(1))
		h_comp = self.latent_norm_comp(h_comp.squeeze(1))
		h_str  = self.latent_norm_str (h_str .squeeze(1))
		h_res  = self.latent_norm_res (h_res .squeeze(1))

		return (
			h_pig, h_comp, h_str, h_res,
			aw_pig, aw_comp, aw_str, aw_res,
			tokens_normed, tokens,
		)

	def forward(
		self,
		x: torch.Tensor,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
	):
		(
			h_pig, h_comp, h_str, h_res,
			aw_pig, aw_comp, aw_str, aw_res,
			tokens_normed, tokens,
		) = self._encode(x)

		g_pig  = self.gate_pig .sigmoid()
		g_comp = self.gate_comp.sigmoid()
		g_str  = self.gate_str .sigmoid()

		y_pig  = self.head_pig (torch.cat([h_pig,  g_pig  * h_res], dim=1))
		y_cw   = self.head_cw  (h_comp)                                      # Cw: no residual
		y_rest = self.head_comp(torch.cat([h_comp, g_comp * h_res], dim=1))  # Prot + CBC
		y_comp = torch.cat([y_cw, y_rest], dim=1)
		y_str  = self.head_str (torch.cat([h_str,  g_str  * h_res], dim=1))
		y = torch.cat([y_str, y_pig, y_comp], dim=1)

		prior_loss: torch.Tensor | None = None
		if return_band_prior_loss:
			vis  = slice(0,            self.VIS_END)
			nir  = slice(self.VIS_END, self.NIR_END)
			swir = slice(self.NIR_END, self.N_TOKENS)

			def _frac(aw: torch.Tensor, sl: slice) -> torch.Tensor:
				a = aw.squeeze(1) if aw.dim() == 3 else aw
				return a[:, sl].sum(dim=-1).mean()

			prior_loss = (
				(1.0 - _frac(aw_pig,  vis))
				+ (1.0 - _frac(aw_str,  nir))
				+ (1.0 - _frac(aw_comp, swir))
			)

		if return_aux:
			aux = {
				"traits": y,
				"h_pig": h_pig, "h_comp": h_comp, "h_str": h_str, "h_res": h_res,
				"attn_pig": aw_pig, "attn_comp": aw_comp, "attn_str": aw_str, "attn_res": aw_res,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
				"gate_pig": g_pig.item(), "gate_comp": g_comp.item(), "gate_str": g_str.item(),
			}
			if return_band_prior_loss:
				return aux, prior_loss
			return aux
		if return_band_prior_loss:
			return y, prior_loss
		return y


# ---------------------------------------------------------------------------
# V5 — CwSplit: dedicated Cw query with independent MHA and gated residual
# ---------------------------------------------------------------------------

class StructuredEncoderV5_CwSplit(StructuredEncoderV4_GatedRes):
	"""V5: V4_GatedRes + dedicated Cw query (independent K/V MHA) + gate_cw.

	Key change from V4_GatedRes:
	  - q_comp group now predicts only Prot+CBC (head_comp, 2 out, gated res)
	  - New q_cw with independent K/V MHA → h_cw → head_cw (1 out, gate_cw residual)
	  - gate_cw initialised at -6 (sigmoid≈0.0025) so residual starts near-zero
	  - Band prior (when return_band_prior_loss=True):
	      pig  → VIS  (unchanged)
	      str  → NIR  (unchanged)
	      cw   → Cw narrow water absorption windows (940/1200/1450/1940 nm)
	      comp → SWIR (Prot/CBC; decoupled from Cw)

	Motivation: in V4_GatedRes, h_comp is a "group compromise" attending for
	Cw+Prot+CBC simultaneously.  Adding comp→SWIR band prior hurts Cw because
	the broad-SWIR focus conflicts with Cw's narrow water absorption windows.
	By giving Cw its own dedicated query + narrowband prior, both Cw and
	Prot/CBC can be guided independently.

	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [B, 8]
	"""

	# Cw narrow water absorption windows (nm)
	_CW_WINDOWS = [
		(940,  1000),   # ~970  nm
		(1160, 1260),   # ~1200 nm
		(1400, 1510),   # ~1450 nm
		(1880, 2010),   # ~1940 nm
	]

	def __init__(self, **kwargs):
		super().__init__(**kwargs)
		d_model      = kwargs.get('d_model', 128)
		num_heads    = kwargs.get('num_heads', 4)
		attn_dropout = kwargs.get('attn_dropout', 0.1)
		head_dropout = kwargs.get('head_dropout', 0.1)

		# Dedicated Cw query + MHA with own K/V projection
		self.q_cw           = nn.Parameter(torch.empty(1, 1, d_model))
		nn.init.trunc_normal_(self.q_cw, std=0.02)
		self.attn_cw        = nn.MultiheadAttention(
			embed_dim=d_model, num_heads=num_heads,
			dropout=attn_dropout, batch_first=True,
		)
		self.latent_norm_cw = nn.LayerNorm(d_model)

		# Cw residual gate: near-zero init, model decides whether to use h_res
		self.gate_cw = nn.Parameter(torch.full((), -6.0))

		# Replace head_cw: now d_model*2 input (h_cw + gated h_res)
		self.head_cw = RegressionHead(d_model * 2, 1, dropout=head_dropout)

		# Cw narrow-band mask: [2001] float32, 1.0 inside water absorption windows
		self.register_buffer('_cw_band_mask', self._build_cw_mask())

	@classmethod
	def _build_cw_mask(cls) -> torch.Tensor:
		"""Return [2001] float32 mask with 1.0 at Cw water absorption windows."""
		mask = torch.zeros(2001)
		for lo_nm, hi_nm in cls._CW_WINDOWS:
			i0 = max(0, lo_nm - 400)
			i1 = min(2001, hi_nm - 400 + 1)
			mask[i0:i1] = 1.0
		return mask

	def forward(
		self,
		x: torch.Tensor,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
		r_residual: torch.Tensor | None = None,
	):
		B = x.size(0)
		pad_mask = (x.squeeze(1) < 0)                                # [B, 2001]
		x_clean  = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

		# Token encoding (inlined from V4_GatedRes._encode so tokens_sa is accessible)
		tokens        = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)
		tokens_normed = self.motif_ctx(x_clean, tokens_normed, pad_mask=pad_mask,
		                               r_residual=r_residual)
		tokens_sa     = self.spec_sa(tokens_normed, src_key_padding_mask=pad_mask)

		# Group cross-attentions (existing)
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

		y_pig  = self.head_pig (torch.cat([h_pig,  g_pig  * h_res], dim=1))
		y_cw   = self.head_cw  (torch.cat([h_cw,   g_cw   * h_res], dim=1))  # own query + gate
		y_rest = self.head_comp(torch.cat([h_comp, g_comp * h_res], dim=1))   # Prot + CBC
		y_comp = torch.cat([y_cw, y_rest], dim=1)
		y_str  = self.head_str (torch.cat([h_str,  g_str  * h_res], dim=1))
		y = torch.cat([y_str, y_pig, y_comp], dim=1)

		prior_loss: torch.Tensor | None = None
		if return_band_prior_loss:
			vis  = slice(0,            self.VIS_END)
			nir  = slice(self.VIS_END, self.NIR_END)
			swir = slice(self.NIR_END, self.N_TOKENS)

			def _frac(aw: torch.Tensor, sl: slice) -> torch.Tensor:
				a = aw.squeeze(1) if aw.dim() == 3 else aw
				return a[:, sl].sum(dim=-1).mean()

			def _frac_mask(aw: torch.Tensor) -> torch.Tensor:
				"""Attention mass inside Cw water absorption windows."""
				a = aw.squeeze(1) if aw.dim() == 3 else aw
				return (a * self._cw_band_mask.unsqueeze(0)).sum(dim=-1).mean()

			prior_loss = (
				(1.0 - _frac(aw_pig,  vis))         # pig  → VIS
				+ (1.0 - _frac(aw_str,  nir))        # str  → NIR
				+ (1.0 - _frac_mask(aw_cw))          # cw   → water windows
				+ (1.0 - _frac(aw_comp, swir))        # comp → SWIR (Prot+CBC)
			)

		if return_aux:
			aux = {
				"traits": y,
				"h_pig": h_pig, "h_comp": h_comp, "h_str": h_str,
				"h_res": h_res, "h_cw": h_cw,
				"attn_pig": aw_pig, "attn_comp": aw_comp, "attn_str": aw_str,
				"attn_res": aw_res, "attn_cw": aw_cw,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
				"gate_pig": g_pig.item(), "gate_comp": g_comp.item(),
				"gate_str": g_str.item(), "gate_cw": g_cw.item(),
			}
			if return_band_prior_loss:
				return aux, prior_loss
			return aux
		if return_band_prior_loss:
			return y, prior_loss
		return y



# ---------------------------------------------------------------------------
# V6 — CarSplit: dedicated Car query split from the pig group
# ---------------------------------------------------------------------------

class StructuredEncoderV6_CarSplit(StructuredEncoderV5_CwSplit):
	"""V6: V5_CwSplit + dedicated Car query split from the pig group.

	Key changes from V5_CwSplit:
	  - q_pig group now predicts only Cab+Anth+Brown (head_pig: 3 out)
	  - New q_car with independent K/V MHA → h_car → head_car (1 out, gate_car)
	  - gate_car initialised at -6 (sigmoid≈0.0025)
	  - Band prior (when return_band_prior_loss=True): 5 terms
	      pig  → VIS  (Cab+Anth+Brown; 400–700 nm)
	      car  → blue-green 450–520 nm (Car absorption window)
	      str  → NIR  (unchanged)
	      cw   → water absorption windows (unchanged)
	      comp → SWIR (unchanged)

	Motivation: in V5_CwSplit, q_pig attends jointly for Cab, Car, Anth, and
	Brown.  Car's narrow 450–520 nm signal is dominated by Cab's broad 400–700 nm
	absorption.  Giving Car its own dedicated query + narrowband prior lets it
	focus on the blue-green differential independently of Cab.

	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [B, 8]
	"""

	# Car blue-green absorption window (nm)
	_CAR_WINDOWS = [(450, 520)]

	def __init__(self, **kwargs):
		super().__init__(**kwargs)
		d_model      = kwargs.get('d_model', 128)
		num_heads    = kwargs.get('num_heads', 4)
		attn_dropout = kwargs.get('attn_dropout', 0.1)
		head_dropout = kwargs.get('head_dropout', 0.1)

		# Dedicated Car query + MHA with own K/V projection
		self.q_car           = nn.Parameter(torch.empty(1, 1, d_model))
		nn.init.trunc_normal_(self.q_car, std=0.02)
		self.attn_car        = nn.MultiheadAttention(
			embed_dim=d_model, num_heads=num_heads,
			dropout=attn_dropout, batch_first=True,
		)
		self.latent_norm_car = nn.LayerNorm(d_model)

		# Car residual gate: near-zero init
		self.gate_car = nn.Parameter(torch.full((), -6.0))

		# Replace head_pig: now 3 outputs (Cab, Anth, Brown) — Car split out
		self.head_pig = RegressionHead(d_model * 2, 3, dropout=head_dropout)

		# Car-specific head (1 output)
		self.head_car = RegressionHead(d_model * 2, 1, dropout=head_dropout)

		# Car narrow-band mask: [2001] float32
		self.register_buffer('_car_band_mask', self._build_car_mask())

	@classmethod
	def _build_car_mask(cls) -> torch.Tensor:
		"""Return [2001] float32 mask for Car blue-green window."""
		mask = torch.zeros(2001)
		for lo_nm, hi_nm in cls._CAR_WINDOWS:
			i0 = max(0, lo_nm - 400)
			i1 = min(2001, hi_nm - 400 + 1)
			mask[i0:i1] = 1.0
		return mask

	def forward(
		self,
		x: torch.Tensor,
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

		# head_pig: [Cab, Anth, Brown]; head_car: [Car]
		y_pig_3 = self.head_pig(torch.cat([h_pig,  g_pig  * h_res], dim=1))  # [B, 3]
		y_car   = self.head_car(torch.cat([h_car,  g_car  * h_res], dim=1))  # [B, 1]
		y_cw    = self.head_cw (torch.cat([h_cw,   g_cw   * h_res], dim=1))  # [B, 1]
		y_rest  = self.head_comp(torch.cat([h_comp, g_comp * h_res], dim=1)) # [B, 2]
		y_str   = self.head_str (torch.cat([h_str,  g_str  * h_res], dim=1)) # [B, 1]

		# Reassemble: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC]
		y = torch.cat([
			y_str,            # N          [B, 1]
			y_pig_3[:, 0:1],  # Cab        [B, 1]
			y_car,            # Car        [B, 1]
			y_pig_3[:, 1:3],  # Anth, Brown[B, 2]
			y_cw,             # Cw         [B, 1]
			y_rest,           # Prot, CBC  [B, 2]
		], dim=1)  # [B, 8]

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
				"traits": y,
				"h_pig": h_pig,  "h_comp": h_comp, "h_str": h_str,
				"h_res": h_res,  "h_cw": h_cw,     "h_car": h_car,
				"attn_pig": aw_pig, "attn_comp": aw_comp, "attn_str": aw_str,
				"attn_res": aw_res, "attn_cw": aw_cw,     "attn_car": aw_car,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
				"gate_pig": g_pig.item(), "gate_comp": g_comp.item(),
				"gate_str": g_str.item(), "gate_cw": g_cw.item(), "gate_car": g_car.item(),
			}
			if return_band_prior_loss:
				return aux, prior_loss
			return aux
		if return_band_prior_loss:
			return y, prior_loss
		return y


# ---------------------------------------------------------------------------
# V7 — CarCab: V5_CwSplit + sequential pigment head (Car conditioned on Cab)
# ---------------------------------------------------------------------------

class StructuredEncoderV7_CarCab(StructuredEncoderV5_CwSplit):
	"""V7: V5_CwSplit + sequential pigment head (Car conditioned on Cab).

	Key changes from V5_CwSplit:
	  - q_pig is SHARED (unchanged from V5), still attends for all pigments
	  - head_pig (4-out) replaced by two sequential regression heads:
	      head_pig_main: d_model*2   -> 3  (predicts Cab, Anth, Brown)
	      head_car:      d_model*2+1 -> 1  (predicts Car | h_pig_in + y_Cab.detach())
	  - .detach() on y_Cab prevents Car loss gradient from corrupting
	    the h_pig representation already optimised for Cab

	Motivation: in V5_CwSplit, Car is trained jointly with Cab/Anth/Brown
	via shared q_pig.  Car has weak rank signal (QGRAD rho~0.37) while Cab
	is strong (rho~0.90+).  Conditioning Car on Cab (with detach) lets the
	network learn the Cab->Car residual correction while keeping the Cab
	representation stable.

	Band prior (unchanged from V5): pig -> VIS (400-700 nm).

	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [B, 8]
	"""

	def __init__(self, **kwargs):
		super().__init__(**kwargs)
		d_model      = kwargs.get('d_model', 128)
		head_dropout = kwargs.get('head_dropout', 0.1)

		# Replace V5's head_pig (4 outputs) with two sequential heads
		del self.head_pig
		self.head_pig_main = RegressionHead(d_model * 2,     3, dropout=head_dropout)  # Cab, Anth, Brown
		self.head_car      = RegressionHead(d_model * 2 + 1, 1, dropout=head_dropout)  # Car | y_Cab

	def forward(
		self,
		x: torch.Tensor,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
		r_residual: torch.Tensor | None = None,
	):
		B = x.size(0)
		pad_mask = (x.squeeze(1) < 0)
		x_clean  = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

		tokens        = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)
		tokens_normed = self.motif_ctx(x_clean, tokens_normed, pad_mask=pad_mask,
		                               r_residual=r_residual)
		tokens_sa     = self.spec_sa(tokens_normed, src_key_padding_mask=pad_mask)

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

		# Sequential pigment head: Cab/Anth/Brown first, then Car conditioned on Cab
		h_pig_in         = torch.cat([h_pig, g_pig * h_res], dim=1)          # [B, d_model*2]
		y_cab_anth_brown = self.head_pig_main(h_pig_in)                       # [B, 3]
		y_car            = self.head_car(
			torch.cat([h_pig_in, y_cab_anth_brown[:, 0:1].detach()], dim=1)
		)                                                                     # [B, 1]
		y_pig = torch.cat([
			y_cab_anth_brown[:, 0:1],  # Cab
			y_car,                      # Car
			y_cab_anth_brown[:, 1:3],  # Anth, Brown
		], dim=1)                                                             # [B, 4]

		y_cw   = self.head_cw  (torch.cat([h_cw,   g_cw   * h_res], dim=1))  # [B, 1]
		y_rest = self.head_comp(torch.cat([h_comp, g_comp * h_res], dim=1))   # [B, 2]
		y_comp = torch.cat([y_cw, y_rest], dim=1)
		y_str  = self.head_str (torch.cat([h_str,  g_str  * h_res], dim=1))
		y = torch.cat([y_str, y_pig, y_comp], dim=1)                          # [B, 8]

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
				(1.0 - _frac(aw_pig,  vis))         # pig  -> VIS
				+ (1.0 - _frac(aw_str,  nir))        # str  -> NIR
				+ (1.0 - _frac_mask(aw_cw))          # cw   -> water windows
				+ (1.0 - _frac(aw_comp, swir))        # comp -> SWIR
			)

		if return_aux:
			aux = {
				"traits": y,
				"h_pig": h_pig, "h_comp": h_comp, "h_str": h_str,
				"h_res": h_res, "h_cw": h_cw,
				"attn_pig": aw_pig, "attn_comp": aw_comp, "attn_str": aw_str,
				"attn_res": aw_res, "attn_cw": aw_cw,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
				"gate_pig": g_pig.item(), "gate_comp": g_comp.item(),
				"gate_str": g_str.item(), "gate_cw": g_cw.item(),
				"y_cab_anth_brown": y_cab_anth_brown,
			}
			if return_band_prior_loss:
				return aux, prior_loss
			return aux
		if return_band_prior_loss:
			return y, prior_loss
		return y


# ---------------------------------------------------------------------------
# V8 — CarPigRes: Car = pig-latent baseline (logit) + gated q_car residual (logit)
# ---------------------------------------------------------------------------

class StructuredEncoderV8_CarPigRes(StructuredEncoderV5_CwSplit):
	"""V8: V5_CwSplit + Car = pig-latent baseline + dedicated q_car residual.

	Key changes from V7_CarCab:
	  - car_base comes from h_pig_in via car_base_proj (Linear -> logit, latent space).
	    This replaces V7's y_Cab.detach() baseline (trait space, wrong domain).
	  - Dedicated q_car with independent K/V MHA produces delta_car_logit.
	  - y_car = Sigmoid(car_base_proj(h_pig_in) + gate_car * car_res_proj(h_car_in))
	  - gate_car init -6.0: sigmoid(-6) ~0.002 so pig baseline dominates at init.
	  - head_pig now outputs 3 traits (Cab, Anth, Brown) -- Car moved out.
	  - Single token stream: all queries attend to motif-conditioned tokens.

	Rationale:
	  h_pig_in already captures the Cab-dominated pigment signal. Using it to
	  derive a Car logit baseline means Car starts from 'expected Car given the
	  dominant pigment context', while q_car only needs to learn the residual
	  contrast signal that h_pig cannot explain. Working in logit space (before
	  sigmoid) keeps Car in [0, 1] without clamping.

	Band prior (unchanged from V5): pig->VIS, str->NIR, cw->water windows, comp->SWIR.

	Output order: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC] -> [B, 8]
	"""

	def __init__(self, **kwargs):
		super().__init__(**kwargs)
		d_model      = kwargs.get('d_model', 128)
		num_heads    = kwargs.get('num_heads', 4)
		attn_dropout = kwargs.get('attn_dropout', 0.1)
		head_dropout = kwargs.get('head_dropout', 0.1)

		# Dedicated Car query + MHA with own K/V projection
		self.q_car           = nn.Parameter(torch.empty(1, 1, d_model))
		nn.init.trunc_normal_(self.q_car, std=0.02)
		self.attn_car        = nn.MultiheadAttention(
			embed_dim=d_model, num_heads=num_heads,
			dropout=attn_dropout, batch_first=True,
		)
		self.latent_norm_car = nn.LayerNorm(d_model)

		# Car baseline: linear projection from h_pig_in (latent logit, no sigmoid).
		# Sigmoid applied once after adding delta_car_logit.
		self.car_base_proj = nn.Linear(d_model * 2, 1)

		# Car residual: from h_car + h_res (latent logit, no sigmoid).
		# Entire residual contribution is gated by gate_car (near-zero at init).
		self.car_res_proj = nn.Linear(d_model * 2, 1)

		# gate_car: sigmoid(-6) ~0.002 -> residual near-zero at init.
		self.gate_car = nn.Parameter(torch.full((), -6.0))

		# Replace head_pig: 4 -> 3 outputs (Cab, Anth, Brown -- Car split out).
		self.head_pig = RegressionHead(d_model * 2, 3, dropout=head_dropout)

	def forward(
		self,
		x: torch.Tensor,
		return_aux: bool = False,
		return_band_prior_loss: bool = False,
		r_residual: torch.Tensor | None = None,
	):
		B = x.size(0)
		pad_mask = (x.squeeze(1) < 0)
		x_clean  = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

		tokens        = self.input_proj(x_clean.transpose(1, 2)) + self.pos_embed
		tokens_normed = self.pre_sa_norm(tokens)
		tokens_normed = self.motif_ctx(x_clean, tokens_normed, pad_mask=pad_mask,
		                               r_residual=r_residual)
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

		# Shared pig latent: used for Cab/Anth/Brown head AND Car baseline
		h_pig_in = torch.cat([h_pig, g_pig * h_res], dim=1)            # [B, d*2]

		# Car: pig-latent baseline (logit) + gated Car-specific residual (logit)
		h_car_in        = torch.cat([h_car, h_res], dim=1)             # [B, d*2]
		car_base_logit  = self.car_base_proj(h_pig_in)                 # [B, 1]
		delta_car_logit = self.car_res_proj(h_car_in)                  # [B, 1]
		y_car           = torch.sigmoid(car_base_logit + g_car * delta_car_logit)  # [B, 1]

		# Remaining pig traits (3 out: Cab, Anth, Brown)
		y_pig_3 = self.head_pig(h_pig_in)                              # [B, 3]

		y_cw   = self.head_cw  (torch.cat([h_cw,   g_cw   * h_res], dim=1))  # [B, 1]
		y_rest = self.head_comp(torch.cat([h_comp, g_comp * h_res], dim=1))   # [B, 2]
		y_str  = self.head_str (torch.cat([h_str,  g_str  * h_res], dim=1))   # [B, 1]

		# Reassemble: [N, Cab, Car, Anth, Brown, Cw, Prot, CBC]
		y = torch.cat([
			y_str,            # N           [B, 1]
			y_pig_3[:, 0:1],  # Cab         [B, 1]
			y_car,            # Car         [B, 1]
			y_pig_3[:, 1:3],  # Anth, Brown [B, 2]
			y_cw,             # Cw          [B, 1]
			y_rest,           # Prot, CBC   [B, 2]
		], dim=1)  # [B, 8]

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
				(1.0 - _frac(aw_pig,  vis))         # pig  -> VIS
				+ (1.0 - _frac(aw_str,  nir))        # str  -> NIR
				+ (1.0 - _frac_mask(aw_cw))          # cw   -> water windows
				+ (1.0 - _frac(aw_comp, swir))        # comp -> SWIR
			)

		if return_aux:
			aux = {
				"traits": y,
				"h_pig": h_pig,  "h_comp": h_comp, "h_str": h_str,
				"h_res": h_res,  "h_cw": h_cw,     "h_car": h_car,
				"attn_pig": aw_pig, "attn_comp": aw_comp, "attn_str": aw_str,
				"attn_res": aw_res, "attn_cw": aw_cw,     "attn_car": aw_car,
				"tokens_pre_attn": tokens_normed, "tokens_with_pos": tokens,
				"gate_pig": g_pig.item(), "gate_comp": g_comp.item(),
				"gate_str": g_str.item(), "gate_cw": g_cw.item(), "gate_car": g_car.item(),
				"car_base_logit": car_base_logit, "delta_car_logit": delta_car_logit,
			}
			if return_band_prior_loss:
				return aux, prior_loss
			return aux
		if return_band_prior_loss:
			return y, prior_loss
		return y


__all__ = [
	"Tensor",
	"RegressionHead",
	"StructuredEncoderV1",
	"StructuredEncoderV1_NoRes",
	"StructuredEncoderV1_GatedRes",
	"StructuredEncoderV1_SoftPrior",
	"EncoderSA",
	"StructuredEncoderV2_TraitSpecific",
	"StructuredEncoderV2_NoRes",
	"StructuredEncoderV2_GatedRes",
	"StructuredEncoderV3_NoRes",
	"StructuredEncoderV3_GatedRes",
	"SpecMotifContext",
	"StructuredEncoderV4_NoRes",
	"StructuredEncoderV4_GatedRes",
	"StructuredEncoderV5_CwSplit",
	"StructuredEncoderV6_CarSplit",
	"StructuredEncoderV7_CarCab",
	"StructuredEncoderV8_CarPigRes",
]

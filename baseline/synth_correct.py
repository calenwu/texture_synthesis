from __future__ import annotations
import math
from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray
from imageio.v3 import imwrite, imread

kernel: NDArray[np.float32] = (
	np.array(
		[
			[1, 4, 6, 4, 1],
			[4, 16, 24, 16, 4],
			[6, 24, 36, 24, 6],
			[4, 16, 24, 16, 4],
			[1, 4, 6, 4, 1],
		],
		dtype=np.float32,
	)
	/ 256.0
)

neighborhood: List[Tuple[int, int]] = [
	(i, j)
	for i in range(-2, 1)
	for j in range(-2, 3)
	if (i < 0 or (i == 0 and j < 0))
]
upper_neighborhood: List[Tuple[int, int]] = [(i, j) for i in range(-1, 2) for j in range(-1, 2)]

def _convolve_channel(img2d: NDArray[np.float32]) -> NDArray[np.float32]:
	kh, kw = kernel.shape
	ph, pw = kh // 2, kw // 2
	padded = np.pad(img2d, ((ph, ph), (pw, pw)), mode="reflect")
	shape = (*img2d.shape, kh, kw)
	strides = (*padded.strides, *padded.strides)
	windows = np.lib.stride_tricks.as_strided(padded, shape, strides)
	return np.einsum("ijkl,kl->ij", windows, kernel, optimize=True)


def gaussian_blur(img: NDArray[np.float32]) -> NDArray[np.float32]:
	if img.ndim == 2:
		img = img[..., None]
	out = np.empty_like(img)
	for c in range(img.shape[2]):
		out[:, :, c] = _convolve_channel(img[:, :, c])
	return out


def build_gaussian_pyramid(img: NDArray[np.float32], levels: int) -> List[NDArray[np.float32]]:
	pyr = [img]
	cur = img
	for _ in range(1, levels):
		cur = gaussian_blur(cur)[::2, ::2]
		pyr.append(cur)
	return pyr

def _wrap(shape: Tuple[int, int], x: int, y: int) -> Tuple[int, int]:
	h, w = shape
	return x % h, y % w


def build_neigh(pyr: List[NDArray[np.float32]], lvl: int, x: int, y: int) -> NDArray[np.float32]:
	img = pyr[lvl]
	vec: List[np.float32] = []
	for di, dj in neighborhood:
		xi, yj = _wrap(img.shape[:2], x + di, y + dj)
		vec.append(img[xi, yj])
	if lvl + 1 < len(pyr):
		par = pyr[lvl + 1]
		px, py = _wrap(par.shape[:2], x // 2, y // 2)
		for di, dj in upper_neighborhood:
			xi, yj = _wrap(par.shape[:2], px + di, py + dj)
			vec.append(par[xi, yj])
	return np.concatenate(vec)

def precompute_neigh(pyr: List[NDArray[np.float32]]):
	vecs, vals = [], []
	for lvl, img in enumerate(pyr):
		h, w, c = img.shape
		vlen = build_neigh(pyr, lvl, 0, 0).shape[0]
		lvl_vecs = np.empty((h * w, vlen), np.float32)
		lvl_vals = img.reshape(-1, c)
		k = 0
		for i in range(h):
			for j in range(w):
				lvl_vecs[k] = build_neigh(pyr, lvl, i, j)
				k += 1
		vecs.append(lvl_vecs)
		vals.append(lvl_vals)
	return vecs, vals

def synthesize_texture(
	exemplar: NDArray[np.uint8],
	out_size: int = 256,
	levels: int | None = None,
	seed: int | None = None,
	noise: NDArray[np.uint8] | None = None,
	verbose: bool = True,
) -> Tuple[NDArray[np.uint8], NDArray[np.uint8]]:
	"""Return (texture, noise) - both uint8."""

	rng = np.random.default_rng(seed)
	ex = exemplar.astype(np.float32)
	if ex.ndim == 2:
		ex = ex[..., None]

	if levels is None:
		levels = max(1, int(math.floor(math.log2(out_size / 8))))

	if verbose:
		print(f"Building exemplar pyramid (L={levels}) …")
	Ga = build_gaussian_pyramid(ex, levels)

	if noise is None:
		noise = (rng.random((out_size, out_size, ex.shape[2])) * 255).astype(np.uint8)
	Is0 = noise.astype(np.float32)
	Gs = build_gaussian_pyramid(Is0, levels)

	if verbose:
		print("Pre-computing exemplar neighbourhoods …")
	ex_vecs, ex_vals = precompute_neigh(Ga)

	# synthesis loop
	for lvl in reversed(range(levels)):
		img_s = Gs[lvl]
		h, w, _ = img_s.shape
		if verbose:
			print(f"Level {lvl}: {h}x{w}")
		for i in range(h):
			for j in range(w):
				ns = build_neigh(Gs, lvl, i, j)
				d = ex_vecs[lvl] - ns
				dist = np.einsum("ij,ij->i", d, d, optimize=True)
				best = int(np.argmin(dist))
				img_s[i, j] = ex_vals[lvl][best]
		if lvl:
			up = np.repeat(np.repeat(img_s, 2, axis=0), 2, axis=1)[: Gs[lvl-1].shape[0], : Gs[lvl-1].shape[1]]
			Gs[lvl-1] = gaussian_blur(up)

	tex = np.clip(Gs[0].round(), 0, 255).astype(np.uint8)
	return tex, noise

if __name__ == "__main__":
	import imageio.v3 as iio, numpy as np

	size   = 128
	levels = 5
	seed   = 0
	input  = "paper.png"
	output = "output.png"
	noise_file = "init_noise.png"

	tex = iio.imread(input, pilmode="RGBA")

	try:
		reuse_noise = imread(noise_file).astype(np.uint8)
		print("Loaded existing noise for reproducible run.")
	except FileNotFoundError:
		reuse_noise = None

	out, used_noise = synthesize_texture(tex, size, levels, seed,
										noise=reuse_noise)

	# Save outputs
	imwrite(output, out)
	imwrite(noise_file, used_noise.astype(np.uint8))
	print("saved", output, "and noise", noise_file)

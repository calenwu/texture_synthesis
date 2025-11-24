#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#include "stb_image.hpp"
#include "stb_image_write.h"

namespace george {

struct image_t {
	int width  = 0;
	int height = 0;
	int channels = 0;
	double* data = nullptr;
};

struct padded_image_t {
	int width  = 0;
	int height = 0;
	int channels = 0;
	int padding = 0;
	double* data = nullptr;
};

struct pyramid_t {
	int levels = 0;
	image_t* images = nullptr;
};

static constexpr size_t K = 5;
static constexpr size_t P = K / 2;
static constexpr double kernel[K][K] = {
	{1. / 256., 4. / 256., 6. / 256., 4. / 256., 1. / 256.},
	{4. / 256.,16. / 256.,24. / 256.,16. / 256., 4. / 256.},
	{6. / 256.,24. / 256.,36. / 256.,24. / 256., 6. / 256.},
	{4. / 256.,16. / 256.,24. / 256.,16. / 256., 4. / 256.},
	{1. / 256., 4. / 256., 6. / 256., 4. / 256., 1. / 256.}
};

constexpr int NEIGH_COUNT = 12;
constexpr int UPPER_COUNT = 9;
static const int neigh_dx[NEIGH_COUNT] {
	-2,-2,-2,-2,-2, 
	-1,-1,-1,-1,-1, 
	0, 0
};
static const int neigh_dy[NEIGH_COUNT] {
	-2,-1, 0, 1, 2,
	-2,-1, 0, 1, 2, 
	-2, -1
};
static const int upper_dx[UPPER_COUNT] {
	-1,-1,-1,
	0, 0, 0,
	1, 1, 1
};
static const int upper_dy[UPPER_COUNT] {
	-1, 0, 1,
	-1, 0, 1,
	-1, 0, 1
};

void read_image(const char* filename, image_t& image) {
	int w, h, c;
	unsigned char* raw = stbi_load(filename, &w, &h, &c, 0);
	if (!raw) {
		std::fprintf(stderr, "Failed to load image %s\n", filename);
		std::exit(EXIT_FAILURE);
	}
	image.width  = w;
	image.height = h;
	image.channels = c;
	image.data = static_cast<double*>(std::malloc(static_cast<std::size_t>(w) * h * c * sizeof(double)));

	for (int pix = 0; pix < w * h; ++pix) {
		for (int ch = 0; ch < c; ++ch) {
			image.data[static_cast<std::size_t>(ch) * w * h + pix] = static_cast<double>(raw[pix * c + ch]);
		}
	}
	stbi_image_free(raw);
}

inline int reflect(int v, int max) {
	if (v < 0) {
		return -v;
	}
	if (v >= max) {
		return 2 * max - v - 2;
	}
	return v;
}

void pad_image(const image_t& src, padded_image_t& dst) {
	dst.width = src.width + 2 * P;
	dst.height = src.height + 2 * P;
	dst.channels = src.channels;
	dst.padding = P;
	dst.data = static_cast<double*>(malloc(dst.width * dst.height * dst.channels * sizeof(double)));

	const int W = src.width, H = src.height;

	for (size_t c = 0; c < src.channels; ++c) {
		const size_t plane_src = c * W * H;
		const size_t plane_dst = c * dst.width * dst.height;
		for (size_t y = 0; y < dst.height; ++y) {
			for (size_t x = 0; x < dst.width; ++x) {
				int yy = reflect(y - P, H);
				int xx = reflect(x - P, W);
				dst.data[plane_dst + y * dst.width + x] = src.data[plane_src + yy * W + xx];
			}
		}
	}
}

void gaussian_blur(const image_t& src, image_t& dst) {
	padded_image_t pad;
	pad_image(src, pad);

	dst.width  = src.width;
	dst.height = src.height;
	dst.channels = src.channels;
	dst.data = static_cast<double*>(malloc(dst.width * dst.height * dst.channels * sizeof(double)));

	const int P = pad.padding;
	const int W = src.width, H = src.height, C = src.channels;
	const int Wp = pad.width, Hp = pad.height;

	for (size_t c = 0; c < C; ++c) {
		const size_t plane_p = c * Wp * Hp;
		const size_t plane_o = c * W * H;
		for (size_t y = 0; y < H; ++y) {
			for (size_t x = 0; x < W; ++x) {
				double sum = 0.0;
				for (size_t ky = 0; ky < K; ++ky) {
					int yy = y + ky;
					for (size_t kx = 0; kx < K; ++kx) {
						int xx = x + kx;
						sum += pad.data[plane_p + yy * Wp + xx] * kernel[ky][kx];
					}
				}
				dst.data[plane_o + y * W + x] = sum;
			}
		}
	}
	std::free(pad.data);
}

void downsample(const image_t& src, image_t& dst) {
	dst.width = src.width / 2;
	dst.height = src.height / 2;
	dst.channels = src.channels;
	dst.data = static_cast<double*>(malloc(dst.width * dst.height * dst.channels * sizeof(double)));

	const int W  = src.width;
	const int C  = src.channels;

	for (int c = 0; c < C; ++c) {
		const size_t plane_src = c * W * src.height;
		const size_t plane_dst = c * dst.width * dst.height;
		for (int y = 0; y < dst.height; ++y) {
			for (int x = 0; x < dst.width; ++x) {
				dst.data[plane_dst + y * dst.width + x] = src.data[plane_src + 2 * y * W + 2 * x];
			}
		}
	}
}

void build_pyramid(const image_t& src, int levels, pyramid_t& pyr) {
	pyr.levels = levels;
	pyr.images = static_cast<image_t*>(malloc(levels * sizeof(image_t)));
	pyr.images[0] = src;

	for (int l = 1; l < levels; ++l) {
		image_t blurred;
		gaussian_blur(pyr.images[l - 1], blurred);

		downsample(blurred, pyr.images[l]);
		std::free(blurred.data);
	}
}

inline int wrap(int v, int max) {
	int r = v % max;
	return r < 0 ? r + max : r;
}

// returns freshly malloc'd vector; caller frees
double* build_neigh_vector(const pyramid_t& pyr, int lvl, int x, int y, int& out_len) {
	const image_t& img = pyr.images[lvl];
	const int H = img.height, W = img.width, C = img.channels;

	const int upper_cnt = (lvl + 1 < pyr.levels) ? UPPER_COUNT : 0;
	const int tot = (NEIGH_COUNT + upper_cnt) * C;
	double* vec = static_cast<double*>(malloc(tot * sizeof(double)));
	int idx = 0;

	for (int k = 0; k < NEIGH_COUNT; ++k) {
		int xi = wrap(x + neigh_dx[k], H);
		int yj = wrap(y + neigh_dy[k], W);
		for (int c = 0; c < C; ++c) {
			vec[idx++] = img.data[c * H * W + xi * W + yj];
		}
	}

	if (upper_cnt) {
		const image_t& par = pyr.images[lvl + 1];
		const int HP = par.height, WP = par.width;
		int px = wrap(x / 2, HP);
		int py = wrap(y / 2, WP);
		for (int k = 0; k < upper_cnt; ++k) {
			int xi = wrap(px + upper_dx[k], HP);
			int yj = wrap(py + upper_dy[k], WP);
			for (int c = 0; c < C; ++c) {
				vec[idx++] = par.data[c * HP * WP + xi * WP + yj];
			}
		}
	}

	out_len = tot;
	return vec;
}

struct precomp_t {
	double** vecs = nullptr;	// [lvl][pix * vlen] (stores the neighbourhood vectors)
	double** vals = nullptr;	// [lvl][C * pix]  (planar, stores the pixel colors)
	int* vlen = nullptr;			// per level (length of one neighbourhood vector)
	int* counts = nullptr;		// per level (number of pixels)
	int levels = 0;
};

// This is kinda optimized so that we allocate a big chunk of memory continuously
void precompute_neigh(const pyramid_t& ex, precomp_t& pc) {
	const int L = ex.levels;
	pc.levels	= L;
	pc.vecs		= static_cast<double**>(malloc(L * sizeof(double*)));
	pc.vals   = static_cast<double**>(malloc(L * sizeof(double*)));
	pc.vlen   = static_cast<int*>(malloc(L * sizeof(int)));
	pc.counts = static_cast<int*>(malloc(L * sizeof(int)));

	for (int lvl = 0; lvl < L; ++lvl) {
		const image_t& img = ex.images[lvl];
		const int H = img.height, W = img.width, C = img.channels;
		const int pix = H * W;

    int len_tmp;
		double* tmp = build_neigh_vector(ex, lvl, 0, 0, len_tmp);
		pc.vlen[lvl] = len_tmp;
		std::free(tmp);

		pc.counts[lvl] = pix;
		pc.vecs[lvl] = static_cast<double*>(malloc(pix * len_tmp * sizeof(double)));
		pc.vals[lvl] = static_cast<double*>(malloc(pix * C * sizeof(double)));

		std::memcpy(pc.vals[lvl], img.data, pix * C * sizeof(double));

		for (int idx = 0; idx < pix; ++idx) {
			int i = idx / W, j = idx % W;
			int len;
			double* v = build_neigh_vector(ex, lvl, i, j, len);
			std::memcpy(&pc.vecs[lvl][idx * len], v, len * sizeof(double));
			std::free(v);
		}
	}
}

void synthesize_texture(pyramid_t& syn, const precomp_t& ex_pc) {
	const int L = syn.levels;

	for (int lvl = L - 1; lvl >= 0; --lvl) {
		image_t& img_s = syn.images[lvl];
		const int H = img_s.height, W = img_s.width, C = img_s.channels;
		const int pix_syn = H * W;

		const int pix_ex  = ex_pc.counts[lvl];
		const int vlen    = ex_pc.vlen[lvl];
		const double* ex_vecs = ex_pc.vecs[lvl];
		const double* ex_vals = ex_pc.vals[lvl];


		for (int idx = 0; idx < pix_syn; ++idx) {
			const int i = idx / W, j = idx % W;
			int len;
			double* ns = build_neigh_vector(syn, lvl, i, j, len);

			double best_d = 1e308;
			int best = 0;
			for (int k = 0; k < pix_ex; ++k) {
				const double* ev = &ex_vecs[k * vlen];
				double d = 0.0;
				for (int m = 0; m < vlen; ++m) {
					const double df = ev[m] - ns[m];
					d += df * df;
				}
				if (d < best_d) { best_d = d; best = k; }
			}

			for (int c = 0; c < C; ++c) {
				img_s.data[c * pix_syn + idx] = ex_vals[c * pix_ex + best];
			}

			std::free(ns);
		}

		if (lvl > 0) {
			image_t up; // nearest‑neighbour ×2
			up.width  = syn.images[lvl - 1].width;
			up.height = syn.images[lvl - 1].height;
			up.channels = C;
			up.data = static_cast<double*>(malloc(up.width * up.height * C * sizeof(double)));

			for (int c = 0; c < C; ++c) {
				const double* src_plane = &img_s.data[c * H * W];
				double* dst_plane = &up.data[c * up.width * up.height];
				for (int y = 0; y < up.height; ++y) {
					for (int x = 0; x < up.width; ++x) {
						dst_plane[y * up.width + x] = src_plane[(y / 2) * W + (x / 2)];
					}
				}
			}
			image_t blurred;
			gaussian_blur(up, blurred);
			std::free(up.data);

			std::free(syn.images[lvl - 1].data);
			syn.images[lvl - 1].data = blurred.data;
		}
	}		
}

void run_demo(
	const char* exemplar_file,
	const char* noise_file,
	const char* out_file,
	int out_size = 128,
	int levels   = 5
) {

	image_t exemplar, noise;
	read_image(exemplar_file, exemplar);
	read_image(noise_file,    noise);

	// build exemplar pyramid (no modifications after this)
	pyramid_t pyr_ex;
	build_pyramid(exemplar, levels, pyr_ex);

	// build synthetic pyramid starting from the given noise
	pyramid_t pyr_syn;
	build_pyramid(noise, levels, pyr_syn);

	// pre‑compute exemplar neighbourhoods once
	precomp_t ex_pc;
	precompute_neigh(pyr_ex, ex_pc);

	// main synthesis loop
	synthesize_texture(pyr_syn, ex_pc);

	// export final texture (level‑0)
	const image_t& out = pyr_syn.images[0];
	const int W = out.width, H = out.height, C = out.channels;
	auto* png = static_cast<unsigned char*>(std::malloc(static_cast<std::size_t>(W) * H * C));
	for (int pix = 0; pix < W * H; ++pix) {
		for (int c = 0; c < C; ++c) {
			double v = out.data[c * W * H + pix];
			int iv = static_cast<int>(std::lround(v));
			iv = iv < 0 ? 0 : (iv > 255 ? 255 : iv);
			png[pix * C + c] = static_cast<unsigned char>(iv);
		}
	}
	if (!stbi_write_png(out_file, W, H, C, png, W * C)) {
		std::fprintf(stderr, "Failed to write %s\n", out_file);
	}
	std::free(png);
	std::printf("Saved synthesized texture to %s\n", out_file);
}

} // namespace george

int main() {
	george::run_demo(
		"/Users/georgye/Documents/repos/ethz/team62/baseline/paper.png",
		"/Users/georgye/Documents/repos/ethz/team62/baseline/init_noise.png",
		"synthesized.png"
	);
	return 0;
}

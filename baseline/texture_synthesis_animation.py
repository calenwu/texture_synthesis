# fast_texture_synthesis_walkthrough.py
# -------------------------------------------------------------
# Visual walkthrough of pyramid-based texture-synthesis 
# algorithm, closely following
# https://github.com/Dspil/texture_synthesis/blob/master/synth.py
# (only a few cosmetic tweaks so it fits nicely into a Manim
# animation and runs fast enough for a demo – e.g. we keep the
# image very small).
# -------------------------------------------------------------
from __future__ import annotations

from manim import *  # Manim CE ≥ v0.18.0
import numpy as np
from PIL import Image
from typing import Dict, Tuple, List
import os
import pickle

# -----------------------------------------------------------------------------
# 0.  Low-level helpers (I/O, drawing)
# -----------------------------------------------------------------------------

def load_grayscale(path: str, *, max_size: int = 64) -> np.ndarray:
    """Load *path* as 8-bit grayscale and, if necessary, down-scale
    so that the longest side is *max_size* px. Returns an ``int32``
    array so we can do arithmetic without wrapping.
    """
    img = Image.open(path).convert("L")
    if max(img.size) > max_size:
        # isotropic down-scale with Lanczos filter
        ratio = max_size / max(img.size)
        img = img.resize(tuple(int(s * ratio) for s in img.size), Image.LANCZOS)
    return np.asarray(img, dtype=np.int32)

def save_synthesis_cache(syn_pyr: List[np.ndarray], mapping: Dict[Tuple[int, int, int], Tuple[int, int]], cache_path: str):
    """Save synthesis results to cache file."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump((syn_pyr, mapping), f)

def load_synthesis_cache(cache_path: str) -> Tuple[List[np.ndarray], Dict[Tuple[int, int, int], Tuple[int, int]]]:
    """Load synthesis results from cache file."""
    with open(cache_path, 'rb') as f:
        return pickle.load(f)

class FastTextureSynthesisWalkthrough(Scene):
    """A short, self-contained animation that explains the multi-
    resolution (pyramid-based) texture-synthesis routine while
    it is *actually* running under the hood.

    Keep the source image tiny so the algorithm finishes in a few
    seconds – otherwise the Manim render will drag on.
    """

    # ------------------------------------------------------------------
    # 1.  Parameters / colours / neighbourhoods
    # ------------------------------------------------------------------
    CONFIG = {
        "pyramid_levels": 4,          # L0, L1, L2, L3 (coarsest)
        "noise_opacity": 0.6,
        "col_example": BLUE_E,        # original texture / atlas
        "col_synth": GREEN_A,         # synthesised output (target)
        "col_best": BLUE_B,           # best-match patch colour
        "col_best_center": GOLD,
        "col_query": RED,             # query patch on synth side
        "col_query_center": GOLD,  
    }

    # Gaussian 5×5 kernel (normalised)
    _KERNEL = (1 / 256) * np.array(
        [
            [1,  4,  6,  4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1,  4,  6,  4, 1],
        ],
        dtype=np.float32,
    )

    # Relative offsets that make up the *causal* 5×5 neighbourhood on the
    # *current* level (no centre and no future pixels) …
    _NEIGH_SIZE = 5
    _UP_NEIGH_SIZE = 3
    _NEIGH = None
    _UP_NEIGH = None

    @classmethod
    def _init_neighbourhoods(cls):
        """Initialize the neighbourhood offset lists."""
        cls._NEIGH = [
            (i, j)
            for i in range(-cls._NEIGH_SIZE // 2 + 1, 0)
            for j in range(-cls._NEIGH_SIZE // 2 + 1, cls._NEIGH_SIZE // 2 + 1)
        ] + [
            (0, j) for j in range(-cls._NEIGH_SIZE // 2 + 1, 0)
        ]

        cls._UP_NEIGH = [
            (i, j)
            for i in range(-cls._UP_NEIGH_SIZE // 2 + 1, cls._UP_NEIGH_SIZE // 2 + 1)
            for j in range(-cls._UP_NEIGH_SIZE // 2 + 1, cls._UP_NEIGH_SIZE // 2 + 1)
        ]

    def __init__(self):
        super().__init__()
        self._init_neighbourhoods()

    # ------------------------------------------------------------------
    # 2.  Core algorithm – 100 % compatible with synth.py (just split
    #     into a few tiny helpers and store a *mapping* so we can
    #     highlight the best-match correspondence in the animation).
    # ------------------------------------------------------------------

    @staticmethod
    def _gaussian_pyramid(img: np.ndarray, levels: int) -> List[np.ndarray]:
        """Build Gaussian pyramid exactly like in **synth.py** using an
        FFT-based convolution + 2× down-sampling after every blur step.
        """
        pyr = [img]
        for _ in range(levels - 1):
            # (wrap-around boundary so that indices work with % operator)
            blurred = np.fft.ifft2(
                np.fft.fft2(pyr[-1]) * np.fft.fft2(FastTextureSynthesisWalkthrough._KERNEL, s=pyr[-1].shape)
            ).real
            pyr.append(blurred[::2, ::2].astype(np.int32))
        return pyr

    @classmethod
    def _build_neighbourhood(cls, G: List[np.ndarray], L: int, x: int, y: int) -> np.ndarray:
        pix = [G[L][(x + i) % G[L].shape[0], (y + j) % G[L].shape[1]] for i, j in cls._NEIGH]
        if L < len(G) - 1:
            # add parent-level context
            pix += [G[L + 1][(x // 2 + i) % G[L + 1].shape[0], (y // 2 + j) % G[L + 1].shape[1]]
                    for i, j in cls._UP_NEIGH]
        return np.array(pix, dtype=np.int32)

    @staticmethod
    def _match_cost(na: np.ndarray, ns: np.ndarray) -> int:
        return int(((na - ns) ** 2).sum())

    @classmethod
    def _find_best_match(
        cls,
        Ga: List[np.ndarray],
        Gs: List[np.ndarray],
        L: int,
        xs: int,
        ys: int,
    ) -> Tuple[int, int]:
        """Exhaustive search (same as synth.py). Returns *atlas* coords."""
        ns = cls._build_neighbourhood(Gs, L, xs, ys)
        best = (0, 0)
        best_cost = np.iinfo(np.int32).max
        for xa in range(Ga[L].shape[0]):
            for ya in range(Ga[L].shape[1]):
                na = cls._build_neighbourhood(Ga, L, xa, ya)
                c = cls._match_cost(na, ns)
                if c < best_cost:
                    best_cost = c
                    best = (xa, ya)
        return best

    @classmethod
    def _texture_synthesis(
        cls,
        Ia: np.ndarray,
        pyramid_levels: int,
    ) -> Tuple[List[np.ndarray], Dict[Tuple[int, int, int], Tuple[int, int]]]:
        """Full multiresolution synthesis, returns *both* the synthesized
        pyramid *and* a lookup dict that maps a synth pixel (L, x, y)
        to the coordinates (xa, ya) of its best match in the example.
        """
        # initialise Is with white noise, then build pyramids
        Is = np.random.randint(0, 255, Ia.shape, dtype=np.int32)
        Gs = cls._gaussian_pyramid(Is, pyramid_levels)
        Ga = cls._gaussian_pyramid(Ia, pyramid_levels)

        # mapping so that the animation can draw the blue square later on
        mapping: Dict[Tuple[int, int, int], Tuple[int, int]] = {}

        # iterate pyramid from coarse (pyramid_levels-1) to finest (0)
        for L in range(pyramid_levels - 1, -1, -1):
            for xs in range(Gs[L].shape[0]):
                for ys in range(Gs[L].shape[1]):
                    xa, ya = cls._find_best_match(Ga, Gs, L, xs, ys)
                    Gs[L][xs, ys] = Ga[L][xa, ya]
                    mapping[(L, xs, ys)] = (xa, ya)
            # up-sample current level and overwrite the *known* pixels in
            # the next-finer level so that subsequent synthesis has a
            # sensible starting point (this is what makes it *tree*-structured)
            if L > 0:
                up = np.repeat(np.repeat(Gs[L], 2, axis=0), 2, axis=1)
                Gs[L - 1][: up.shape[0], : up.shape[1]] = up[: Gs[L - 1].shape[0], : Gs[L - 1].shape[1]]

        return Gs, mapping

    # ------------------------------------------------------------------
    # 3.  Manim helpers (drawing squares at pixel positions, etc.)
    # ------------------------------------------------------------------

    @staticmethod
    def _square_at(arr_im: ImageMobject, row: int, col: int, *, size: int = 3, color=YELLOW) -> Mobject:
        """Return an *un-added* ``Square`` centred on *(row, col)* of
        ``arr_im`` (which *must* be an ``ImageMobject`` placed in the
        scene). *size* is the square's half-side length in **pixels** –
        for clarity, choose an odd number like 3 or 5.
        """
        h_px, w_px = arr_im.pixel_array.shape[:2]
        dh = arr_im.height / h_px
        dw = arr_im.width / w_px
        x0 = arr_im.get_left()[0] + dw * (col + 0.5)
        y0 = arr_im.get_top()[1] - dh * (row + 0.5)
        side = dh * size
        sq = Square(side_length=side, color=color, stroke_width=4)
        sq.move_to([x0, y0, 0])
        return sq

    # ------------------------------------------------------------------
    # 4.  Main animation
    # ------------------------------------------------------------------

    def construct(self):
        np.random.seed(42)  # Set seed for reproducibility
        self.camera.background_color = DARK_GRAY

        # ------------------------------------------------------------------
        # 4-A.  Prepare data: load tiny example texture and *really* run
        #       the algorithm so our visuals are truthful.
        # ------------------------------------------------------------------
        example_tex = load_grayscale("input1.jpg")              # (≤64×64)
        levels = self.CONFIG["pyramid_levels"]

        # Try to load from cache first
        cache_path = "media/cache/texture_synthesis_cache.pkl"
        try:
            syn_pyr, mapping = load_synthesis_cache(cache_path)
            print("Loaded synthesis results from cache")
        except (FileNotFoundError, EOFError):
            # If cache doesn't exist or is invalid, run the algorithm
            print("Running texture synthesis algorithm...")
            syn_pyr, mapping = self._texture_synthesis(example_tex, levels)
            # Save results to cache
            save_synthesis_cache(syn_pyr, mapping, cache_path)
            print("Saved synthesis results to cache")

        ex_pyr = self._gaussian_pyramid(example_tex, levels)

        # ------------------------------------------------------------------
        # 4-B.  Intro – show example and its Gaussian pyramid
        # ------------------------------------------------------------------
        title = Title("Fast Texture Synthesis")
        self.play(FadeIn(title))

        ex_im = ImageMobject(example_tex).scale_to_fit_height(3.5)
        ex_im.resampling_algorithm = Image.Resampling.NEAREST  # Disable smoothing
        ex_lbl = Text("Example texture", font_size=24, color=self.CONFIG["col_example"])
        ex_lbl.next_to(ex_im, DOWN, buff=0.2)
        self.play(FadeIn(ex_im, shift=LEFT), FadeIn(ex_lbl))

        pyr_mobs = Group(
            *[
                ImageMobject(lvl).scale(2 / (2 ** i)).set_opacity(0.9)
                for i, lvl in enumerate(ex_pyr)
            ]
        )
        for obj in pyr_mobs:
            obj.resampling_algorithm = Image.Resampling.NEAREST  # Disable smoothing
        pyr_mobs.arrange(DOWN, buff=0.2).next_to(ex_im, RIGHT, buff=1.2)
        pyr_lbl = Text("Gaussian pyramid", font_size=24, color=self.CONFIG["col_example"])
        pyr_lbl.next_to(pyr_mobs, UP)
        self.play(LaggedStart(*map(FadeIn, pyr_mobs), lag_ratio=0.12), FadeIn(pyr_lbl))
        self.wait(0.5)

        # ------------------------------------------------------------------
        # 4-C.  Display synthesised texture *initially* (white noise) and
        #       then reveal the full result pyramid side-by-side.
        # ------------------------------------------------------------------
        noise_init_tex = np.random.randint(0, 255, example_tex.shape, dtype=np.int32)
        noise_pyr = self._gaussian_pyramid(noise_init_tex, levels)
        noise_init_im = ImageMobject(noise_init_tex).scale_to_fit_height(3.5)
        noise_init_im.resampling_algorithm = Image.Resampling.NEAREST  # Disable smoothing
        noise_init_lbl = Text("Output texture (init)", font_size=24, color=self.CONFIG["col_synth"])
        noise_init_lbl.next_to(noise_init_im, DOWN, buff=0.2)

        self.play(
            ReplacementTransform(ex_im, noise_init_im),
            ReplacementTransform(ex_lbl, noise_init_lbl),
            FadeOut(pyr_mobs, pyr_lbl),
        )
        self.add(noise_init_im, noise_init_lbl)
        # Set opacity after the transform is complete
        self.play(noise_init_im.animate.set_opacity(self.CONFIG["noise_opacity"]))

        noise_pyr_mobs = Group(
            *[
                ImageMobject(lvl).scale(2 / (2 ** i)).set_opacity(0.9)
                for i, lvl in enumerate(noise_pyr)
            ]
        )
        for obj in noise_pyr_mobs:
            obj.resampling_algorithm = Image.Resampling.NEAREST  # Disable smoothing
        noise_pyr_mobs.arrange(DOWN, buff=0.2).next_to(noise_init_im, RIGHT, buff=1.2)
        noise_pyr_lbl = Text("Output pyramid", font_size=24, color=self.CONFIG["col_synth"])
        noise_pyr_lbl.next_to(noise_pyr_mobs, UP)
        self.play(LaggedStart(*map(FadeIn, noise_pyr_mobs), lag_ratio=0.12), FadeIn(noise_pyr_lbl))
        self.add(noise_pyr_mobs, noise_pyr_lbl)
        self.wait(0.5)

        # ------------------------------------------------------------------
        # 4-D.  Zoom into *coarsest* level (L3) and *visualise* how a
        #       neighborhood gets matched between synth and example textures
        # ------------------------------------------------------------------
        self.play(FadeOut(noise_init_im, noise_init_lbl, noise_pyr_mobs, noise_pyr_lbl))

        lvl = levels - 1  # coarsest = L3 when levels=4
        ex_zoom = ImageMobject(ex_pyr[lvl]).scale_to_fit_height(4)
        ex_zoom.resampling_algorithm = Image.Resampling.NEAREST  # Disable smoothing
        syn_zoom = ImageMobject(noise_pyr[lvl]).scale_to_fit_height(4)
        syn_zoom.resampling_algorithm = Image.Resampling.NEAREST  # Disable smoothing
        zoom_pair = Group(ex_zoom, syn_zoom).arrange(RIGHT, buff=2).move_to(ORIGIN)

        ex_zoom_lbl = Text(f"Example L{lvl}", font_size=20, color=self.CONFIG["col_example"])
        ex_zoom_lbl.next_to(ex_zoom, DOWN, buff=0.2)
        syn_zoom_lbl = Text(f"Synth L{lvl}", font_size=20, color=self.CONFIG["col_synth"])
        syn_zoom_lbl.next_to(syn_zoom, DOWN, buff=0.2)

        self.play(FadeIn(zoom_pair), FadeIn(ex_zoom_lbl), FadeIn(syn_zoom_lbl))

        # Create neighborhood squares
        def create_neighborhood_squares(im, center_x, center_y, size=5, color=YELLOW):
            squares = VGroup()
            half = size // 2
            center_idx = (half * size) + half  # Index of center in raster order
            h_px, w_px = im.pixel_array.shape[:2]
            for i in range(-half, half + 1):
                for j in range(-half, half + 1):
                    idx = ((i + half) * size) + (j + half)
                    if idx >= center_idx:
                        continue
                    # Wrap around edges
                    x = (center_x + i) % h_px
                    y = (center_y + j) % w_px
                    sq = self._square_at(im, x, y, size=1, color=color)
                    squares.add(sq)
            return squares

        # Animate scanning through a few key points
        # Calculate valid coordinates for level 3 (coarsest level)
        h, w = syn_pyr[lvl].shape
        # Use points that are safely within bounds (accounting for 5x5 neighborhood)
        scan_points = []
        for i in range(0, h):
            for j in range(0, w):
                scan_points.append((i, j, i*w + j < 2))

        # Add attention box
        attention_box = RoundedRectangle(corner_radius=0.2, width=5.25, height=0.75, color=RED)
        attention_text = Text("Note: neighborhoods wrap around edges!", font_size=20, color=RED)
        attention_text.move_to(attention_box.get_center())
        attention_group = Group(attention_box, attention_text)
        attention_group.to_edge(DOWN, buff=0.35)

        self.play(FadeIn(attention_group))

        for xs, ys, scan in scan_points:
            # Create query neighborhood in synth
            query_neigh = create_neighborhood_squares(syn_zoom, xs, ys, color=self.CONFIG["col_query"])
            query_center = self._square_at(syn_zoom, xs, ys, size=1, color=self.CONFIG["col_query_center"])

            # Get best match from mapping
            xa, ya = mapping[(lvl, xs, ys)]
            
            # Create best match neighborhood in example
            match_neigh = create_neighborhood_squares(ex_zoom, xa, ya, color=self.CONFIG["col_best"])
            match_center = self._square_at(ex_zoom, xa, ya, size=1, color=self.CONFIG["col_best_center"])
            
            if scan:
                # Show neighborhoods
                self.play(
                    Create(query_neigh),
                    Create(query_center),
                    run_time=0.5
                )
                
                # Highlight neighborhoods in ex_zoom one after the other
                for i in range(0, h, 2):  # Skip every other row for faster animation
                    for j in range(0, w, 2):  # Skip every other column for faster animation
                        neigh = create_neighborhood_squares(ex_zoom, i, j, color=self.CONFIG["col_best"])
                        self.add(neigh)
                        self.wait(0.07)  # Reduce wait time for each frame
                        self.remove(neigh)

                # Show best match
                self.play(
                    Create(match_neigh),
                    Create(match_center),
                    Flash(match_center),
                    Flash(query_center),
                    run_time=0.3
                )
                
                # Brief pause to observe
                self.wait(0.25)
                
                # Remove neighborhoods
                self.play(
                    FadeOut(query_neigh),
                    FadeOut(query_center),
                    FadeOut(match_neigh),
                    FadeOut(match_center),
                    run_time=0.3
                )
            else:
                self.add(match_center, query_neigh, query_center)
                self.wait(0.07)  # Reduce wait time for each frame
                self.remove(match_center, query_neigh, query_center)

        self.play(FadeOut(attention_group), run_time=0.3)
        caption = Text("Scan neighborhoods → find best match → copy center pixel", font_size=22)
        caption.to_edge(DOWN, buff=0.35)
        self.play(Write(caption))
        self.wait(2)
        self.play(FadeOut(Group(caption, zoom_pair, ex_zoom_lbl, syn_zoom_lbl)))

        # ------------------------------------------------------------------
        # 4-E.  Show *final* texture result
        # ------------------------------------------------------------------
        final_im = ImageMobject(syn_pyr[0]).scale_to_fit_height(4)
        final_lbl = Text("Synthesised texture (final)", font_size=28, color=self.CONFIG["col_synth"])
        final_lbl.next_to(final_im, DOWN)
        self.play(FadeIn(final_im, shift=DOWN), FadeIn(final_lbl))
        self.wait(3)

        thanks = Text("…and that's the algorithm!", font_size=34)
        self.play(Write(thanks))
        self.wait(2)
        self.play(FadeOut(Group(final_im, final_lbl, thanks, title)))


# -----------------------------------------------------------------------------
# If the module is executed directly (``python fast_texture_synthesis…``) we
# just render the scene. Manim will pick up the *current* file, so we don't
# need a CLI wrapper.
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    from manim import config, script

    config.pixel_height = 720
    config.pixel_width = 1280
    config.frame_rate = 30

    script.main("fast_texture_synthesis_walkthrough.FastTextureSynthesisWalkthrough")

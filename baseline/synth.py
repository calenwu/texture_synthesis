import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm

kernel = (
    1
    / 256
    * np.array(
        [
            [1, 4, 6, 4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1, 4, 6, 4, 1],
        ]
    )
)

# these are the neighborhood relative coordinates for the current level and the upper level
neighborhood_size = 5
neighborhood = [(i, j) for i in range(-neighborhood_size // 2 + 1, 0) for j in range(-neighborhood_size // 2 + 1, neighborhood_size // 2 + 1)] + [(0, j) for j in range(-neighborhood_size // 2 + 1, 0)]
upper_neighborhood_size = 3
upper_neighborhood = [(i, j) for i in range(-upper_neighborhood_size // 2 + 1, upper_neighborhood_size // 2 + 1) for j in range(-upper_neighborhood_size // 2 + 1, upper_neighborhood_size // 2 + 1)]


# You don't need to use fft for this, it is just a convolution, I did it this way to write it fast
def gaussian_pyramid(image, levels):
    """ Assumes that image is a 2D numpy array with shape (height, width) both of which are a power of 2^levels * something. """

    pyramid = [image]
    for i in range(levels - 1):
        image = np.fft.ifft2(np.fft.fft2(image) * np.fft.fft2(kernel, s=image.shape))
        image = image[::2, ::2]
        pyramid.append(image.astype(np.int32))
    return pyramid


def build_neighborhood(G, L, x, y):
    pixels = []
    for i, j in neighborhood:
        pixels.append(G[L][(x + i) % G[L].shape[0], (y + j) % G[L].shape[1]])
    if L < len(G) - 1:
        for i, j in upper_neighborhood:
            pixels.append(G[L + 1][(x // 2 + i) % G[L + 1].shape[0], (y // 2 + j) % G[L + 1].shape[1]])
    return np.array(pixels)


def match_neighborhood(Na, Ns):
    return ((Na - Ns) ** 2).sum()


def find_best_match(Ga, Gs, L, xs, ys):
    Ns = build_neighborhood(Gs, L, xs, ys)
    best_pixel = None
    C = np.inf
    for x in range(Ga[L].shape[0]):
        for y in range(Ga[L].shape[1]):
            Na = build_neighborhood(Ga, L, x, y)
            C_new = match_neighborhood(Na, Ns)
            if C_new < C:
                C = C_new
                best_pixel = (x, y)
    return best_pixel


def texture_synthesis(Ia, outputSize, pyramidLevels):
    # initialize Is as white noise
    Is = np.random.randint(0, 255, (outputSize, outputSize))
    print("Building pyramids...")
    Gs = gaussian_pyramid(Is, pyramidLevels)
    Ga = gaussian_pyramid(Ia, pyramidLevels)
    print("Synthesizing texture...")
    for L in range(pyramidLevels - 1, -1, -1):
        print(f"Level {L}...")
        for x in tqdm(range(Gs[L].shape[0])):
            for y in range(Gs[L].shape[1]):
                best_match = find_best_match(Ga, Gs, L, x, y)
                Gs[L][x, y] = Ga[L][best_match]
    return Gs[0]


if __name__ == "__main__":
    # load "input.jpg" as grayscale
    Ia = plt.imread("input1.jpg")[:64, :64]
    Ia = Ia.mean(axis=2).astype(np.int32)
    Is = texture_synthesis(Ia, 128, 5)
    plt.imsave("output.jpg", Is, cmap="gray")

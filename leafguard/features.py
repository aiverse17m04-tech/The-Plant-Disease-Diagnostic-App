# Image -> feature vector. Shared by training (02_train_evaluate.py) and the app (app.py),
# so a photo is always described in exactly the same way.
#
# Baseline features (48 values): RGB colour histogram, 16 bins per channel.
# Proposed features (255 values):
#   colour   64  hue x saturation histogram (8 x 8 bins, HSV)
#           128  a* and b* histograms (64 bins each, CIE Lab)
#             9  colour moments: mean, standard deviation and skewness of H, S and V
#   texture  54  uniform Local Binary Patterns at three scales (P=8 R=1, P=16 R=2, P=24 R=3)
# Attempt 1 also added a HOG shape descriptor (1,764 values); it was dropped (see report Section 6.2).

import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv, rgb2lab
from skimage.feature import hog, local_binary_pattern

IMG_SIZE = 128

PROPOSED_BLOCKS = [
    ("hue-saturation histogram", 64),
    ("Lab a*/b* histograms", 128),
    ("colour moments", 9),
    ("LBP texture, radius 1", 10),
    ("LBP texture, radius 2", 18),
    ("LBP texture, radius 3", 26),
]
LBP_SCALES = [(8, 1), (16, 2), (24, 3)]


def load_image(path_or_file):
    """Open a photo (path or file-like object), convert to RGB and resize to IMG_SIZE x IMG_SIZE.
    Returns a float array in [0, 1] with shape (IMG_SIZE, IMG_SIZE, 3)."""
    im = Image.open(path_or_file).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def _hist(values, bins, rng):
    h, _ = np.histogram(values, bins=bins, range=rng)
    return h / max(1, values.size)


def baseline_features(img):
    """Plain RGB colour histogram (16 bins per channel), 48 values."""
    return np.concatenate([_hist(img[..., c], 16, (0, 1)) for c in range(3)]).astype(np.float32)


def _colour_block(img):
    hsv = rgb2hsv(img)
    hs, _, _ = np.histogram2d(hsv[..., 0].ravel(), hsv[..., 1].ravel(), bins=8, range=[[0, 1], [0, 1]])
    hs = hs.ravel() / hsv[..., 0].size
    lab = rgb2lab(img)
    ab = np.concatenate([_hist(lab[..., 1], 64, (-128, 128)), _hist(lab[..., 2], 64, (-128, 128))])
    moments = []
    for c in range(3):
        ch = hsv[..., c].ravel()
        mu, sd = ch.mean(), ch.std()
        skew = ((ch - mu) ** 3).mean() / (sd ** 3 + 1e-8)
        moments += [mu, sd, skew]
    return np.concatenate([hs, ab, np.array(moments)])


def _texture_block(img):
    grey = (rgb2gray(img) * 255).astype(np.uint8)
    out = []
    for p, r in LBP_SCALES:
        codes = local_binary_pattern(grey, p, r, method="uniform")
        out.append(_hist(codes.ravel(), p + 2, (0, p + 2)))
    return np.concatenate(out)


def proposed_features(img, include_hog=False):
    """Colour + texture features (255 values). With include_hog=True, the HOG block of attempt 1
    (1,764 values) is appended after them, giving 2,019 values."""
    parts = [_colour_block(img), _texture_block(img)]
    if include_hog:
        parts.append(hog(rgb2gray(img), orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                         feature_vector=True))
    return np.concatenate(parts).astype(np.float32)


def proposed_block_slices():
    """Name -> slice of each block in the 255-value proposed vector (used for the feature-group importance test)."""
    out, start = {}, 0
    for name, n in PROPOSED_BLOCKS:
        out[name] = slice(start, start + n)
        start += n
    return out

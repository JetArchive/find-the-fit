import io
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from rembg import remove


TARGET_SIZE = (224, 224)


def _center_crop_largest_contour(bgr: np.ndarray) -> np.ndarray:
  h, w = bgr.shape[:2]
  gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
  gray = cv2.GaussianBlur(gray, (5, 5), 0)
  edges = cv2.Canny(gray, 50, 150)

  contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  if not contours:
      return bgr

  cnt = max(contours, key=cv2.contourArea)
  x, y, cw, ch = cv2.boundingRect(cnt)
  # expand box slightly to avoid over-tight crop
  pad = int(0.05 * max(cw, ch))
  x0 = max(x - pad, 0)
  y0 = max(y - pad, 0)
  x1 = min(x + cw + pad, w)
  y1 = min(y + ch + pad, h)

  crop = bgr[y0:y1, x0:x1]

  # make it roughly square by center-cropping the longer side
  ch2, cw2 = crop.shape[:2]
  if cw2 == ch2:
      return crop

  if cw2 > ch2:
      # crop width
      start = (cw2 - ch2) // 2
      return crop[:, start : start + ch2]
  else:
      # crop height
      start = (ch2 - cw2) // 2
      return crop[start : start + cw2, :]


def _normalize_brightness_contrast(bgr: np.ndarray) -> np.ndarray:
  lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
  l, a, b = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
  cl = clahe.apply(l)
  limg = cv2.merge((cl, a, b))
  return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


def preprocess_pil_image(img: Image.Image) -> Image.Image:
  """
  Full preprocessing pipeline:
  - auto center crop around clothing item (largest contour)
  - remove background with rembg
  - resize to 224x224
  - normalize brightness & contrast
  """
  img = img.convert("RGB")

  # Work in OpenCV BGR space for cropping & brightness/contrast
  np_img = np.array(img)[:, :, ::-1]  # RGB -> BGR

  # Auto center crop around main object
  np_img = _center_crop_largest_contour(np_img)

  # Normalize brightness & contrast before background removal
  np_img = _normalize_brightness_contrast(np_img)

  # Back to PIL RGB for rembg
  img_cv = Image.fromarray(np_img[:, :, ::-1])  # BGR -> RGB

  # Remove background; rembg returns RGBA
  removed = remove(img_cv)
  if removed.mode != "RGBA":
      removed = removed.convert("RGBA")

  # Composite onto white background to keep things simple for CLIP/DINO
  bg = Image.new("RGBA", removed.size, (255, 255, 255, 255))
  composed = Image.alpha_composite(bg, removed).convert("RGB")

  # Final resize
  composed = composed.resize(TARGET_SIZE, Image.Resampling.BICUBIC)

  # One more small brightness/contrast normalization in OpenCV space
  np_final = np.array(composed)[:, :, ::-1]
  np_final = _normalize_brightness_contrast(np_final)

  return Image.fromarray(np_final[:, :, ::-1])


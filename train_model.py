import argparse
import os
from glob import glob
from matplotlib import cm
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications import densenet
#"(can you skip this?)" is for devs who wants to see if they can skip this
#(can you skip this?)lib-imp cant skip, these give us tensorflow, densenet121, image tools, and terminal commands

#this was made for my pc 
#AMD ryzen 5 5600g 16gb ram
#so you can change this like add more things or make it more accurate as per your pc specs

MODEL_PATH = "best_densenet_overnight.keras"
DATASET_DIR = "Dataset" if os.path.isdir("Dataset") else "."
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
#file paths: tells python where the trained brain (.keras) and skin images live


def load_metadata_map() -> dict:
  csv_files = glob(
      os.path.join(DATASET_DIR, "**", "HAM10000_metadata.csv"), recursive=True
  )
  if not csv_files:
    return {}
  #(can you skip this?)yes, the AI still predicts without the CSV, it just wont know the true answer to compare against
  df = pd.read_csv(csv_files[0])
  return {row["image_id"]: row["dx"] for _, row in df.iterrows()}
  #pairs every image ID (like ISIC_0024335) with its real medical label (dx)


def resolve_image_path(query: str) -> str:
  if os.path.isfile(query):
    return query
  stem = os.path.splitext(os.path.basename(query))[0]
  #strip extension: if user types "ISIC_0024335.jpg" or just "ISIC_0024335", both work
  matches = glob(
      os.path.join(DATASET_DIR, "**", f"{stem}.jpg"), recursive=True
  )
  if matches:
    return matches[0]
  raise FileNotFoundError(
      f"Could not find image matching '{query}' under '{DATASET_DIR}'."
  )


def find_last_conv_layer(model: tf.keras.Model) -> str:
  #Grad-CAM needs the very last Conv2D layer because that is where the AI sees high-level shapes before deciding
  for layer in reversed(model.layers):
    if isinstance(layer, tf.keras.Model):
      for sub in reversed(layer.layers):
        if isinstance(sub, tf.keras.layers.Conv2D):
          return sub.name
    if isinstance(layer, tf.keras.layers.Conv2D):
      return layer.name
  raise ValueError("No Conv2D layer found for Grad-CAM.")


def compute_gradcam(
    model: tf.keras.Model,
    conv_name: str,
    prep_img: tf.Tensor,
    orig_rgb: np.ndarray,
):
  #(can you skip this?)yes, you can skip Grad-CAM if you only want the % score, but this shows WHERE the AI is looking
  backbone = None
  target_layer = None
  for layer in model.layers:
    if isinstance(layer, tf.keras.Model):
      for sub in layer.layers:
        if sub.name == conv_name:
          backbone = layer
          target_layer = sub
          break
    if target_layer is not None:
      break
  #since DenseNet121 is nested inside our model, we dig inside it to grab that last conv layer

  x_batch = tf.expand_dims(prep_img, axis=0)
  #expand_dims: model expects a batch of images, so we turn 1 image into a batch of 1

  if backbone is not None and target_layer is not None:
    grad_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[target_layer.output, backbone.output],
    )
    with tf.GradientTape() as tape:
      #GradientTape: records math operations so tensorflow can trace backwards and see which pixels mattered most
      conv_out, bb_out = grad_model(x_batch, training=False)
      tape.watch(conv_out)
      after_bb = bb_out
      passed = False
      for layer in model.layers:
        if layer is backbone:
          passed = True
          continue
        if passed:
          after_bb = layer(after_bb, training=False)
      pred = tf.reshape(after_bb, [-1])[0]
  else:
    conv_layer = model.get_layer(conv_name)
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[conv_layer.output, model.output],
    )
    with tf.GradientTape() as tape:
      conv_out, preds = grad_model(x_batch, training=False)
      tape.watch(conv_out)
      pred = tf.reshape(preds, [-1])[0]

  grads = tape.gradient(pred, conv_out)[0]
  weights = tf.reduce_mean(grads, axis=(0, 1))
  cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
  cam = tf.nn.relu(cam).numpy()
  #relu: throws away negative values so we only highlight areas that pushed the score UP
  if cam.max() > 0:
    cam = cam / cam.max()
    #scales heatmap numbers cleanly between 0 and 1

  cam_224 = tf.image.resize(
      cam[..., np.newaxis], [224, 224], method="bilinear"
  ).numpy()[..., 0]
  peak_idx = int(np.argmax(cam_224))
  py, px = divmod(peak_idx, 224)
  v_pos = "top" if py < 75 else ("bottom" if py > 148 else "middle")
  h_pos = "left" if px < 75 else ("right" if px > 148 else "center")
  focus_region = f"{v_pos}-{h_pos} ({px}, {py})"
  #turns raw x,y pixel coordinates into human words like "middle-center"

  heatmap_rgb = (cm.jet(cam_224)[..., :3] * 255).astype(np.uint8)
  #jet colormap: turns numbers into rainbow colors (red = AI looked here hardest, blue = ignored)
  overlay = np.clip(
      0.58 * orig_rgb.astype(np.float32) + 0.42 * heatmap_rgb.astype(np.float32),
      0,
      255,
  ).astype(np.uint8)
  #blends 58% original skin photo + 42% heatmap so you can see both together
  return focus_region, overlay


def make_before_after_image(
    orig_rgb: np.ndarray, overlay_rgb: np.ndarray, gap: int = 8
) -> np.ndarray:
  #Left = Before (original image), Right = After (colorful Grad-CAM overlay)
  h, w, _ = orig_rgb.shape
  divider = np.full((h, gap, 3), 24, dtype=np.uint8)
  #creates a thin dark gray line between the two photos
  return np.concatenate([orig_rgb, divider, overlay_rgb], axis=1)


def inspect_one(
    model, conv_name, meta_map, query: str, cutoff: float, save_cam: bool
):
  img_path = resolve_image_path(query)
  raw = tf.io.read_file(img_path)
  decoded = tf.image.decode_jpeg(raw, channels=3)
  resized = tf.image.resize(decoded, [224, 224])
  #DenseNet121 was trained on 224x224 images, so every photo must be resized to match
  orig_rgb = tf.cast(tf.clip_by_value(resized, 0, 255), tf.uint8).numpy()
  prep = densenet.preprocess_input(tf.cast(resized, tf.float32))
  #preprocess_input: scales pixel colors the exact way ImageNet/DenseNet expects

  views = tf.stack([
      prep,
      tf.image.flip_left_right(prep),
      tf.image.flip_up_down(prep),
      tf.image.rot90(prep, k=1),
  ])
  #4x TTA (Test-Time Augmentation): tests the image normal, flipped, and rotated, then averages all 4 guesses
  #(can you skip this?)yes, you could predict on 1 image, but 4 views makes the guess way more reliable
  probs = model.predict(views, verbose=0).reshape(-1)
  tta_prob = float(np.mean(probs))
  focus_region, overlay = compute_gradcam(model, conv_name, prep, orig_rgb)

  img_id = os.path.splitext(os.path.basename(img_path))[0]
  dx = meta_map.get(img_id, "unknown")
  true_group = (
      "Cancerous (1)"
      if dx in ["mel", "bcc", "akiec"]
      else ("Benign (0)" if dx in ["nv", "bkl", "df", "vasc"] else "Unknown")
  )
  #biology/medical: groups the 7 HAM10000 skin conditions into Cancerous/Pre-cancerous (1) vs Benign (0)

  is_pos = tta_prob >= cutoff
  verdict = "Cancerous / Pre-cancerous group (1)" if is_pos else "Benign group (0)"
  strength_pct = tta_prob * 100.0 if is_pos else (1.0 - tta_prob) * 100.0
  near_edge = " [NEAR CUTOFF]" if abs(tta_prob - cutoff) < 0.12 else ""
  #warns us if the AI is unsure (score is too close to the 0.50 cutoff line)

  saved_msg = ""
  if save_cam:
    combined = make_before_after_image(orig_rgb, overlay)
    out_path = os.path.join(PROJECT_DIR, f"{img_id}_before_after.jpg")
    tf.io.write_file(
        out_path, tf.io.encode_jpeg(tf.constant(combined, dtype=tf.uint8))
    )
    saved_msg = f"\n  Saved Image   : {out_path}"
  #optional it is: only saves the side-by-side heatmap jpg if user types --save-cam

  #all printing here-to show user and dev stats
  print("=" * 64)
  print(f"[USER SUMMARY]  {img_id}")
  print(f"  Result        : {verdict}{near_edge}")
  print(f"  Score Strength: {strength_pct:.1f}%  (cutoff={cutoff:.2f})")
  print(f"  Peak Focus    : {focus_region}")
  print("-" * 64)
  print(f"[DEV TELEMETRY] {img_id}")
  print(f"  File / Meta   : dx={dx} | True={true_group} | path={img_path}")
  print(
      f"  4x TTA Prob   : {tta_prob:.4f} |"
      f" views={[round(float(x), 4) for x in probs]}"
  )
  print(f"  Conv Layer    : {conv_name} | Ref Val ROC-AUC: 0.9101{saved_msg}")


def main():
  parser = argparse.ArgumentParser(
      description="Terminal 4x TTA + Grad-CAM inspector"
  )
  parser.add_argument(
      "images", nargs="+", help="Image IDs (e.g. ISIC_0024335) or .jpg paths"
  )
  parser.add_argument(
      "--cutoff",
      type=float,
      default=0.50,
      help="Decision threshold (default: 0.50)",
  )
  parser.add_argument(
      "--save-cam",
      action="store_true",
      help="Save side-by-side before/after .jpg files in project folder",
  )
  args = parser.parse_args()
  #argparse: lets the user pass image names and flags directly in the terminal command

  model = tf.keras.models.load_model(MODEL_PATH)
  conv_name = find_last_conv_layer(model)
  meta_map = load_metadata_map()
  #loads the model once at the start so checking multiple images is fast

  for q in args.images:
    inspect_one(model, conv_name, meta_map, q, args.cutoff, args.save_cam)


if __name__ == "__main__":
  main()

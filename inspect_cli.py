import argparse
import os
from glob import glob
from matplotlib import cm
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications import densenet

# all libs that are needed for it to work

MODEL_PATH = "best_densenet_overnight.keras"
DATASET_DIR = "Dataset" if os.path.isdir("Dataset") else "."
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
# to get model and folder paths


def load_metadata_map() -> dict:
  # grab dx codes from metadata csv if it's there
  csv_files = glob(
      os.path.join(DATASET_DIR, "**", "HAM10000_metadata.csv"), recursive=True
  )
  if not csv_files:
    return {}
  df = pd.read_csv(csv_files[0])
  return {row["image_id"]: row["dx"] for _, row in df.iterrows()}


def resolve_image_path(query: str) -> str:
  # works whether you pass a full path or or just nam eetc 
  if os.path.isfile(query):
    return query
  stem = os.path.splitext(os.path.basename(query))[0]
  matches = glob(
      os.path.join(DATASET_DIR, "**", f"{stem}.jpg"), recursive=True
  )
  if matches:
    return matches[0]
  raise FileNotFoundError(
      f"Could not find image matching '{query}' under '{DATASET_DIR}'."
  )


def find_last_conv_layer(model: tf.keras.Model) -> str:
  # find last conv layer for grad-cam(its like an heatmap looking thing that shows what AI is looking at)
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
  # check if conv layer sits inside a backbone submodel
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

  # get gradients from output back to conv feature maps
  x_batch = tf.expand_dims(prep_img, axis=0)
  if backbone is not None and target_layer is not None:
    grad_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[target_layer.output, backbone.output],
    )
    with tf.GradientTape() as tape:
      conv_out, bb_out = grad_model(x_batch, training=False)
      tape.watch(conv_out)
      # run remaining top layers after backbone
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

  # weight channels by gradient and keep positive heatmap values
  grads = tape.gradient(pred, conv_out)[0]
  weights = tf.reduce_mean(grads, axis=(0, 1))
  cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
  cam = tf.nn.relu(cam).numpy()
  if cam.max() > 0:
    cam = cam / cam.max()

  # scale heatmap back to 224x224 and find hottest spot
  cam_224 = tf.image.resize(
      cam[..., np.newaxis], [224, 224], method="bilinear"
  ).numpy()[..., 0]
  peak_idx = int(np.argmax(cam_224))
  py, px = divmod(peak_idx, 224)
  v_pos = "top" if py < 75 else ("bottom" if py > 148 else "middle")
  h_pos = "left" if px < 75 else ("right" if px > 148 else "center")
  focus_region = f"{v_pos}-{h_pos} ({px}, {py})"

  # turn into colorful jet heatmap and blend over original pic
  heatmap_rgb = (cm.jet(cam_224)[..., :3] * 255).astype(np.uint8)
  overlay = np.clip(
      0.58 * orig_rgb.astype(np.float32) + 0.42 * heatmap_rgb.astype(np.float32),
      0,
      255,
  ).astype(np.uint8)
  return focus_region, overlay


def make_before_after_image(
    orig_rgb: np.ndarray, overlay_rgb: np.ndarray, gap: int = 8
) -> np.ndarray:
  # put original on left and heatmap overlay on right in one pic
  h, w, _ = orig_rgb.shape
  divider = np.full((h, gap, 3), 24, dtype=np.uint8)
  return np.concatenate([orig_rgb, divider, overlay_rgb], axis=1)


def inspect_one(
    model, conv_name, meta_map, query: str, cutoff: float, save_cam: bool
):
  # load image and prep for DenseNet
  img_path = resolve_image_path(query)
  raw = tf.io.read_file(img_path)
  decoded = tf.image.decode_jpeg(raw, channels=3)
  resized = tf.image.resize(decoded, [224, 224])
  orig_rgb = tf.cast(tf.clip_by_value(resized, 0, 255), tf.uint8).numpy()
  prep = densenet.preprocess_input(tf.cast(resized, tf.float32))

  # 4x TTA
  views = tf.stack([
      prep,
      tf.image.flip_left_right(prep),
      tf.image.flip_up_down(prep),
      tf.image.rot90(prep, k=1),
  ])
  probs = model.predict(views, verbose=0).reshape(-1)
  tta_prob = float(np.mean(probs))
  focus_region, overlay = compute_gradcam(model, conv_name, prep, orig_rgb)

  # check true label if csv exists
  img_id = os.path.splitext(os.path.basename(img_path))[0]
  dx = meta_map.get(img_id, "unknown")
  true_group = (
      "Cancerous (1)"
      if dx in ["mel", "bcc", "akiec"]
      else ("Benign (0)" if dx in ["nv", "bkl", "df", "vasc"] else "Unknown")
  )

  # tells user what its like (cancerour or not ) and by confidence level too
  is_pos = tta_prob >= cutoff
  verdict = "Cancerous / Pre-cancerous group (1)" if is_pos else "Benign group (0)"
  strength_pct = tta_prob * 100.0 if is_pos else (1.0 - tta_prob) * 100.0
  near_edge = " [NEAR CUTOFF]" if abs(tta_prob - cutoff) < 0.12 else ""

  # saves pic if asked
  saved_msg = ""
  if save_cam:
    combined = make_before_after_image(orig_rgb, overlay)
    out_path = os.path.join(PROJECT_DIR, f"{img_id}_before_after.jpg")
    tf.io.write_file(
        out_path, tf.io.encode_jpeg(tf.constant(combined, dtype=tf.uint8))
    )
    saved_msg = f"\n  Saved Image   : {out_path}"

  # print user stuff first then stuff for testing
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

  # load model once for all images
  model = tf.keras.models.load_model(MODEL_PATH)
  conv_name = find_last_conv_layer(model)
  meta_map = load_metadata_map()

  for q in args.images:
    inspect_one(model, conv_name, meta_map, q, args.cutoff, args.save_cam)


if __name__ == "__main__":
  main()

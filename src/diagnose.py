"""Accuracy of the copy-move pipeline (sift_lift_layer.py) on forged images.

Every image goes through the same steps as the pipeline: preprocess, SIFT,
self-matching, RANSAC clusters, and the decision (cluster #1 has at least
RANSAC_MIN_INLIERS inliers). The image counts as detected when cluster #1 is
correct: at least half of its inlier pairs land within --tol-px of where the
true copy transform sends them. The true transform is recovered from the
forgery mask (green = source region, red = pasted copy).

Outputs in --out-dir:
  diagnostic.csv                       one row per image
  failed/<dataset>/{images,masks}/     copies of every image that was not detected
The standard output (the slurm .out file) shows the settings, a progress line
every --progress images, and, once the run ends, the accuracy per dataset and
in total, moved to the top of the file next to the settings.

  python src/diagnose.py                            # local samples in data/real_samples
  python src/diagnose.py --splits test val train    # dataset splits from config/paths.txt
  python src/diagnose.py --splits test --sample 300 # a random subset of each split
"""
import argparse, collections, csv, os, random, shutil, socket, sys, time

import numpy as np, cv2 as cv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sift_lift_layer import (DEFAULT_PREPROCESS, KNN_K, PREPROCESS_MODES, RANSAC_MAX_CLUSTERS,
                             RANSAC_MIN_INLIERS, RANSAC_THRESHOLD, find_good_matches,
                             preprocess, run_RANSAC)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


# ------------------------------------------------------------------ paths

def load_paths(paths_file):
  """config/paths.txt: KEY=VALUE per line, '#' comments; relative values are
  resolved against the repo root."""
  if not os.path.isfile(paths_file):
    raise SystemExit(f"missing {paths_file}: copy config/paths.example.txt to it and fill it in")
  cfg = {}
  for raw in open(paths_file, encoding="utf-8"):
    line = raw.split("#", 1)[0].strip()
    if "=" not in line:
      continue
    key, value = line.split("=", 1)
    value = os.path.expanduser(value.strip())
    if value and not os.path.isabs(value):
      value = os.path.normpath(os.path.join(REPO_ROOT, value))
    cfg[key.strip()] = value
  return cfg


def split_folders(split, cfg):
  img, mask = cfg.get(f"CMFD_{split.upper()}_IMAGES"), cfg.get(f"CMFD_{split.upper()}_MASKS")
  for key, path in ((f"CMFD_{split.upper()}_IMAGES", img), (f"CMFD_{split.upper()}_MASKS", mask)):
    if not path or not os.path.isdir(path):
      raise SystemExit(f"{key} in the paths file is not a directory: {path!r}")
  return img, mask


def dataset_of(name):
  """Source dataset, which the file names carry as their first '__' field."""
  return name.split("__", 1)[0] if "__" in name else "local"


# ------------------------------------------------------------------ ground truth

def split_mask(mask):
  """GREEN = source region, RED = pasted copy."""
  b, g, r = mask[:, :, 0], mask[:, :, 1], mask[:, :, 2]
  return (g > 127) & (r < 128) & (b < 128), (r > 127) & (g < 128) & (b < 128)


def _centroid(m):
  ys, xs = np.nonzero(m)
  return np.array([xs.mean(), ys.mean()])


def _orientation(m):
  ys, xs = np.nonzero(m)
  x, y = xs - xs.mean(), ys - ys.mean()
  return 0.5 * np.arctan2(2.0 * (x * y).mean(), (x * x).mean() - (y * y).mean())


def _shift_by_overlap(src, dst):
  """Shift t that maximises |(src + t) & dst|, by FFT cross-correlation of the
  masks. Exact even when the copy overlaps its source and the mask shows the
  overlap in only one colour, where the centroid difference is several px off."""
  ys, xs = np.nonzero(src)
  yd, xd = np.nonzero(dst)
  a = src[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
  b = dst[yd.min():yd.max() + 1, xd.min():xd.max() + 1].astype(np.float32)
  h, w = a.shape[0] + b.shape[0] - 1, a.shape[1] + b.shape[1] - 1
  corr = np.fft.irfft2(np.fft.rfft2(b, (h, w)) * np.conj(np.fft.rfft2(a, (h, w))), (h, w))
  ky, kx = np.unravel_index(np.argmax(np.rint(corr)), corr.shape)
  ky = ky if ky < b.shape[0] else ky - h
  kx = kx if kx < b.shape[1] else kx - w
  return xd.min() - xs.min() + kx, yd.min() - ys.min() + ky


def _fit(a, b, matrix):
  """Share of b covered by the warped a, and of the warped a landing on b or on
  a itself (the overlap strip), whichever is lower."""
  wa = cv.warpAffine(a.astype(np.uint8), matrix, (b.shape[1], b.shape[0]), flags=cv.INTER_NEAREST) > 0
  n_wa, n_b = np.count_nonzero(wa), np.count_nonzero(b)
  if not n_wa or not n_b:
    return 0.0
  return float(min(np.count_nonzero(wa & b) / n_b, np.count_nonzero(wa & (a | b)) / n_wa))


def _score(src, dst, matrix):
  return max(_fit(src, dst, matrix), _fit(dst, src, cv.invertAffineTransform(matrix)))


def true_transform(src, dst):
  """The copy transform: the best-overlap translation, or a rotation/scale search
  around the mask centroids when no translation explains the masks (score < 0.9)."""
  cs, cd = _centroid(src), _centroid(dst)
  best, best_score = None, -1.0
  for tx, ty in (_shift_by_overlap(src, dst), cd - cs):
    m = np.float32([[1, 0, tx], [0, 1, ty]])
    s = _score(src, dst, m)
    if s > best_score:
      best, best_score = m, s
  if best_score < 0.9:
    scale = np.sqrt(np.count_nonzero(dst) / max(np.count_nonzero(src), 1))
    dtheta = _orientation(dst) - _orientation(src)
    for branch in (0.0, np.pi):
      for extra in np.deg2rad(np.arange(-8.0, 8.1, 2.0)):
        th = dtheta + branch + extra
        rot = scale * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        m = np.float32(np.hstack([rot, (cd - rot @ cs).reshape(2, 1)]))
        s = _score(src, dst, m)
        if s > best_score:
          best, best_score = m, s
  return best


def cluster_correct(c, matrix, tol_px):
  """At least half of the cluster's inlier pairs fit the true transform, in
  either direction."""
  a, b = c["kp_pairs"]
  ah = np.hstack([a, np.ones((len(a), 1))])
  inv = cv.invertAffineTransform(matrix)
  fwd = np.mean(np.linalg.norm(ah @ matrix.T - b, axis=1) <= tol_px)
  rev = np.mean(np.linalg.norm(ah @ inv.T - b, axis=1) <= tol_px)
  return max(fwd, rev) >= 0.5


# ------------------------------------------------------------------ run

def run_image(gray, sift, args):
  """The pipeline of sift_lift_layer.py; returns (keypoints, clusters, seconds)."""
  t0 = time.perf_counter()
  kp, des = sift.detectAndCompute(preprocess(gray, args.preprocess), None)
  m = find_good_matches(kp, des, args.ratio_threshold, args.min_distance)
  clusters = run_RANSAC([(kp[a], kp[b]) for a, b in m], RANSAC_MAX_CLUSTERS,
                        RANSAC_THRESHOLD, RANSAC_MIN_INLIERS)
  return len(kp), clusters, time.perf_counter() - t0


def copy_failed(args, dataset, name, img_dir, mask_dir):
  """Copy an image and its mask into failed/<dataset>/. A write error stops the
  copies for the rest of the run, not the run."""
  if not args.copy_failed:
    return
  try:
    for folder, sub in ((img_dir, "images"), (mask_dir, "masks")):
      dst = os.path.join(args.out_dir, "failed", dataset, sub)
      os.makedirs(dst, exist_ok=True)
      shutil.copy2(os.path.join(folder, name), os.path.join(dst, name))
  except OSError as e:
    print(f"  !! copying failed images stopped ({name}: {e})", flush=True)
    args.copy_failed = False


def header(args, sets):
  n = sum(len(names) for _, _, _, names in sets)
  lines = [
    "copy-move detection: diagnostic",
    f"  job {os.environ.get('SLURM_JOB_ID', 'local')} on {socket.gethostname()}, "
    f"started {time.strftime('%Y-%m-%d %H:%M')}",
    "",
    "method",
    f"  preprocess   {args.preprocess}" + (" (0.5th to 99.5th percentile -> 0..255)"
                                            if args.preprocess == "stretch" else ""),
    f"  keypoints    SIFT, contrastThreshold {args.contrast_thresh:g}, edgeThreshold {args.edge_thresh:g}",
    f"  matching     {KNN_K} nearest descriptors, min_distance {args.min_distance:g} px, "
    f"ratio test {args.ratio_threshold:g}, one direction per pair",
    f"  clustering   RANSAC partial affine, threshold {RANSAC_THRESHOLD:g} px, "
    f"up to {RANSAC_MAX_CLUSTERS} clusters",
    f"  decision     flagged when cluster #1 has at least {RANSAC_MIN_INLIERS} inliers",
    "",
    "evaluation",
    f"  detected     cluster #1 is correct: at least half of its inlier pairs within "
    f"{args.tol_px:g} px of the true transform (recovered from the mask)",
    "  data         " + ", ".join(f"{split} {len(names)}" for split, _, _, names in sets)
    + f" images ({n} in total)" + (f", random sample of {args.sample} per split" if args.sample else ""),
    f"  output       {args.out_dir}",
  ]
  return "\n".join(lines) + "\n"


def accuracy(rows, skipped, sec_total):
  by = collections.defaultdict(lambda: [0, 0])
  for r in rows:
    by[r["dataset"]][0] += 1
    by[r["dataset"]][1] += r["detected"]
  n, d = len(rows), sum(r["detected"] for r in rows)
  w = max([len(k) for k in by] + [7])
  out = ["", "accuracy (images detected / images)",
         f"  {'dataset':<{w}}  {'images':>7}  {'detected':>9}"]
  for k in sorted(by, key=lambda k: -by[k][0]):
    out.append(f"  {k:<{w}}  {by[k][0]:>7}  {100 * by[k][1] / by[k][0]:>8.1f}%")
  out.append(f"  {'all':<{w}}  {n:>7}  {(100 * d / n if n else 0):>8.1f}%")
  splits = collections.defaultdict(lambda: [0, 0])
  for r in rows:
    splits[r["split"]][0] += 1
    splits[r["split"]][1] += r["detected"]
  if len(splits) > 1:
    out.append("  by split: " + " | ".join(f"{s} {100 * v[1] / v[0]:.1f}%" for s, v in splits.items()))
  secs = [r["seconds"] for r in rows]
  if secs:
    out.append(f"  time: run {sec_total / 60:.1f} min; pipeline {1000 * np.median(secs):.0f} ms per image "
               f"(median, without reading the image and its mask)")
  if skipped:
    out.append(f"  skipped {sum(skipped.values())} image(s): " +
               ", ".join(f"{k} {v}" for k, v in skipped.items()))
  return "\n".join(out) + "\n"


def put_on_top(head, summary):
  """Rewrite the standard output file as settings + summary + the run log, so the
  accuracy sits at the top of the slurm .out file. When the output is not a file
  (a terminal or a pipe) the summary is simply printed at the end."""
  sys.stdout.flush()
  try:
    if os.path.exists("/proc/self/fd/1"):
      path = os.readlink("/proc/self/fd/1")
    else:                           # macOS
      import fcntl
      path = fcntl.fcntl(1, fcntl.F_GETPATH, bytes(1024)).split(b"\0", 1)[0].decode()
    if not os.path.isfile(path):
      raise OSError
    with open(path, "r+", encoding="utf-8") as f:
      body = f.read()
      body = body[len(head):] if body.startswith(head) else body
      f.seek(0)
      f.write(head + summary + "\n" + "-" * 72 + "\nrun log\n" + body)
      f.truncate()
    os.lseek(1, 0, os.SEEK_END)     # later writes to stdout go after the new content
  except OSError:
    print(summary, flush=True)


def run(args):
  n_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", 0) or os.cpu_count() or 1)
  cv.setNumThreads(n_threads)
  if args.splits:
    cfg = load_paths(args.paths_file)
    folders = [(s, *split_folders(s, cfg)) for s in args.splits]
  else:
    folders = [("local", os.path.join(REPO_ROOT, "data/real_samples/images"),
                os.path.join(REPO_ROOT, "data/real_samples/masks"))]
  sets = []
  for split, img_dir, mask_dir in folders:
    names = sorted(n for n in os.listdir(img_dir) if n.lower().endswith(IMAGE_EXTS))
    if args.sample and args.sample < len(names):
      names = sorted(random.Random(args.seed).sample(names, args.sample))
    if args.limit:
      names = names[:args.limit]
    sets.append((split, img_dir, mask_dir, names))

  os.makedirs(args.out_dir, exist_ok=True)
  head = header(args, sets)
  print(head, flush=True)

  sift = cv.SIFT_create(contrastThreshold=args.contrast_thresh, edgeThreshold=args.edge_thresh)
  rows, skipped = [], collections.Counter()
  total = sum(len(names) for _, _, _, names in sets)
  t_start = last = time.perf_counter()
  done = 0
  csv_path = os.path.join(args.out_dir, "diagnostic.csv")
  with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["image_name", "split", "dataset", "n_keypoints",
                                      "n_clusters", "cluster1_inliers", "detected", "seconds"])
    w.writeheader()
    for split, img_dir, mask_dir, names in sets:
      for name in names:
        done += 1
        img = cv.imread(os.path.join(img_dir, name), cv.IMREAD_GRAYSCALE)
        mask = cv.imread(os.path.join(mask_dir, name))
        if img is None or mask is None:
          skipped["unreadable image" if img is None else "missing mask"] += 1
          continue
        if mask.shape[:2] != img.shape:
          mask = cv.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv.INTER_NEAREST)
        src, dst = split_mask(mask)
        if not src.any() or not dst.any():
          skipped["mask without both regions"] += 1
          continue
        n_kp, clusters, secs = run_image(img, sift, args)
        detected = int(bool(clusters) and cluster_correct(clusters[0], true_transform(src, dst), args.tol_px))
        row = {"image_name": name, "split": split, "dataset": dataset_of(name), "n_keypoints": n_kp,
               "n_clusters": len(clusters), "cluster1_inliers": clusters[0]["inlier_count"] if clusters else 0,
               "detected": detected, "seconds": round(secs, 4)}
        rows.append(row)
        w.writerow(row)
        if not detected:
          copy_failed(args, row["dataset"], name, img_dir, mask_dir)

        now = time.perf_counter()
        if done == 1 or done % args.progress == 0 or now - last >= args.heartbeat_sec:
          last = now
          el = now - t_start
          acc = 100 * sum(r["detected"] for r in rows) / max(len(rows), 1)
          print(f"  ... {done}/{total}  {el / 60:5.1f} min  {1000 * el / done:6.0f} ms/img  "
                f"eta {(total - done) * el / done / 60:5.1f} min  | detected so far {acc:.1f}%",
                flush=True)
          f.flush()

  print(f"\nwrote {csv_path}", flush=True)
  if args.copy_failed:
    print(f"failed images in {os.path.join(args.out_dir, 'failed')}/<dataset>/", flush=True)
  put_on_top(head, accuracy(rows, skipped, time.perf_counter() - t_start))


def parse_args():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--splits", nargs="+", choices=("test", "val", "train"),
                 help="dataset splits from the paths file (default: the local samples)")
  p.add_argument("--paths-file", default=os.path.join(REPO_ROOT, "config/paths.txt"))
  p.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "logs", "diagnose_local"))
  p.add_argument("--sample", type=int, default=0, help="random N images per split (seeded)")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--limit", type=int, default=0, help="only the first N images of each split")
  p.add_argument("--progress", type=int, default=100, help="a progress line every N images")
  p.add_argument("--heartbeat-sec", type=float, default=300.0,
                 help="also a progress line at least this often, in seconds")
  p.add_argument("--no-copy-failed", dest="copy_failed", action="store_false")
  p.add_argument("--preprocess", choices=PREPROCESS_MODES, default=DEFAULT_PREPROCESS)
  p.add_argument("--contrast-thresh", type=float, default=0.01)
  p.add_argument("--edge-thresh", type=float, default=30.0)
  p.add_argument("--ratio-threshold", type=float, default=0.7)
  p.add_argument("--min-distance", type=float, default=8.0)
  p.add_argument("--tol-px", type=float, default=3.0,
                 help="how far a matched keypoint may sit from where the true transform sends it")
  return p.parse_args()


if __name__ == "__main__":
  run(parse_args())

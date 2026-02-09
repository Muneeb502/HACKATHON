# ────────────────────────────────────────────────
# Face Landmark Detection → Masked Face → 3D Solid Mesh
# ────────────────────────────────────────────────
#
# Pipeline:
#   1. Load image
#   2. Detect 478 face landmarks with MediaPipe
#   3. Draw landmarks overlay
#   4. Create convex-hull masked face & save
#   5. Show 2D windows (press any key to close)
#   6. Build 3D triangle mesh with real face colors
#   7. Launch 3D viewer (in a clean subprocess to avoid OpenGL conflicts)
# ────────────────────────────────────────────────

import sys
import subprocess
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles

import numpy as np
import cv2

try:
    import open3d as o3d
    print(f"[OK] Open3D {o3d.__version__}")
except ImportError:
    sys.exit("Open3D not installed.  pip install open3d")

from collections import defaultdict


# ─── Helper ─────────────────────────────────────────────────
def draw_landmarks_on_image(rgb_image, detection_result):
    annotated = np.copy(rgb_image)
    for face_lm in detection_result.face_landmarks:
        for conn, style in [
            (vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
             drawing_styles.get_default_face_mesh_tesselation_style()),
            (vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
             drawing_styles.get_default_face_mesh_contours_style()),
            (vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
             drawing_styles.get_default_face_mesh_iris_connections_style()),
            (vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
             drawing_styles.get_default_face_mesh_iris_connections_style()),
        ]:
            drawing_utils.draw_landmarks(
                image=annotated,
                landmark_list=face_lm,
                connections=conn,
                landmark_drawing_spec=None,
                connection_drawing_spec=style,
            )
    return annotated


# ═══════════════════════════════════════════════════════════
#  STEP 1 – Load image
# ═══════════════════════════════════════════════════════════
IMAGE_PATH = "image.png"
img_bgr = cv2.imread(IMAGE_PATH)
if img_bgr is None:
    sys.exit(f"Cannot read '{IMAGE_PATH}'.")
print(f"[1] Loaded image: {img_bgr.shape[1]}x{img_bgr.shape[0]}")


# ═══════════════════════════════════════════════════════════
#  STEP 2 – Detect face landmarks
# ═══════════════════════════════════════════════════════════
base_options = python.BaseOptions(
    model_asset_path="face_landmarker_v2_with_blendshapes.task"
)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=1,
)
detector = vision.FaceLandmarker.create_from_options(options)
mp_image = mp.Image.create_from_file(IMAGE_PATH)
result = detector.detect(mp_image)

if not result.face_landmarks:
    sys.exit("No face detected.")

landmarks = result.face_landmarks[0]
print(f"[2] Detected {len(landmarks)} landmarks")


# ═══════════════════════════════════════════════════════════
#  STEP 3 – Draw landmarks overlay
# ═══════════════════════════════════════════════════════════
rgb_image = mp_image.numpy_view()
height, width = rgb_image.shape[:2]
annotated = draw_landmarks_on_image(rgb_image, result)
print("[3] Landmarks drawn")


# ═══════════════════════════════════════════════════════════
#  STEP 4 – Masked face (convex-hull crop)
# ═══════════════════════════════════════════════════════════
pts_2d = np.array(
    [[int(lm.x * width), int(lm.y * height)] for lm in landmarks],
    dtype=np.int32,
)
mask = np.zeros((height, width), dtype=np.uint8)
hull = cv2.convexHull(pts_2d)
cv2.fillConvexPoly(mask, hull, 255)
masked = cv2.bitwise_and(rgb_image, rgb_image, mask=mask)

nz = cv2.findNonZero(mask)
if nz is None:
    sys.exit("Mask creation failed.")
bx, by, bw, bh = cv2.boundingRect(nz)
cropped = masked[by : by + bh, bx : bx + bw]
cv2.imwrite("face_only_masked.png", cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
print("[4] Saved -> face_only_masked.png")


# ═══════════════════════════════════════════════════════════
#  STEP 5 – Show 2D results
# ═══════════════════════════════════════════════════════════
cv2.imshow("Original", img_bgr)
cv2.imshow("Landmarks", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
cv2.imshow("Masked Face", cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
print("[5] 2D windows open -- press ANY KEY to continue to 3D ...")
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.waitKey(1)
print("[5] 2D windows closed")


# ═══════════════════════════════════════════════════════════
#  STEP 6 – Build REALISTIC textured 3D mesh
#   (a) MediaPipe canonical topology  (anatomically correct triangles)
#   (b) Loop subdivision              (smooth, dense geometry)
#   (c) Taubin smoothing              (remove jaggedness)
#   (d) UV texture mapping            (real photo on every face)
# ═══════════════════════════════════════════════════════════
print("[6] Building realistic textured 3D mesh ...")

# -- 6a. Extract 854 triangles from MediaPipe's own tesselation --
tess_edges = vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
adj = defaultdict(set)
for e in tess_edges:
    adj[e.start].add(e.end)
    adj[e.end].add(e.start)

tri_set = set()
for e in tess_edges:
    a, b = e.start, e.end
    for c in adj[a] & adj[b]:
        tri_set.add(tuple(sorted([a, b, c])))

triangles = np.array(list(tri_set), dtype=np.int32)
print(f"    MediaPipe topology: {len(triangles)} anatomical triangles")

# Only use the 468 face vertices (0-467), skip iris (468-477)
points_3d = np.array([[lm.x, lm.y, lm.z] for lm in landmarks[:468]])

# -- 6b. Scale & orient --
SCALE = 500.0
vis_pts = np.zeros_like(points_3d)
vis_pts[:, 0] =  points_3d[:, 0] * SCALE
vis_pts[:, 1] = -points_3d[:, 1] * SCALE       # flip Y
vis_pts[:, 2] = -points_3d[:, 2] * SCALE       # flip Z

# -- 6c. Build initial mesh --
mesh = o3d.geometry.TriangleMesh()
mesh.vertices  = o3d.utility.Vector3dVector(vis_pts)
mesh.triangles = o3d.utility.Vector3iVector(triangles)
mesh.compute_vertex_normals()
print(f"    Base mesh: {len(vis_pts)} verts, {len(triangles)} faces")

# -- 6d. Loop subdivision (3 iterations: ~854 -> ~55K faces, ultra smooth) --
SUBDIV_ITERS = 3
mesh_sub = mesh.subdivide_loop(number_of_iterations=SUBDIV_ITERS)
print(f"    After {SUBDIV_ITERS}x Loop subdivision: "
      f"{len(mesh_sub.vertices)} verts, {len(mesh_sub.triangles)} faces")

# -- 6e. Taubin smoothing (light: preserve shape, remove only jaggedness) --
SMOOTH_ITERS = 10
mesh_smooth = mesh_sub.filter_smooth_taubin(
    number_of_iterations=SMOOTH_ITERS, lambda_filter=0.5, mu=-0.53
)
mesh_smooth.compute_vertex_normals()
print(f"    After Taubin smoothing ({SMOOTH_ITERS} iters): smooth")

# -- 6f. Bake photo colors into vertex colors (bilinear interpolation) --
# Sample from the ORIGINAL image for smooth gradients; use the mask to
# detect boundary vertices and blend them so no black seams appear.
smooth_verts = np.asarray(mesh_smooth.vertices)
smooth_tris  = np.asarray(mesh_smooth.triangles)

# Reverse the scale+flip to get normalised image coordinates
norm_x =  smooth_verts[:, 0] / SCALE          # 0..1
norm_y = -smooth_verts[:, 1] / SCALE          # 0..1 (un-flip)

# Convert to sub-pixel coordinates
fx = norm_x * (width - 1)
fy = norm_y * (height - 1)

# Bilinear interpolation helper
def sample_bilinear(img, fx_arr, fy_arr):
    """Sample img at sub-pixel positions with bilinear interpolation."""
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(fx_arr).astype(int), 0, w - 1)
    y0 = np.clip(np.floor(fy_arr).astype(int), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    dx = np.clip(fx_arr - x0, 0, 1).reshape(-1, 1)
    dy = np.clip(fy_arr - y0, 0, 1).reshape(-1, 1)
    c00 = img[y0, x0].astype(np.float64)
    c10 = img[y0, x1].astype(np.float64)
    c01 = img[y1, x0].astype(np.float64)
    c11 = img[y1, x1].astype(np.float64)
    return c00 * (1 - dx) * (1 - dy) + c10 * dx * (1 - dy) + \
           c01 * (1 - dx) * dy + c11 * dx * dy

# Sample colors from original image (smooth, no black edges)
colors = sample_bilinear(rgb_image, fx, fy) / 255.0

# For vertices that fall outside the face mask, find the nearest
# in-mask pixel color to avoid black spots at the boundary
mask_vals = np.zeros(len(smooth_verts))
for i in range(len(smooth_verts)):
    px = max(0, min(width - 1, int(round(fx[i]))))
    py = max(0, min(height - 1, int(round(fy[i]))))
    mask_vals[i] = mask[py, px]

# For any vertex where mask==0 (outside face), find nearest face vertex color
black_idx = np.where(mask_vals == 0)[0]
if len(black_idx) > 0:
    face_idx = np.where(mask_vals > 0)[0]
    if len(face_idx) > 0:
        from scipy.spatial import cKDTree
        tree = cKDTree(smooth_verts[face_idx, :2])
        _, nearest = tree.query(smooth_verts[black_idx, :2])
        colors[black_idx] = colors[face_idx[nearest]]
        print(f"    Fixed {len(black_idx)} boundary vertices")

# Clamp colors to valid range
colors = np.clip(colors, 0.0, 1.0)

mesh_smooth.vertex_colors = o3d.utility.Vector3dVector(colors)

# Fix normals: ensure they point towards the camera (positive Z in our space)
# Flip all triangles so winding is consistent, then recompute normals
tris_arr = np.asarray(mesh_smooth.triangles).copy()
mesh_smooth.triangles = o3d.utility.Vector3iVector(tris_arr[:, ::-1])
mesh_smooth.compute_vertex_normals()

# -- 6g. Save mesh for the viewer subprocess --
DATA_PATH = "face_mesh_data.npz"
np.savez_compressed(
    DATA_PATH,
    vertices=smooth_verts,
    triangles=np.asarray(mesh_smooth.triangles),
    colors=colors,
)
print(f"[6] Saved mesh ({len(smooth_verts)} verts, {len(smooth_tris)} faces) -> {DATA_PATH}")


# ═══════════════════════════════════════════════════════════
#  STEP 7 – Open TEXTURED 3D viewer in a separate process
# ═══════════════════════════════════════════════════════════
VIEWER_SCRIPT = r"""
import sys, numpy as np, open3d as o3d

data = np.load(sys.argv[1])
verts  = data["vertices"]
tris   = data["triangles"]
colors = data["colors"]

# Build mesh with vertex colors
mesh = o3d.geometry.TriangleMesh()
mesh.vertices      = o3d.utility.Vector3dVector(verts)
mesh.triangles     = o3d.utility.Vector3iVector(tris)
mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
mesh.compute_vertex_normals()

n_v, n_t = len(verts), len(tris)
print(f"Realistic mesh: {n_v} verts, {n_t} faces")
print("Drag to rotate | Scroll to zoom | Q / Esc to close")

vis = o3d.visualization.Visualizer()
vis.create_window(window_name="3D Face - Realistic", width=900, height=700)
vis.add_geometry(mesh)
opt = vis.get_render_option()
opt.mesh_show_wireframe = False
opt.mesh_show_back_face = True
opt.light_on = True
opt.background_color = np.array([0.15, 0.15, 0.15])
vis.run()
vis.destroy_window()
"""

print("[7] Launching textured 3D viewer ...")
proc = subprocess.Popen(
    [sys.executable, "-c", VIEWER_SCRIPT, DATA_PATH],
    cwd=sys.path[0] or ".",
)
proc.wait()
print("[7] Done!")

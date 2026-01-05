import base64
import numpy as np
import cv2
from PIL import Image, ImageEnhance
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ============================================================
# UTILITIES (Base64 <-> Image) + helper convert
# ============================================================
def b64_to_bgr_image(data_url: str) -> np.ndarray:
    b64 = data_url.split(",")[-1]
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Gagal decode gambar")
    # RGBA -> BGR
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img

def bgr_to_data_url_png(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("Gagal encode PNG")
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return "data:image/png;base64," + b64

def ensure_gray(img_bgr: np.ndarray) -> np.ndarray:
    if img_bgr.ndim == 2:
        return img_bgr
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

def ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def sanitize_k(k, default=5, odd_only=False, min_k=1, max_k=99) -> int:
    try:
        k = int(k)
    except Exception:
        k = int(default)
    k = max(min_k, min(max_k, k))
    if odd_only and (k % 2 == 0):
        k += 1
        if k > max_k:
            k = max_k if (max_k % 2 == 1) else max_k - 1
    return k

def sanitize_iter(it, default=1, min_iter=1, max_iter=30) -> int:
    try:
        it = int(it)
    except Exception:
        it = int(default)
    return max(min_iter, min(max_iter, it))

def clip_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 255).astype(np.uint8)


# ============================================================
# FITUR A. Input & Tampilan Dasar
# A.1 Upload citra (di frontend)
# A.2 Display original & current (di frontend)
# A.3 Convert grayscale
# A.4 Split RGB (R, G, B + original)
# ============================================================

# A.3 Convert grayscale
def op_to_gray(img_bgr: np.ndarray) -> np.ndarray:
    return ensure_bgr(ensure_gray(img_bgr))

# A.4 Split RGB (R, G, B + original)
def op_split_rgb(img_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    h, w = R.shape

    canvas = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)

    def put_gray(ch, y, x):
        canvas[y:y+h, x:x+w] = cv2.cvtColor(ch, cv2.COLOR_GRAY2BGR)

    put_gray(R, 0, 0)
    put_gray(G, 0, w)
    put_gray(B, h, 0)
    canvas[h:h+h, w:w+w] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # original
    return canvas


# ============================================================
# FITUR B. Image Enhancement
# B.1 Invert (negative)
# B.2 Kontras (perkalian faktor)
# B.3 Brightness (PIL ImageEnhance)
# ============================================================

# B.1 Invert (negative) pakai bitwise ~ (gaya modul)
def op_invert(img_bgr: np.ndarray) -> np.ndarray:
    inv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    inv = ~inv
    return cv2.cvtColor(inv, cv2.COLOR_RGB2BGR)

# B.2 Kontras (perkalian faktor)
def op_contrast(img_bgr: np.ndarray, factor: float) -> np.ndarray:
    f = img_bgr.astype(np.float32) * float(factor)
    return clip_u8(f)

# B.3 Brightness (PIL ImageEnhance)
def op_brightness(img_bgr: np.ndarray, factor: float) -> np.ndarray:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    enhancer = ImageEnhance.Brightness(Image.fromarray(img_rgb))
    out = enhancer.enhance(float(factor))
    out_rgb = np.array(out)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


# ============================================================
# FITUR C. Thresholding & Segmentasi Threshold (Modul 7)
# C.1 Threshold manual (cv2.threshold)
# C.2 Threshold “iteratif” versi modul: Otsu (THRESH_OTSU)
# C.3 Threshold multilevel versi modul: range threshold (cv2.inRange lower-upper)
# ============================================================

# C.1 Threshold manual
def seg_threshold_manual(img_bgr: np.ndarray, t: int, inv: bool) -> np.ndarray:
    gray = ensure_gray(img_bgr)
    mode = cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY
    _, thresh = cv2.threshold(gray, int(t), 255, mode)
    return ensure_bgr(thresh)

# C.2 Threshold iteratif (Otsu)
def seg_threshold_otsu(img_bgr: np.ndarray) -> np.ndarray:
    gray = ensure_gray(img_bgr)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ensure_bgr(thresh)

# C.3 Threshold multilevel (range threshold)
def seg_threshold_range(img_bgr: np.ndarray, lower: int, upper: int) -> np.ndarray:
    gray = ensure_gray(img_bgr)
    mask = cv2.inRange(gray, int(lower), int(upper))
    return ensure_bgr(mask)


# ============================================================
# FITUR D. Filtering (k×k dari user)
# D.1 Mean filter (cv2.blur)
# D.2 Median filter (cv2.medianBlur) — otomatis ganjil
# ============================================================

# D.1 Mean filter (cv2.blur) – default di grayscale (sesuai praktik umum modul noise)
def op_mean_filter(img_bgr: np.ndarray, k: int) -> np.ndarray:
    k = sanitize_k(k, default=3, odd_only=False)
    g = ensure_gray(img_bgr)
    out = cv2.blur(g, (k, k))
    return ensure_bgr(out)

# D.2 Median filter (cv2.medianBlur) – wajib ganjil
def op_median_filter(img_bgr: np.ndarray, k: int) -> np.ndarray:
    k = sanitize_k(k, default=3, odd_only=True, min_k=3)
    g = ensure_gray(img_bgr)
    out = cv2.medianBlur(g, k)
    return ensure_bgr(out)


# ============================================================
# FITUR E. Noise (gaya modul)
# E.1 Gaussian noise (normal + add)
# E.2 Salt & Pepper noise (loop prob, seperti modul)
# E.3 Poisson noise (seperti contoh modul)
# ============================================================

# E.1 Gaussian noise
def gaussian_noise(gray: np.ndarray, mean: float, std_dev: float) -> np.ndarray:
    noise = np.random.normal(mean, std_dev, gray.shape)
    out = gray.astype(np.float32) + noise.astype(np.float32)
    return clip_u8(out)

# E.2 Salt & Pepper noise (loop)
def salt_pepper_noise(gray: np.ndarray, prob: float) -> np.ndarray:
    output = np.copy(gray)
    thres = 1 - prob
    for i in range(gray.shape[0]):
        for j in range(gray.shape[1]):
            rdn = np.random.random()
            if rdn < prob:
                output[i][j] = 0
            elif rdn > thres:
                output[i][j] = 255
    return output

# E.3 Poisson noise
def poisson_noise(gray: np.ndarray, peak: int = 150) -> np.ndarray:
    noise_mask = np.random.poisson(gray / 255.0 * int(peak))
    out = gray.astype(np.float32) + noise_mask.astype(np.float32)
    return clip_u8(out)

def op_noise(img_bgr: np.ndarray, kind: str, params: dict) -> np.ndarray:
    g = ensure_gray(img_bgr)

    if kind == "gaussian":
        mean = float(params.get("mean", 0))
        std_dev = float(params.get("std_dev", 50))
        out = gaussian_noise(g, mean, std_dev)
        return ensure_bgr(out)

    if kind == "saltpepper":
        prob = float(params.get("prob", 0.1))
        out = salt_pepper_noise(g, prob)
        return ensure_bgr(out)

    if kind == "poisson":
        peak = int(params.get("peak", 150))
        out = poisson_noise(g, peak)
        return ensure_bgr(out)

    raise ValueError("Noise tidak dikenal (gaussian/saltpepper/poisson).")


# ============================================================
# FITUR F. Operasi Nalar (sesuai modul 4)
# F.1 NOT, AND, OR, XOR, NAND, NOR
# F.2 Menggunakan operator Python ~ & | ^
# ============================================================

def op_logic(img1_bgr: np.ndarray, img2_bgr: np.ndarray, kind: str) -> np.ndarray:
    A = img1_bgr
    B = img2_bgr if img2_bgr is not None else img1_bgr
    
    # Ensure A is BGR (3 channels)
    if A.ndim == 2:
        A = cv2.cvtColor(A, cv2.COLOR_GRAY2BGR)
    elif A.ndim == 3 and A.shape[2] == 4:
        A = cv2.cvtColor(A, cv2.COLOR_BGRA2BGR)
    
    # Ensure B is BGR (3 channels)
    if B.ndim == 2:
        B = cv2.cvtColor(B, cv2.COLOR_GRAY2BGR)
    elif B.ndim == 3 and B.shape[2] == 4:
        B = cv2.cvtColor(B, cv2.COLOR_BGRA2BGR)
    
    # Resize B to match A's dimensions
    B = cv2.resize(B, (A.shape[1], A.shape[0]))

    if kind == "not":
        return ~A
    if kind == "and":
        return (A & B)
    if kind == "or":
        return (A | B)
    if kind == "xor":
        return (A ^ B)
    if kind == "nand":
        return ~(A & B)
    if kind == "nor":
        return ~(A | B)

    raise ValueError("Operasi nalar tidak dikenal.")


# ============================================================
# FITUR G. Image Analysis
# G.1 Edge detection: Canny, Sobel, Prewitt, Roberts, LoG
# G.2 Boundary extraction: contours
# G.3 Region representation: connected components + stats
# ============================================================

# G.1 Edge detection
def edge_detection(img_bgr: np.ndarray, method: str, sigma: float = 0.33) -> np.ndarray:
    gray = ensure_gray(img_bgr)

    if method == "canny":
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        v = np.median(blur)
        lower = int(max(0, (1.0 - sigma) * v))
        upper = int(min(255, (1.0 + sigma) * v))
        edges = cv2.Canny(blur, lower, upper)
        return ensure_bgr(edges)

    if method == "sobel":
        edges_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        edges_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        mag = np.sqrt(np.power(edges_x, 2) + np.power(edges_y, 2))
        mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        return ensure_bgr(mag)

    if method == "prewitt":
        kernel_x = np.array([[-1, 0, 1],
                             [-1, 0, 1],
                             [-1, 0, 1]], dtype=np.float32)
        kernel_y = np.array([[-1, -1, -1],
                             [ 0,  0,  0],
                             [ 1,  1,  1]], dtype=np.float32)
        imgf = np.float32(gray)
        grad_x = cv2.filter2D(imgf, -1, kernel_x)
        grad_y = cv2.filter2D(imgf, -1, kernel_y)
        mag = np.sqrt(np.power(grad_x, 2) + np.power(grad_y, 2))
        mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        return ensure_bgr(mag)

    if method == "roberts":
        kernel_x = np.array([[1, 0],
                             [0, -1]], dtype=np.float32)
        kernel_y = np.array([[0, 1],
                             [-1, 0]], dtype=np.float32)
        imgf = np.float32(gray)
        grad_x = cv2.filter2D(imgf, -1, kernel_x)
        grad_y = cv2.filter2D(imgf, -1, kernel_y)
        mag = np.sqrt(np.power(grad_x, 2) + np.power(grad_y, 2))
        mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        return ensure_bgr(mag)

    if method == "log":
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Laplacian(blur, cv2.CV_8U)
        return ensure_bgr(edges)

    raise ValueError("Metode edge tidak dikenal.")

# G.2 Boundary extraction (Contours)
def boundary_extraction(img_bgr: np.ndarray, t: int) -> np.ndarray:
    gray = ensure_gray(img_bgr)
    _, bw = cv2.threshold(gray, int(t), 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(out, cnts, -1, (0, 255, 0), 2)
    return out

# G.3 Region representation (Connected Components + stats)
def region_representation(img_bgr: np.ndarray, t: int) -> np.ndarray:
    gray = ensure_gray(img_bgr)
    _, bw = cv2.threshold(gray, int(t), 255, cv2.THRESH_BINARY)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for i in range(1, num):
        x, y, w, h, area = stats[i]
        cx, cy = centroids[i]
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.circle(out, (int(cx), int(cy)), 3, (0, 0, 255), -1)
        cv2.putText(out, f"A={area}", (x, max(0, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return out


# ============================================================
# FITUR H. Morfologi (k×k & iter dari user)
# H.1 Dilasi
# H.2 Erosi
# H.3 Opening
# H.4 Closing
# H.5 Region filling (floodFill) sesuai modul
# ============================================================

def to_binary_for_morph(img_bgr: np.ndarray, tbin: int = 70) -> np.ndarray:
    """
    Morfologi modul umumnya dilakukan pada citra biner.
    Jika kamu ingin morfologi langsung ke img (BGR/gray) seperti beberapa contoh,
    ganti return di bawah dengan ensure_gray(img_bgr) (lihat catatan).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, int(tbin), 255, 0)
    return thresh

    # === Jika mau morfologi LANGSUNG tanpa biner, pakai ini:
    # return ensure_gray(img_bgr)

def morphology_ops(img_bgr: np.ndarray, kind: str, k: int, iters: int, tbin: int) -> np.ndarray:
    k = sanitize_k(k, default=5, odd_only=False)
    iters = sanitize_iter(iters, default=1)
    kernel = np.ones((k, k), np.uint8)

    img = to_binary_for_morph(img_bgr, tbin=tbin)

    # H.1 Dilasi
    if kind == "dilate":
        out = cv2.dilate(img, kernel, iterations=iters)
        return ensure_bgr(out)

    # H.2 Erosi
    if kind == "erode":
        out = cv2.erode(img, kernel, iterations=iters)
        return ensure_bgr(out)

    # H.3 Opening
    if kind == "open":
        out = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel, iterations=iters)
        return ensure_bgr(out)

    # H.4 Closing
    if kind == "close":
        out = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=iters)
        return ensure_bgr(out)

    raise ValueError("Morfologi tidak dikenal.")

# H.5 Region filling (FloodFill)
def region_filling(img_bgr: np.ndarray, t: int = 100) -> np.ndarray:
    gray = ensure_gray(img_bgr)
    _, im_th = cv2.threshold(gray, int(t), 255, cv2.THRESH_BINARY_INV)
    im_floodfill = im_th.copy()

    h, w = im_th.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(im_floodfill, mask, (0, 0), 255)

    im_floodfill_inv = cv2.bitwise_not(im_floodfill)
    im_out = im_th | im_floodfill_inv
    return ensure_bgr(im_out)


# ============================================================
# ROUTES
# ============================================================
@app.get("/")
def home():
    return render_template("index.html")

# ============================================================
# Upload endpoint - converts any image (incl. TIF) to PNG data URL
# ============================================================
@app.post("/api/upload")
def api_upload():
    """
    Menerima file gambar (termasuk TIF/TIFF) dan mengkonversinya
    ke PNG data URL agar bisa ditampilkan di browser.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    try:
        # Read file bytes
        file_bytes = file.read()
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        
        # Decode with OpenCV (supports TIF, PNG, JPG, BMP, etc.)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        
        if img is None:
            return jsonify({"error": "Gagal decode gambar. Format tidak didukung."}), 400
        
        # Handle different image types
        if img.ndim == 2:
            # Grayscale -> convert to BGR for consistency
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            # RGBA/BGRA -> BGR
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        
        # Convert to PNG data URL
        data_url = bgr_to_data_url_png(img)
        
        return jsonify({"imageDataUrl": data_url})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.post("/api/apply")
def api_apply():
    data = request.get_json(force=True)
    img_url = data["imageDataUrl"]
    op = data["op"]
    params = data.get("params", {})
    img2_url = data.get("image2DataUrl")

    img = b64_to_bgr_image(img_url)
    img2 = b64_to_bgr_image(img2_url) if img2_url else None

    try:
        # ====================================================
        # FITUR A. Input & Tampilan Dasar
        # ====================================================
        if op == "to_gray":  # A.3
            out = op_to_gray(img)
            meta = {}
        elif op == "split_rgb":  # A.4
            out = op_split_rgb(img)
            meta = {}

        # ====================================================
        # FITUR B. Image Enhancement
        # ====================================================
        elif op == "invert":  # B.1
            out = op_invert(img)
            meta = {}
        elif op == "contrast":  # B.2
            factor = float(params.get("factor", 1.5))
            out = op_contrast(img, factor)
            meta = {"factor": factor}
        elif op == "brightness":  # B.3
            factor = float(params.get("factor", 1.5))
            out = op_brightness(img, factor)
            meta = {"factor": factor}

        # ====================================================
        # FITUR C. Thresholding & Segmentasi Threshold
        # ====================================================
        elif op == "threshold_manual":  # C.1
            t = int(params.get("t", 127))
            inv = bool(params.get("inv", False))
            out = seg_threshold_manual(img, t, inv)
            meta = {"t": t, "inv": inv}
        elif op == "threshold_otsu":  # C.2
            out = seg_threshold_otsu(img)
            meta = {"method": "Otsu"}
        elif op == "threshold_range":  # C.3
            lower = int(params.get("lower", 80))
            upper = int(params.get("upper", 180))
            out = seg_threshold_range(img, lower, upper)
            meta = {"lower": lower, "upper": upper}

        # ====================================================
        # FITUR D. Filtering
        # ====================================================
        elif op == "mean":  # D.1
            k = int(params.get("k", 3))
            out = op_mean_filter(img, k)
            meta = {"k": k}
        elif op == "median":  # D.2
            k = int(params.get("k", 3))
            out = op_median_filter(img, k)
            meta = {"k": k, "note": "auto ganjil"}

        # ====================================================
        # FITUR E. Noise
        # ====================================================
        elif op == "noise":
            kind = str(params.get("kind", "gaussian"))
            out = op_noise(img, kind, params)
            meta = {"kind": kind}

        # ====================================================
        # FITUR F. Operasi Nalar
        # ====================================================
        elif op == "logic":
            kind = str(params.get("kind", "and"))
            out = op_logic(img, img2, kind)
            meta = {"kind": kind}

        # ====================================================
        # FITUR G. Image Analysis
        # ====================================================
        elif op == "edge":  # G.1
            method = str(params.get("method", "canny"))
            out = edge_detection(img, method)
            meta = {"method": method}
        elif op == "boundary":  # G.2
            t = int(params.get("t", 127))
            out = boundary_extraction(img, t)
            meta = {"t": t}
        elif op == "region":  # G.3
            t = int(params.get("t", 127))
            out = region_representation(img, t)
            meta = {"t": t}

        # ====================================================
        # FITUR H. Morfologi
        # ====================================================
        elif op == "morph":
            kind = str(params.get("kind", "dilate"))
            k = int(params.get("k", 5))
            it = int(params.get("iter", 1))
            tbin = int(params.get("tbin", 70))  # threshold biner untuk morfologi
            out = morphology_ops(img, kind, k, it, tbin)
            meta = {"kind": kind, "k": k, "iter": it, "tbin": tbin}
        elif op == "region_fill":  # H.5
            t = int(params.get("t", 100))
            out = region_filling(img, t)
            meta = {"t": t}

        else:
            return jsonify({"error": "Operasi tidak dikenal"}), 400

        return jsonify({"imageDataUrl": bgr_to_data_url_png(out), "meta": meta})

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)

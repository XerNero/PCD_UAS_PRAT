// =====================================================
// FITUR A. Input & Tampilan Dasar
// A.1 Upload citra
// A.2 Display original & current
// =====================================================
const file1 = document.getElementById("file1");
const file2 = document.getElementById("file2");
const imgOriginal = document.getElementById("imgOriginal");
const imgCurrent = document.getElementById("imgCurrent");

const btnUndo = document.getElementById("btnUndo");
const btnDownload = document.getElementById("btnDownload");
const btnResetPipeline = document.getElementById("btnResetPipeline");

const historyEl = document.getElementById("history");
const metaBox = document.getElementById("metaBox");

let originalDataUrl = null;
let currentDataUrl = null;
let image2DataUrl = null;

const stack = [];
const opsHistory = [];

function setMeta(html) { metaBox.innerHTML = html || ""; }
function refreshButtons() {
    const ok = !!currentDataUrl;
    btnUndo.disabled = stack.length === 0;
    btnDownload.disabled = !ok;
    btnResetPipeline.disabled = !ok;
}
function renderHistory() {
    historyEl.innerHTML = "";
    opsHistory.forEach((x, i) => {
        const li = document.createElement("li");
        li.textContent = `${i + 1}. ${x}`;
        historyEl.appendChild(li);
    });
}
function pushHistory(label) {
    stack.push(currentDataUrl);
    opsHistory.push(label);
    renderHistory();
    refreshButtons();
}

function readFileAsDataURL(f) {
    return new Promise((resolve, reject) => {
        const r = new FileReader();
        r.onload = () => resolve(r.result);
        r.onerror = reject;
        r.readAsDataURL(f);
    });
}

// A.1 Upload citra (with server-side conversion for TIF support)
file1.addEventListener("change", async () => {
    if (!file1.files?.[0]) return;

    const file = file1.files[0];
    const fileName = file.name.toLowerCase();

    // Check if TIF/TIFF - needs server-side conversion
    if (fileName.endsWith('.tif') || fileName.endsWith('.tiff')) {
        setMeta("Mengkonversi TIF ke PNG...");

        const formData = new FormData();
        formData.append('file', file);

        try {
            const res = await fetch('/api/upload', {
                method: 'POST',
                body: formData
            });

            const data = await res.json();
            if (!res.ok) {
                setMeta(`<b>Error:</b> ${data.error}`);
                return;
            }

            originalDataUrl = data.imageDataUrl;
            currentDataUrl = originalDataUrl;
            setMeta("TIF berhasil dikonversi ke PNG!");
        } catch (err) {
            setMeta(`<b>Error:</b> ${err.message}`);
            return;
        }
    } else {
        // For other formats, use FileReader (faster)
        originalDataUrl = await readFileAsDataURL(file);
        currentDataUrl = originalDataUrl;
    }

    // A.2 Display original & current
    imgOriginal.src = originalDataUrl;
    imgCurrent.src = currentDataUrl;

    stack.length = 0;
    opsHistory.length = 0;
    setMeta("");
    renderHistory();
    refreshButtons();
});

// Image 2 untuk operasi nalar (with TIF support + preview)
const imgImage2 = document.getElementById("imgImage2");
const img2PreviewContainer = document.getElementById("img2PreviewContainer");

file2.addEventListener("change", async () => {
    if (!file2.files?.[0]) {
        image2DataUrl = null;
        img2PreviewContainer.style.display = "none";
        return;
    }

    const file = file2.files[0];
    const fileName = file.name.toLowerCase();

    // Check if TIF/TIFF - needs server-side conversion
    if (fileName.endsWith('.tif') || fileName.endsWith('.tiff')) {
        setMeta("Mengkonversi Image 2 (TIF) ke PNG...");

        const formData = new FormData();
        formData.append('file', file);

        try {
            const res = await fetch('/api/upload', {
                method: 'POST',
                body: formData
            });

            const data = await res.json();
            if (!res.ok) {
                setMeta(`<b>Error Image2:</b> ${data.error}`);
                img2PreviewContainer.style.display = "none";
                return;
            }

            image2DataUrl = data.imageDataUrl;
            setMeta("Image 2 (TIF) berhasil dikonversi!");
        } catch (err) {
            setMeta(`<b>Error Image2:</b> ${err.message}`);
            img2PreviewContainer.style.display = "none";
            return;
        }
    } else {
        image2DataUrl = await readFileAsDataURL(file);
    }

    // Show Image 2 preview
    imgImage2.src = image2DataUrl;
    img2PreviewContainer.style.display = "flex";
    setMeta("Image 2 berhasil dimuat! Gunakan FITUR F untuk operasi nalar.");
});

// Undo
btnUndo.addEventListener("click", () => {
    if (stack.length === 0) return;
    currentDataUrl = stack.pop();
    opsHistory.pop();
    imgCurrent.src = currentDataUrl;
    setMeta("Undo 1 langkah.");
    renderHistory();
    refreshButtons();
});

// Reset pipeline -> original
btnResetPipeline.addEventListener("click", () => {
    if (!originalDataUrl) return;
    pushHistory("Reset pipeline ke Original");
    currentDataUrl = originalDataUrl;
    imgCurrent.src = currentDataUrl;
    setMeta("Pipeline reset ke Original (bisa Undo).");
});

// Download
btnDownload.addEventListener("click", () => {
    if (!currentDataUrl) return;
    const a = document.createElement("a");
    a.href = currentDataUrl;
    a.download = "pcd_output.png";
    a.click();
});

// =====================================================
// Pipeline chaining: apply operation to CURRENT
// =====================================================
async function applyOp(op, params, label) {
    if (!currentDataUrl) return alert("Upload gambar dulu!");

    pushHistory(label);

    const res = await fetch("/api/apply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            imageDataUrl: currentDataUrl,
            image2DataUrl,
            op,
            params
        })
    });

    const data = await res.json();
    if (!res.ok) {
        setMeta(`<b>Error:</b> ${data.error}`);
        return;
    }

    currentDataUrl = data.imageDataUrl;
    imgCurrent.src = currentDataUrl;

    if (data.meta && Object.keys(data.meta).length) {
        setMeta(`<b>Info:</b><pre>${JSON.stringify(data.meta, null, 2)}</pre>`);
    } else {
        setMeta("");
    }

    refreshButtons();
}

// =====================================================
// Handler tombol operasi (A–H)
// =====================================================
document.querySelectorAll("button.op").forEach(btn => {
    btn.addEventListener("click", async () => {
        const op = btn.dataset.op;
        let params = {};
        let label = op;

        // =================================================
        // FITUR A. Input & Tampilan Dasar
        // A.3 Convert grayscale
        // A.4 Split RGB
        // =================================================
        if (op === "to_gray") label = "A.3 Convert grayscale";
        if (op === "split_rgb") label = "A.4 Split RGB";

        // =================================================
        // FITUR B. Image Enhancement
        // B.1 Invert
        // B.2 Kontras
        // B.3 Brightness
        // =================================================
        if (op === "invert") label = "B.1 Invert (negative)";

        if (op === "contrast") {
            const factor = parseFloat(document.getElementById("contrastFactor").value || "2.5");
            params = { factor };
            label = `B.2 Kontras factor=${factor}`;
        }

        if (op === "brightness") {
            const factor = parseFloat(document.getElementById("brightnessFactor").value || "1.5");
            params = { factor };
            label = `B.3 Brightness factor=${factor}`;
        }

        // =================================================
        // FITUR C. Thresholding & Segmentasi Threshold
        // C.1 Manual
        // C.2 Otsu
        // C.3 Range
        // =================================================
        if (op === "threshold_manual") {
            const t = parseInt(document.getElementById("thrT").value || "127", 10);
            const inv = document.getElementById("thrInv").checked;
            params = { t, inv };
            label = `C.1 Threshold manual t=${t} inv=${inv}`;
        }

        if (op === "threshold_otsu") {
            label = "C.2 Threshold iteratif (Otsu)";
        }

        if (op === "threshold_range") {
            const lower = parseInt(document.getElementById("rangeLow").value || "80", 10);
            const upper = parseInt(document.getElementById("rangeUp").value || "180", 10);
            params = { lower, upper };
            label = `C.3 Threshold multilevel range lower=${lower} upper=${upper}`;
        }

        // =================================================
        // FITUR D. Filtering
        // D.1 Mean
        // D.2 Median
        // =================================================
        if (op === "mean" || op === "median") {
            const k = parseInt(document.getElementById("fK").value || "3", 10);
            params = { k };
            label = (op === "mean")
                ? `D.1 Mean filter k=${k}`
                : `D.2 Median filter k=${k}`;
        }

        // =================================================
        // FITUR E. Noise
        // E.1 Gaussian
        // E.2 Salt & Pepper
        // E.3 Poisson
        // =================================================
        if (op === "noise") {
            const kind = document.getElementById("noiseKind").value;
            const p1 = parseFloat(document.getElementById("nP1").value || "0");
            const p2 = parseFloat(document.getElementById("nP2").value || "50");

            if (kind === "gaussian") {
                params = { kind, mean: p1, std_dev: p2 };
                label = `E.1 Gaussian noise mean=${p1} std_dev=${p2}`;
            } else if (kind === "saltpepper") {
                params = { kind, prob: p1 };
                label = `E.2 Salt & Pepper noise prob=${p1}`;
            } else if (kind === "poisson") {
                params = { kind, peak: parseInt(p1 || "150", 10) };
                label = `E.3 Poisson noise peak=${parseInt(p1 || "150", 10)}`;
            }
        }

        // =================================================
        // FITUR F. Operasi Nalar
        // =================================================
        if (op === "logic") {
            const kind = document.getElementById("logicKind").value;
            params = { kind };
            label = `F Operasi nalar: ${kind.toUpperCase()} (~ & | ^)`;
        }

        // =================================================
        // FITUR G. Image Analysis
        // =================================================
        if (op === "edge") {
            const method = document.getElementById("edgeMethod").value;
            params = { method };
            label = `G.1 Edge detection: ${method}`;
        }

        if (op === "boundary" || op === "region") {
            const t = parseInt(document.getElementById("arT").value || "127", 10);
            params = { t };
            label = (op === "boundary")
                ? `G.2 Boundary extraction t=${t}`
                : `G.3 Region representation t=${t}`;
        }

        // =================================================
        // FITUR H. Morfologi
        // H.1 Dilasi
        // H.2 Erosi
        // H.3 Opening
        // H.4 Closing
        // H.5 Region filling
        // =================================================
        if (op === "morph") {
            const k = parseInt(document.getElementById("mK").value || "5", 10);
            const iter = parseInt(document.getElementById("mIter").value || "1", 10);
            const tbin = parseInt(document.getElementById("mTbin").value || "70", 10);
            const kind = document.getElementById("mKind").value;

            params = { k, iter, tbin, kind };

            if (kind === "dilate") label = `H.1 Dilasi k=${k} iter=${iter} tbin=${tbin}`;
            if (kind === "erode") label = `H.2 Erosi k=${k} iter=${iter} tbin=${tbin}`;
            if (kind === "open") label = `H.3 Opening k=${k} iter=${iter} tbin=${tbin}`;
            if (kind === "close") label = `H.4 Closing k=${k} iter=${iter} tbin=${tbin}`;
        }

        if (op === "region_fill") {
            const t = parseInt(document.getElementById("rfT").value || "100", 10);
            params = { t };
            label = `H.5 Region filling (FloodFill) t=${t}`;
        }

        await applyOp(op, params, label);
    });
});

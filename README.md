# PCD Web App - Pengolahan Citra Digital (UAS)

Aplikasi web untuk pengolahan citra digital berbasis Python Flask dengan OpenCV.

## Fitur

- **A. Input & Tampilan Dasar**: Upload, grayscale, split RGB
- **B. Image Enhancement**: Invert, kontras, brightness
- **C. Thresholding**: Manual, Otsu, range threshold
- **D. Filtering**: Mean filter, median filter
- **E. Noise**: Gaussian, salt & pepper, poisson
- **F. Operasi Nalar**: NOT, AND, OR, XOR, NAND, NOR
- **G. Image Analysis**: Edge detection, boundary, region
- **H. Morfologi**: Dilasi, erosi, opening, closing, region filling

## Teknologi

- Python + Flask
- OpenCV (cv2)
- NumPy
- Pillow (PIL)
- HTML + CSS + JavaScript

## Cara Menjalankan (Lokal)

```bash
cd pcd_web_uas
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
python app.py
```

Buka: http://localhost:5000

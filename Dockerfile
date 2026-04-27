# 1. Pilih OS Linux ringan dengan Python 3.10
FROM python:3.10-slim

# 2. Update Linux dan install library OS untuk OpenCV / Face Processing & Tesseract
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-ind \
    && rm -rf /var/lib/apt/lists/*

# 3. Buat folder kerja bernama /app di dalam container
WORKDIR /app

# 4. Copy file requirements.txt saja terlebih dahulu
COPY requirements.txt .

# 5. Install library Python
RUN pip install --no-cache-dir -r requirements.txt

# 6. Copy seluruh kode AI kita (app.py, folder model, dll) ke dalam /app
COPY . .

# 7. Beritahu Docker bahwa aplikasi ini akan menyala di port 5000
EXPOSE 5000

# 8. Perintah untuk menyalakan FastAPI menggunakan Uvicorn via Python module
# file main.py ada di dalam folder 'app' => 'app.main:app'
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5000"]
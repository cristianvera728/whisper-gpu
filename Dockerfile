# Usamos la imagen base compatible
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive

# Instalamos dependencias del sistema
RUN apt-get update && apt-get install -y \
    git \
    ffmpeg \
    curl \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Instalamos librerías Python
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# --- FIX CRÍTICO PARA CUDNN ---
# WhisperX/CTranslate2 necesitan encontrar las librerías cuDNN que pip ha instalado.
# Añadimos la ruta de nvidia/cudnn/lib al path del sistema.
ENV LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cublas/lib

COPY main.py .

# CAMBIO: Exponer puerto 8000
EXPOSE 8000

# CAMBIO: Arrancar uvicorn en el puerto 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
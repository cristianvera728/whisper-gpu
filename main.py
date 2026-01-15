import os
import shutil
import torch
import whisperx
# CORRECCIÓN 1: Importación explícita según documentación oficial
from whisperx.diarize import DiarizationPipeline 
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from typing import Optional
import tempfile
import gc 

# --- PARCHE DE SEGURIDAD PYTORCH (Modo Agresivo) ---
original_load = torch.load
def safe_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return original_load(*args, **kwargs)
torch.load = safe_load
print("🛡️ Parche de seguridad aplicado: FORZADO weights_only=False.")
# ---------------------------------------------------

app = FastAPI(title="WhisperX API - Optimized BS=8")

# --- CONFIGURACIÓN ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" 

# CAMBIO SOLICITADO: Batch Size en 8 (Punto medio Rendimiento/Memoria)
BATCH_SIZE = 4

# Variables globales
model_transcribe = None
diarize_model = None
HF_TOKEN = os.getenv("HF_TOKEN")

def clean_memory():
    """Función auxiliar para forzar la limpieza de VRAM"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

@app.on_event("startup")
async def load_models():
    global model_transcribe, diarize_model
    print(f"🚀 Entorno: {DEVICE} | Compute: {COMPUTE_TYPE} | Batch: {BATCH_SIZE}")
    
    # 1. Cargar Modelo Whisper (ASR)
    print("📥 Cargando modelo WhisperX Large-v2...")
    model_transcribe = whisperx.load_model("large-v2", device=DEVICE, compute_type=COMPUTE_TYPE)
    
    # 2. Cargar Modelo Diarización
    if HF_TOKEN:
        print("📥 Cargando pipeline de Diarización...")
        try:
            # CORRECCIÓN 2: Usamos la clase importada directamente
            diarize_model = DiarizationPipeline(use_auth_token=HF_TOKEN, device=DEVICE)
            print("✅ Modelos de Diarización cargados correctamente.")
        except Exception as e:
            print(f"❌ Error Diarización: {e}")
    else:
        print("⚠️ HF_TOKEN faltante. Diarización desactivada.")

@app.post("/transcribe")
async def transcribe_endpoint(
    file: UploadFile = File(...),
    num_speakers: int = Form(2),
    language_code: Optional[str] = Form(None)
):
    # Limpieza preventiva antes de empezar
    clean_memory()

    if not model_transcribe:
        raise HTTPException(status_code=503, detail="Servicio iniciándose...")

    suffix = os.path.splitext(file.filename)[1] or ".mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        # 1. Transcribir
        print(f"🎤 Procesando... (Batch: {BATCH_SIZE}) Idioma: {language_code if language_code else 'Auto'}")
        audio = whisperx.load_audio(tmp_path)
        
        result = model_transcribe.transcribe(audio, batch_size=BATCH_SIZE, language=language_code)
        detected_lang = result["language"]
        print(f"🗣️ Idioma: {detected_lang}")

        # Limpieza intermedia para liberar espacio antes de alinear
        clean_memory()

        # 2. Alinear
        print("📐 Alineando...")
        model_a, metadata = whisperx.load_align_model(language_code=detected_lang, device=DEVICE)
        result = whisperx.align(result["segments"], model_a, metadata, audio, device=DEVICE, return_char_alignments=False)
        
        # Eliminamos modelo de alineación inmediatamente
        del model_a
        clean_memory()

        # 3. Diarización
        if diarize_model:
            print(f"👥 Diarizando ({num_speakers} hablantes)...")
            diarize_segments = diarize_model(audio, min_speakers=num_speakers, max_speakers=num_speakers)
            result = whisperx.assign_word_speakers(diarize_segments, result)
        
        return {
            "status": "success",
            "language_detected": detected_lang,
            "segments": result["segments"]
        }

    except RuntimeError as e:
        # Captura específica para Out of Memory
        if "out of memory" in str(e):
            print("💥 CRITICAL: CUDA Out of Memory con Batch 8")
            clean_memory()
        print(f"🔥 Error Runtime: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

    except Exception as e:
        print(f"🔥 Error en proceso: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        clean_memory()
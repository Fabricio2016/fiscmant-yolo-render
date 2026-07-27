"""
FiscMant YOLO API — Render Fallback
Endpoint compatible con Telconet YOLO: POST /predict/redes_lan/{modelo}/json
Acepta multipart/form-data con campo 'file' (imagen)
Retorna formato idéntico a Telconet para ser drop-in replacement en n8n
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
import gdown, io, os, threading, asyncio

app = FastAPI(title="FiscMant YOLO API — Render Fallback")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("models", exist_ok=True)

# ── Modelos — nombres idénticos a Telconet YOLO ───────────────────────────────
MODELS_CONFIG = {
    "nodo_safe_city_cerrado":              {"drive_id": "1zWqG-Ydo8n37PWxePVESvuHxO5pUyxuk", "conf": 0.20},
    "fo_ingresa_al_nodo":                  {"drive_id": "1tSSKvZesgWzhhX8vKBnk-7UoxkRTgKXI", "conf": 0.20},
    "manguera_funda_sellada":              {"drive_id": "1M6GnsAqOma8JzK5KkhhYugT_lXPsdc7M", "conf": 0.20},
    "cable_concentrico_ingresando_al_nodo":{"drive_id": "12Gl0x6Y1DTlW7bge_nsJzTBBju-DF1un", "conf": 0.20},
    "roseta_instalada":                    {"drive_id": "1j6xOY3fb-1osgDkVia_yeqqlmXnxr11B", "conf": 0.20},
    "ventilador_1":                        {"drive_id": "1K5_IouYuaNGDKgv2Y7qSzzmCWBIIjcXk", "conf": 0.20},
    "ventilador_2":                        {"drive_id": "1ZUVqQ6_wqhuD02V-03XxaNDfXCEG9c1c", "conf": 0.20},
    "ventilador_3":                        {"drive_id": "1DdvtuRwS9XxveUTpNGzHTli-gwaBNLir", "conf": 0.20},
    "ventilador_4":                        {"drive_id": "12abF8szsggtzws4JBAqiB8ZnLWTTaaS6", "conf": 0.20},
    "ups_de_respaldo_pequeno":             {"drive_id": "12SHFp3842S5dfpuma7sGUzb9XFA4wVHI", "conf": 0.20},
    "bateria":                             {"drive_id": "1qVAzSbjMsYGj2mMRfi41jWB0hW1r8ItU", "conf": 0.20},
    "breaker_y_supresor_de_transientes":   {"drive_id": "1sh-LQ6s8JPzbWU2uYfxEiFTCbZyB9kCZ", "conf": 0.20},
    "ont_nodo_safecity":                   {"drive_id": "1nZ_S9Q_N667gKbFybUfIUDX38ffvD3pe", "conf": 0.20},
    "adaptador_tomacorriente_6_salidas":   {"drive_id": "14uqPMbpYOzwK8aGtlvO7q-AYUXYLsv6S", "conf": 0.20},
    "canaleta_plastica_40x25":             {"drive_id": "1UDzpw2TQ4Fy4xtc5PjpnLexIB3qRUBTQ", "conf": 0.20},
    "etiquetado_cable_utp":                {"drive_id": "1LLyuo1x9daI_DxWRAytGnr70nqEhU44I", "conf": 0.20},
    "etiquetado_conectores_dc":            {"drive_id": "1fXEsrzFPNyrUR5DMXldysz0ncTlyfGYy", "conf": 0.20},
    "nodo_abierto_interior":               {"drive_id": "1ir3bVH1b65ssVsAsc4VSMYViBcHuHdzQ", "conf": 0.20},
}

_models: dict = {}
_locks = {k: threading.Lock() for k in MODELS_CONFIG}
_descargando: set = set()


# ── Carga lazy de modelos ─────────────────────────────────────────────────────

def _model_path(name: str) -> str:
    return f"models/{name}.pt"

def _model_en_disco(name: str) -> bool:
    p = _model_path(name)
    return os.path.exists(p) and os.path.getsize(p) > 100_000

def get_model(name: str) -> YOLO:
    if name not in _models:
        with _locks[name]:
            if name not in _models:
                if not _model_en_disco(name):
                    raise HTTPException(502, detail={
                        "error": "model_loading",
                        "modelo": name,
                        "mensaje": f"Modelo '{name}' aun descargandose. Reintenta en 30 segundos."
                    })
                print(f"[{name}] Cargando en RAM...")
                m = YOLO(_model_path(name))
                m.overrides.update({"imgsz": 640, "conf": MODELS_CONFIG[name]["conf"], "device": "cpu"})
                _models[name] = m
                print(f"[{name}] Listo. Clases: {m.names}")
    return _models[name]


# ── Descarga de modelos al disco (background) ─────────────────────────────────

def _descargar(name: str):
    if name in _descargando:
        return
    _descargando.add(name)
    path = _model_path(name)
    try:
        print(f"[DESCARGA] {name}...")
        gdown.download(
            f"https://drive.google.com/uc?id={MODELS_CONFIG[name]['drive_id']}",
            path, quiet=True
        )
        if _model_en_disco(name):
            mb = round(os.path.getsize(path) / 1024 / 1024, 1)
            print(f"[DESCARGA] {name}: OK ({mb} MB)")
        else:
            print(f"[DESCARGA] {name}: FALLO — archivo incompleto")
            if os.path.exists(path):
                os.remove(path)
    except Exception as e:
        print(f"[DESCARGA] {name}: ERROR — {e}")
        if os.path.exists(path):
            os.remove(path)
    finally:
        _descargando.discard(name)

def _warmup():
    print(f"[STARTUP] Descargando {len(MODELS_CONFIG)} modelos al disco...")
    for name in MODELS_CONFIG:
        _descargar(name)
    print("[STARTUP] Descarga completa.")

@app.on_event("startup")
async def startup_event():
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, _warmup)
    print("[STARTUP] Warmup iniciado en background.")


# ── Health ────────────────────────────────────────────────────────────────────

@app.api_route("/", methods=["GET", "HEAD"])
def health(request: Request):
    if request.method == "HEAD":
        return Response(status_code=200)
    en_disco    = [k for k in MODELS_CONFIG if _model_en_disco(k)]
    en_ram      = list(_models.keys())
    descargando = list(_descargando)
    pendientes  = [k for k in MODELS_CONFIG if not _model_en_disco(k) and k not in _descargando]
    return JSONResponse({
        "status":       "ok",
        "servicio":     "FiscMant YOLO API — Render Fallback",
        "modelos_total":       len(MODELS_CONFIG),
        "modelos_en_disco":    len(en_disco),
        "modelos_en_ram":      len(en_ram),
        "descargando":         descargando,
        "pendientes":          pendientes,
        "endpoint":    "POST /predict/redes_lan/{modelo}/json",
        "modelos_disponibles": list(MODELS_CONFIG.keys()),
    })


# ── Inferencia ────────────────────────────────────────────────────────────────

def _run_detection(model: YOLO, image: Image.Image, conf: float) -> list:
    results = model(image, imgsz=640, conf=conf, verbose=False)
    detections = []
    for r in results:
        for box in r.boxes:
            class_id   = int(box.cls)
            confidence = round(float(box.conf), 4)
            class_name = model.names.get(class_id, f"clase_{class_id}")
            if confidence >= conf:
                detections.append({
                    "class_id":   class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox":       [round(c, 1) for c in box.xyxy[0].tolist()]
                })
    return detections


# ── Endpoint principal — drop-in replacement de Telconet ─────────────────────
#
#  Telconet: POST https://swagger.fis.i.telconet.net/predict/redes_lan/{modelo}/json
#  Render:   POST https://<app>.onrender.com/predict/redes_lan/{modelo}/json
#
#  Input:  multipart/form-data  campo "file" (imagen jpg/png)
#  Output: {"detections_count": N, "detections": [...]}  (igual que Telconet)

@app.post("/predict/redes_lan/{modelo}/json")
async def predict(modelo: str, file: UploadFile = File(...)):
    # Validar modelo
    if modelo not in MODELS_CONFIG:
        modelos_validos = list(MODELS_CONFIG.keys())
        raise HTTPException(404, detail={
            "error":           "modelo_no_encontrado",
            "modelo":          modelo,
            "modelos_validos": modelos_validos
        })

    # Leer imagen
    try:
        data  = await file.read()
        image = Image.open(io.BytesIO(data)).convert("RGB").resize((640, 640))
    except Exception as e:
        raise HTTPException(422, detail={"error": "imagen_invalida", "detalle": str(e)})

    # Cargar modelo (lazy)
    try:
        model = get_model(modelo)
    except HTTPException:
        # Modelo aún descargándose — respuesta inmediata sin bloquear
        return JSONResponse({
            "detections_count": 0,
            "detections":       [],
            "model_loading":    True,
            "modelo":           modelo,
            "mensaje":          f"Modelo '{modelo}' inicializando. Reintenta en 30 segundos."
        })

    # Inferencia
    try:
        conf       = MODELS_CONFIG[modelo]["conf"]
        detections = _run_detection(model, image, conf)
    except Exception as e:
        raise HTTPException(500, detail={"error": "inferencia_fallida", "detalle": str(e)})

    return JSONResponse({
        "detections_count": len(detections),
        "detections":       detections,
        "modelo":           modelo,
        "fuente":           "render_fallback"
    })


# ── Endpoint de recarga manual (por si un modelo falla en disco) ──────────────

@app.post("/admin/recargar/{modelo}")
async def recargar_modelo(modelo: str):
    if modelo not in MODELS_CONFIG:
        raise HTTPException(404, detail={"error": "modelo_no_encontrado"})
    path = _model_path(modelo)
    if os.path.exists(path):
        os.remove(path)
    if modelo in _models:
        del _models[modelo]
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, _descargar, modelo)
    return JSONResponse({"status": "descarga_iniciada", "modelo": modelo})

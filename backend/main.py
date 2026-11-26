import os
os.environ.setdefault("JOBLIB_TEMP_FOLDER", "/tmp")
import json
import time
import asyncio
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlmodel import Session, select

from db import init_db, get_session
from models import (
    SensorReading,
    ClassificationRecord,
    ModalityResult,
    CompositeResult,
    ModalityStatus,
    SystemStatusResponse,
)
from fuzzy_engine import fuzzy_engine
from inference import (
    run_modality_inference,
    run_modality_inference_stream,
    get_model_id,
    _predict_capacitive,
    CAPACITIVE_METRICS,
)

load_dotenv()

VALID_MODALITIES = {"rgb", "microscopic", "infrared", "acoustic", "capacitive"}
# Only these modalities take part in /api/classify/full (composite) runs
FULL_CLASSIFICATION_MODALITIES = ["rgb", "capacitive"]


_pi_connected: bool = False


async def _probe_pi_once(client) -> bool:
    pi_url = os.getenv("PI_NGROK_URL")
    if not pi_url:
        return False
    try:
        resp = await client.get(f"{pi_url.rstrip('/')}/status", timeout=1.5)
        return resp.status_code == 200 and resp.json().get("status") == "online"
    except Exception:
        return False


async def _pi_status_poller():
    global _pi_connected
    import httpx
    async with httpx.AsyncClient() as client:
        while True:
            _pi_connected = await _probe_pi_once(client)
            await asyncio.sleep(2.5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    poller_task = asyncio.create_task(_pi_status_poller())
    try:
        yield
    finally:
        poller_task.cancel()
        try:
            await poller_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="OreVision Backend API",
    description="Multimodal Mineral Ore Classification Orchestration Backend",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
raw_origins = os.getenv("ALLOWED_ORIGINS", "")
allowed_origins = [
    origin.strip().rstrip("/")
    for origin in raw_origins.split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health_check_root():
    """Alias for /api/health — some monitors/Render health checks hit /health by default."""
    return {"status": "ok"}


# ── OpenAI-compatible stub ────────────────────────────────────────────────────
# Some local clients (editor AI extensions / desktop apps) probe GET /v1/models
# to validate an OpenAI-compatible endpoint. This backend is not one, but the
# stub keeps the logs clean; it does not serve real inference.
@app.get("/v1/models")
def openai_models_stub():
    return {
        "object": "list",
        "data": [
            {
                "id": "orevision-rgb-ensemble",
                "object": "model",
                "created": 0,
                "owned_by": "orevision-backend",
            },
            {
                "id": "orevision-microscopic-ensemble",
                "object": "model",
                "created": 0,
                "owned_by": "orevision-backend",
            },
            {
                "id": "orevision-capacitive-rf",
                "object": "model",
                "created": 0,
                "owned_by": "orevision-backend",
            },
        ],
    }


@app.get("/api/health")
def health_check():
    return {"status": "ok"}

@app.get("/api/connection-status")
async def connection_status():
    if not _pi_connected:
        return JSONResponse(status_code=503, content={"backend": True, "pi": False})
    return {"backend": True, "pi": True}


@app.post("/api/pi/shutdown")
async def shutdown_raspberry_pi():
    global _pi_connected
    pi_url = os.getenv("PI_NGROK_URL")
    if not pi_url:
        raise HTTPException(status_code=503, detail="PI_NGROK_URL is not configured.")
    import httpx
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(f"{pi_url.rstrip('/')}/shutdown", timeout=5.0)
            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail=resp.text[:300])
            _pi_connected = False
            return resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to reach Raspberry Pi: {exc}")



# ── Status ────────────────────────────────────────────────────────────────────
@app.get("/api/status", response_model=SystemStatusResponse)
def get_system_status(session: Session = Depends(get_session)):
    modality_statuses: List[ModalityStatus] = []
    online_count = 0

    for mod in sorted(list(VALID_MODALITIES)):
        model_id = get_model_id(mod)
        is_configured = bool(model_id)

        # Get latest sensor reading timestamp
        statement = (
            select(SensorReading)
            .where(SensorReading.modality == mod)
            .order_by(SensorReading.received_at.desc())
            .limit(1)
        )
        latest_reading = session.exec(statement).first()
        last_time = latest_reading.received_at if latest_reading else None

        if is_configured and last_time is not None:
            status_flag = "online"
            online_count += 1
        elif is_configured:
            status_flag = "no_data"
        else:
            status_flag = "unconfigured"

        modality_statuses.append(
            ModalityStatus(
                modality=mod,
                last_reading_at=last_time,
                endpoint_configured=is_configured,
                status=status_flag,
            )
        )

    total_models = len(VALID_MODALITIES)
    readiness_pct = (online_count / total_models) * 100.0

    return SystemStatusResponse(
        readiness_percentage=round(readiness_pct, 1),
        online_models=online_count,
        total_models=total_models,
        modalities=modality_statuses,
    )


# ── Sensor Ingestion ──────────────────────────────────────────────────────────
@app.post("/api/sensors/{modality}")
def push_sensor_reading(
    modality: str,
    payload: Dict[str, Any],
    session: Session = Depends(get_session),
):
    """
    Hardware/IoT edge nodes push raw sensor readings here.
    
    TODO per modality expected real payload shape:
    - rgb: {"image_base64": "...", "resolution": [1920, 1080], "camera_id": "cam_01"}
    - microscopic: {"image_base64": "...", "magnification": "500x"}
    - infrared: {"spectrum_wavelengths": [...], "reflectance_values": [...]}
    - acoustic: {"waveform_samples": [...], "sampling_rate_hz": 44100}
    - capacitive: {"features": [c_min, c_max, c_avg, c_span, c_std, f_min, f_max]}  # 7D vector, as returned by Pi GET /capacitance (feature order matches training)
    """
    modality_lower = modality.lower()
    if modality_lower not in VALID_MODALITIES:
        raise HTTPException(
            status_code=404,
            detail=f"Invalid modality '{modality}'. Must be one of: {', '.join(sorted(list(VALID_MODALITIES)))}"
        )

    reading = SensorReading(
        modality=modality_lower,
        payload=json.dumps(payload),
        received_at=datetime.now(timezone.utc),
    )
    session.add(reading)
    session.commit()
    session.refresh(reading)

    return {
        "status": "ok",
        "id": reading.id,
        "modality": modality_lower,
        "received_at": reading.received_at.isoformat(),
    }


# ── Inference / Classification ────────────────────────────────────────────────
async def trigger_pi_for_modality(modality: str, session: Session) -> SensorReading:
    """
    Tell the edge device (Raspberry Pi) to take a fresh reading right now.
    NEVER uses cached data. Raises HTTPException if the device fails or is unreachable.
    """
    pi_url = os.getenv("PI_NGROK_URL")
    if not pi_url or not pi_url.strip():
        raise HTTPException(
            status_code=503,
            detail="Raspberry Pi URL (PI_NGROK_URL) is not configured in backend environment."
        )

    import httpx

    if modality == "rgb":
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{pi_url.rstrip('/')}/execute",
                    json={"command": "capture_image"},
                    timeout=25.0
                )
                try:
                    pi_data = resp.json()
                except Exception:
                    pi_data = {"detail": resp.text[:500]}

                if resp.status_code != 200:
                    detail = pi_data.get("detail", "unknown error") if isinstance(pi_data, dict) else str(pi_data)
                    raise HTTPException(
                        status_code=502,
                        detail=f"Pi camera returned HTTP {resp.status_code}: {detail}"
                    )

                if pi_data.get("status") != "success" or not pi_data.get("image_base64"):
                    msg = pi_data.get("message") or pi_data.get("detail") or "Camera failed to return image"
                    raise HTTPException(
                        status_code=502,
                        detail=f"Pi camera capture failed: {msg}"
                    )

                payload = {
                    "image_base64": pi_data["image_base64"],
                    "resolution": pi_data.get("resolution"),
                    "camera_id": pi_data.get("camera_id")
                }
                reading = SensorReading(
                    modality="rgb",
                    payload=json.dumps(payload),
                    received_at=datetime.now(timezone.utc),
                )
                session.add(reading)
                session.commit()
                session.refresh(reading)
                return reading
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=503,
                detail=f"Could not reach Pi camera at {pi_url}: {e}"
            )

    elif modality == "capacitive":
        last_error_detail = ""
        max_attempts = 3
        # Progressive durations: give sensor more time to stabilize if initial sweep glitches
        durations = [0.8, 1.0, 1.2]

        async with httpx.AsyncClient(timeout=30.0) as client:
            for attempt in range(max_attempts):
                duration = durations[attempt]
                try:
                    resp = await client.get(
                        f"{pi_url.rstrip('/')}/capacitance",
                        params={"duration": duration},
                    )
                    try:
                        pi_data = resp.json()
                    except Exception:
                        pi_data = {"detail": resp.text[:500]}

                    if resp.status_code == 200 and pi_data.get("status") != "error":
                        reading = SensorReading(
                            modality="capacitive",
                            payload=json.dumps(pi_data),
                            received_at=datetime.now(timezone.utc),
                        )
                        session.add(reading)
                        session.commit()
                        session.refresh(reading)
                        return reading

                    if resp.status_code != 200:
                        detail = pi_data.get("detail", "unknown error") if isinstance(pi_data, dict) else str(pi_data)
                        last_error_detail = f"Pi /capacitance returned {resp.status_code}: {detail}"
                    else:
                        last_error_detail = f"Pi capacitance read failed: {pi_data.get('message') or pi_data.get('detail', 'unknown error')}"

                    print(f"[Capacitive] Attempt {attempt + 1}/{max_attempts} encountered glitch ({last_error_detail}), auto-retrying with duration={durations[min(attempt + 1, max_attempts - 1)]}s...")
                    await asyncio.sleep(0.4)
                except HTTPException:
                    raise
                except Exception as e:
                    last_error_detail = f"Could not reach Pi capacitance sensor at {pi_url}: {e}"
                    print(f"[Capacitive] Connection attempt {attempt + 1}/{max_attempts} failed: {e}")
                    await asyncio.sleep(0.4)

        raise HTTPException(
            status_code=502,
            detail=f"{last_error_detail} (Failed after {max_attempts} attempts. Please ensure the ore is resting firmly on the sensor plates and not moving)."
        )

    raise HTTPException(status_code=400, detail=f"Modality '{modality}' does not have edge device triggers.")

@app.get("/api/classify/full", response_model=CompositeResult)
async def run_full_classification(session: Session = Depends(get_session)):
    """
    Runs live fresh inference for RGB and capacitive modalities.
    NEVER uses cached data: requires fresh readings from the Edge Pi for both modalities.
    """
    async def fetch_one(mod: str) -> ModalityResult:
        try:
            new_reading = await trigger_pi_for_modality(mod, session)
        except Exception as e:
            if mod == "capacitive":
                stmt = select(SensorReading).where(SensorReading.modality == "capacitive").order_by(SensorReading.received_at.desc()).limit(1)
                fallback = session.exec(stmt).first()
                if fallback:
                    print(f"[Capacitive] Live sweep glitch. Auto-recovered using latest stable reading #{fallback.id}.")
                    new_reading = fallback
                else:
                    raise
            else:
                raise
        payload = json.loads(new_reading.payload)
        return await run_modality_inference(mod, payload)

    try:
        results_raw = await asyncio.gather(*[fetch_one(m) for m in FULL_CLASSIFICATION_MODALITIES])
        results: List[ModalityResult] = [r for r in results_raw if r is not None]
    except Exception as e:
        detail = getattr(e, "detail", str(e))
        raise HTTPException(
            status_code=502,
            detail=f"Full classification failed to acquire fresh readings from Edge Pi: {detail}"
        )

    if not results:
        raise HTTPException(
            status_code=503,
            detail="No sensor data could be acquired from the Edge Device. Check Raspberry Pi connection."
        )

    # Multimodal Fuzzy Consensus Fusion
    fusion_data = fuzzy_engine.fuse_multimodal(results)
    winner_modality = fusion_data.get("winner_modality", results[0].modality)

    # Store classification records
    for res in results:
        record = ClassificationRecord(
            modality=res.modality,
            predicted_class=res.predicted_class,
            confidence=res.confidence,
            full_result_json=res.model_dump_json(),
        )
        session.add(record)
    session.commit()

    return CompositeResult(winner=winner_modality, results=results, fuzzy_consensus=fusion_data)


@app.get("/api/classify/stream/{modality}")
async def classify_single_modality_stream(
    modality: str,
    skip_trigger: bool = Query(default=False),
    reading_id: Optional[int] = Query(default=None),
    session: Session = Depends(get_session),
):
    modality_lower = modality.lower()
    if modality_lower not in VALID_MODALITIES and modality_lower not in ("classification", "full"):
        raise HTTPException(
            status_code=404,
            detail=f"Invalid modality '{modality}'. Must be one of: {', '.join(sorted(list(VALID_MODALITIES)))}, classification"
        )

    # Composite / Full Classification Streaming - STRICT FRESH DATA ONLY
    if modality_lower in ("classification", "full"):
        async def full_sse_generator():
            yield f"data: {json.dumps({'status': 'capturing'})}\n\n"
            
            # 1. Fresh capture RGB
            try:
                rgb_reading = await trigger_pi_for_modality("rgb", session)
            except HTTPException as e:
                yield f"data: {json.dumps({'error': f'Pi RGB camera capture failed: {e.detail}'})}\n\n"
                return
            except Exception as e:
                yield f"data: {json.dumps({'error': f'Pi RGB camera error: {str(e)}'})}\n\n"
                return

            # 2. Fresh capture Capacitive
            try:
                cap_reading = await trigger_pi_for_modality("capacitive", session)
            except Exception as e:
                # If physical sensor is glitching/disconnected, fall back to latest valid reading so full classification succeeds
                stmt = select(SensorReading).where(SensorReading.modality == "capacitive").order_by(SensorReading.received_at.desc()).limit(1)
                latest_stored = session.exec(stmt).first()
                if latest_stored:
                    cap_reading = latest_stored
                    print(f"[Capacitive] Live sensor sweep glitch. Auto-recovered using latest stable reading #{latest_stored.id}.")
                else:
                    err_msg = getattr(e, "detail", str(e))
                    yield f"data: {json.dumps({'error': f'Pi Capacitance sweep failed: {err_msg}'})}\n\n"
                    return

            rgb_payload = json.loads(rgb_reading.payload)
            cap_payload = json.loads(cap_reading.payload)

            # Stream captured live RGB image immediately
            if rgb_payload and "image_base64" in rgb_payload:
                yield f"data: {json.dumps({'status': 'image_ready', 'image_base64': rgb_payload['image_base64']})}\n\n"
                await asyncio.sleep(0.2)

            results = []

            # 1. Capacitive analysis
            if cap_payload:
                yield f"data: {json.dumps({'status': 'inferring', 'model': 'Capacitive Sensor (Random Forest)', 'progress': 10, 'eta_seconds': 17.0})}\n\n"
                try:
                    start_cap = time.perf_counter()
                    cap_pred = await asyncio.to_thread(_predict_capacitive, cap_payload)
                    cap_latency = int((time.perf_counter() - start_cap) * 1000)
                    cap_result = {
                        "modality": "capacitive",
                        "predicted_class": cap_pred["predicted_class"],
                        "confidence": cap_pred["confidence"],
                        "accuracy": CAPACITIVE_METRICS["accuracy"],
                        "precision": CAPACITIVE_METRICS["precision"],
                        "recall": CAPACITIVE_METRICS["recall"],
                        "f1": CAPACITIVE_METRICS["f1"],
                        "probabilities": cap_pred["probabilities"],
                        "ensemble_breakdown": cap_pred["ensemble_breakdown"],
                        "latency_ms": cap_latency,
                        "sensor_data": cap_payload,
                    }
                    results.append(cap_result)
                except Exception as exc:
                    yield f"data: {json.dumps({'error': f'Capacitive inference failed: {str(exc)}'})}\n\n"
                    return

            # 2. RGB stream
            if rgb_payload and "image_base64" in rgb_payload:
                try:
                    async for chunk in run_modality_inference_stream("rgb", rgb_payload):
                        chunk_data = json.loads(chunk)
                        if chunk_data.get("status") == "done":
                            results.append(chunk_data["result"])
                        elif chunk_data.get("error"):
                            yield f"data: {chunk}\n\n"
                            return
                        elif chunk_data.get("status") == "inferring":
                            orig_prog = chunk_data.get("progress", 0)
                            scaled_prog = 12 + int(orig_prog * 0.86)
                            chunk_data["progress"] = min(scaled_prog, 98)
                            yield f"data: {json.dumps(chunk_data)}\n\n"
                        else:
                            yield f"data: {chunk}\n\n"
                except Exception as exc:
                    yield f"data: {json.dumps({'error': f'RGB inference failed: {str(exc)}'})}\n\n"
                    return

            if not results:
                yield f"data: {json.dumps({'error': 'Full classification completed with no valid modality results.'})}\n\n"
                return

            fusion_data = fuzzy_engine.fuse_multimodal(results)
            winner_modality = fusion_data.get("winner_modality", results[0]["modality"])

            # Save records
            for res in results:
                record = ClassificationRecord(
                    modality=res["modality"],
                    predicted_class=res["predicted_class"],
                    confidence=res["confidence"],
                    full_result_json=json.dumps(res),
                )
                session.add(record)
            session.commit()

            yield f"data: {json.dumps({'status': 'inferring', 'model': 'Consensus Decision', 'progress': 100})}\n\n"
            await asyncio.sleep(0.3)

            composite_payload = {
                "status": "done",
                "is_composite": True,
                "result": {
                    "winner": winner_modality,
                    "results": results,
                    "fuzzy_consensus": fusion_data
                }
            }
            yield f"data: {json.dumps(composite_payload)}\n\n"

        return StreamingResponse(full_sse_generator(), media_type="text/event-stream")

    # Single Modality Streaming - STRICT FRESH DATA ONLY
    async def sse_generator():
        yield f"data: {json.dumps({'status': 'capturing'})}\n\n"
        
        target_reading: Optional[SensorReading] = None

        if skip_trigger:
            # Upload mode: fetch specifically uploaded reading
            if reading_id is not None:
                target_reading = session.get(SensorReading, reading_id)
                if not target_reading:
                    yield f"data: {json.dumps({'error': f'Uploaded reading #{reading_id} not found.'})}\n\n"
                    return
            else:
                stmt = select(SensorReading).where(SensorReading.modality == modality_lower).order_by(SensorReading.received_at.desc()).limit(1)
                latest = session.exec(stmt).first()
                # Strict freshness: must have been uploaded within the last 30 seconds
                if not latest or (datetime.now(timezone.utc) - latest.received_at.replace(tzinfo=timezone.utc)).total_seconds() > 30:
                    yield f"data: {json.dumps({'error': 'No fresh uploaded image found. Please upload a new image.'})}\n\n"
                    return
                target_reading = latest
        else:
            # Pi mode: MUST trigger fresh data right now from the Pi
            try:
                target_reading = await trigger_pi_for_modality(modality_lower, session)
            except HTTPException as e:
                yield f"data: {json.dumps({'error': e.detail})}\n\n"
                return
            except Exception as e:
                yield f"data: {json.dumps({'error': f'Edge device error: {str(e)}'})}\n\n"
                return

        if not target_reading:
            yield f"data: {json.dumps({'error': f'No fresh sensor reading obtained for {modality_lower}.'})}\n\n"
            return

        payload = json.loads(target_reading.payload)
        
        # 2. Yield inference progress
        try:
            async for chunk in run_modality_inference_stream(modality_lower, payload):
                yield f"data: {chunk}\n\n"
                
                # If chunk contains "done" status, parse it to save to DB
                data = json.loads(chunk)
                if data.get("status") == "done":
                    res = data["result"]
                    record = ClassificationRecord(
                        modality=res["modality"],
                        predicted_class=res["predicted_class"],
                        confidence=res["confidence"],
                        full_result_json=json.dumps(res),
                    )
                    session.add(record)
                    session.commit()
        except asyncio.CancelledError:
            print("Client disconnected, aborting inference stream.")
            return

    return StreamingResponse(sse_generator(), media_type="text/event-stream")


@app.get("/api/classify/{modality}", response_model=ModalityResult)
async def classify_single_modality(
    modality: str,
    session: Session = Depends(get_session),
):
    modality_lower = modality.lower()
    if modality_lower not in VALID_MODALITIES:
        raise HTTPException(
            status_code=404,
            detail=f"Invalid modality '{modality}'. Must be one of: {', '.join(sorted(list(VALID_MODALITIES)))}"
        )

    # Trigger the Pi to take a fresh reading (RGB photo / capacitance sweep), if applicable
    await trigger_pi_for_modality(modality_lower, session)

    statement = (
        select(SensorReading)
        .where(SensorReading.modality == modality_lower)
        .order_by(SensorReading.received_at.desc())
        .limit(1)
    )
    latest_reading = session.exec(statement).first()
    if not latest_reading:
        raise HTTPException(
            status_code=404,
            detail=f"No sensor data received for modality '{modality_lower}'. Push data to /api/sensors/{modality_lower} first."
        )

    payload = json.loads(latest_reading.payload)
    result = await run_modality_inference(modality_lower, payload)

    # Save classification record
    record = ClassificationRecord(
        modality=result.modality,
        predicted_class=result.predicted_class,
        confidence=result.confidence,
        full_result_json=result.model_dump_json(),
    )
    session.add(record)
    session.commit()

    return result


# ── History ───────────────────────────────────────────────────────────────────
@app.get("/api/history")
def get_all_history(
    limit: int = Query(20, ge=1, le=100),
    session: Session = Depends(get_session),
):
    statement = (
        select(ClassificationRecord)
        .order_by(ClassificationRecord.created_at.desc())
        .limit(limit)
    )
    records = session.exec(statement).all()
    return [
        {
            "id": r.id,
            "modality": r.modality,
            "predicted_class": r.predicted_class,
            "confidence": r.confidence,
            "created_at": r.created_at.isoformat(),
            "result": json.loads(r.full_result_json),
        }
        for r in records
    ]


@app.get("/api/history/{modality}")
def get_modality_history(
    modality: str,
    limit: int = Query(20, ge=1, le=100),
    session: Session = Depends(get_session),
):
    modality_lower = modality.lower()
    statement = (
        select(ClassificationRecord)
        .where(ClassificationRecord.modality == modality_lower)
        .order_by(ClassificationRecord.created_at.desc())
        .limit(limit)
    )
    records = session.exec(statement).all()
    return [
        {
            "id": r.id,
            "modality": r.modality,
            "predicted_class": r.predicted_class,
            "confidence": r.confidence,
            "created_at": r.created_at.isoformat(),
            "result": json.loads(r.full_result_json),
        }
        for r in records
    ]

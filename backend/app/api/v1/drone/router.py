import asyncio
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from app.dependencies import get_current_user, require_operator
from app.services.drone_service import (
    check_msp_connection,
    get_drone_attitude,
    get_drone_telemetry,
    calibrate_drone_acc,
    calibrate_drone_mag,
)
from app.services.flight_service import simulator_targets

router = APIRouter(prefix="/drone", tags=["drone"])

MAX_FRAME_BYTES = 10 * 1024 * 1024

@router.get("/status")
def get_drone_status():
    """
    Check if the SpeedyBee FC is connected over USB.
    """
    connected = check_msp_connection()
    return {"connected": connected}

@router.get("/attitude")
def get_attitude():
    """
    Get live gyro / accelerometer attitude (roll, pitch, yaw) and mag heading directly from the flight controller.
    """
    return get_drone_attitude()


@router.get("/telemetry", summary="Full iNav telemetry: attitude + GPS + battery + nav status")
def get_telemetry(_user: dict = Depends(require_operator)):
    """
    Returns the complete iNav MSP telemetry snapshot including:
    - Attitude (roll, pitch, yaw, heading, cardinal)
    - GPS (fix, num_sat, lat, lon, altitude_m, speed_ms, ground_course_deg)
    - Analog (vbat_v, rssi, amperage_a)
    - Status (armed, flight_mode_flags)
    - iNav Nav Status (nav_state, nav_state_label, nav_error, target_bearing_deg)
    - Connection metadata (connected, port, timestamp)
    """
    return get_drone_telemetry()

@router.post("/calibrate_acc")
def calibrate_acc(_user: dict = Depends(require_operator)):
    """
    Trigger hardware accelerometer calibration on the flight controller.
    """
    success = calibrate_drone_acc()
    return {"success": success}

@router.post("/calibrate_mag")
def calibrate_mag(_user: dict = Depends(require_operator)):
    """
    Trigger hardware 3D magnetometer calibration on the flight controller.
    """
    success = calibrate_drone_mag()
    return {"success": success}

@router.websocket("/ws/attitude")
async def websocket_attitude(websocket: WebSocket):
    """
    High-frequency WebSocket stream for live FC gyro attitude (25Hz).
    """
    await websocket.accept()
    try:
        while True:
            attitude = get_drone_attitude()
            await websocket.send_json(attitude)
            await asyncio.sleep(0.04)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass

@router.get("/targets")
def get_targets():
    """
    Places where a drone would add most on the newest stored day, each with a launch point outside the airports' no-drone zones.
    """
    return simulator_targets()

@router.get("/target")
def get_target():
    """
    The first of those places.
    """
    targets = simulator_targets()["targets"]
    if not targets:
        raise HTTPException(status_code=404, detail="No place for a drone flight on the stored days")
    return {"lat": targets[0]["lat"], "lon": targets[0]["lng"], "name": targets[0]["name"]}


@router.post("/haze", summary="Analyse a drone camera frame with the Dark Channel Prior and store the reading")
async def post_haze(
    image: UploadFile | None = File(None, description="JPEG/PNG camera frame (preferred: analysed server-side)"),
    haze_index: float | None = Form(None, description="Client-side haze index when no frame is sent"),
    lat: float | None = Form(None),
    lon: float | None = Form(None),
    _user: dict = Depends(require_operator),  # reports use these readings
):
    """
    Runs OpenCV DCP (dark channel, atmospheric light, guided-filter transmission) on the frame and stores the
    reading with its position; reports use the readings of the last 72 hours. Without a frame, a client-side
    haze index is stored as is.
    """
    import asyncio

    from ml_engine.report import haze

    if image is not None:
        frame = await image.read(MAX_FRAME_BYTES + 1)
        if len(frame) > MAX_FRAME_BYTES:
            raise HTTPException(status_code=413, detail="The frame is larger than 10 MB")
        try:
            reading = await asyncio.to_thread(haze.analyse_frame, frame)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        source = "drone camera (server DCP)"
    elif haze_index is not None:
        idx = max(0.0, min(1.0, haze_index))
        reading = {"haze_index": round(idx, 3), "class": haze.haze_class(idx), "transmission_mean": round(1 - idx, 3),
                   "hazy_share": None, "method": "Dark Channel Prior (client estimate)"}
        source = "drone camera (client DCP)"
    else:
        raise HTTPException(status_code=422, detail="Send an image or a haze_index")
    return haze.record_reading(reading, lat=lat, lon=lon, source=source)


@router.get("/haze", summary="Recent haze readings and their summary")
def get_haze(hours: float = 72.0, _user: dict = Depends(get_current_user)):
    from ml_engine.report import haze

    return {"summary": haze.summary(hours), "readings": haze.recent_readings(hours)[-50:]}

from fastapi import APIRouter

from app.api.v1.auth.router import router as auth_router
from app.api.v1.downscale.router import router as downscale_router
from app.api.v1.trends.router import router as trends_router
from app.api.v1.analyze.router import router as analyze_router
from app.api.v1.reports.router import router as reports_router
from app.api.v1.admin.router import router as admin_router
from app.api.v1.globe.router import router as globe_router
from app.api.v1.drone.router import router as drone_router
from app.agent.api import router as agent_router
from app.api.v1.pollutants.router import router as pollutants_router
from app.api.v1.simulator.router import router as simulator_router
from app.api.v1.evidence.router import router as evidence_router
from app.api.v1.historical.router import router as historical_router

v1_router = APIRouter()

v1_router.include_router(auth_router, prefix="/auth")
v1_router.include_router(downscale_router, prefix="/downscale")
v1_router.include_router(trends_router, prefix="/trends")
v1_router.include_router(analyze_router, prefix="/analyze")
v1_router.include_router(reports_router, prefix="/reports")
v1_router.include_router(admin_router, prefix="/admin")
v1_router.include_router(globe_router, prefix="/globe")
v1_router.include_router(drone_router)
v1_router.include_router(agent_router, prefix="/agent")
v1_router.include_router(simulator_router, prefix="/simulator")
v1_router.include_router(pollutants_router, prefix="/pollutants")
v1_router.include_router(historical_router, prefix="/historical")
v1_router.include_router(evidence_router, prefix="/evidence")

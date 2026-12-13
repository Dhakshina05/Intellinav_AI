"""Blueprint registration package for IntelliNav AI."""

from intellinav.routes.pages import pages_bp
from intellinav.routes.api import api_bp
from intellinav.routes.dataset_api import dataset_api_bp
from intellinav.routes.imu_api import imu_api_bp
from intellinav.routes.speed_api import speed_api_bp
from intellinav.routes.dead_reckoning_api import dead_reckoning_api_bp
from intellinav.routes.fusion_api import fusion_api_bp
from intellinav.routes.map_matching_api import map_matching_api_bp
from intellinav.routes.performance_api import performance_api_bp
from intellinav.routes.auth import auth_bp
from intellinav.routes.engine_api import engine_api_bp

__all__ = [
    "pages_bp",
    "api_bp",
    "dataset_api_bp",
    "imu_api_bp",
    "speed_api_bp",
    "dead_reckoning_api_bp",
    "fusion_api_bp",
    "map_matching_api_bp",
    "performance_api_bp",
    "auth_bp",
]

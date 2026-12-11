"""Entry point to run the IntelliNav AI Flask server."""

import os
from intellinav import create_app

# Select config environment (defaults to 'development')
env_name = os.environ.get("FLASK_ENV", "development")
app = create_app(env_name)

if __name__ == "__main__":
    # Read host/port from environment variables with safe local defaults
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    app.run(host=host, port=port, debug=app.config.get("DEBUG", True))

FROM quay.io/jupyter/base-notebook:python-3.11

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && \
    fix-permissions "${CONDA_DIR}" && \
    fix-permissions "/home/${NB_USER}"

RUN mkdir -p /home/jovyan/.jupyter && cat >> /home/jovyan/.jupyter/jupyter_server_config.py <<'PYEOF'
import os
from jupyter_server.auth import passwd
c.PasswordIdentityProvider.hashed_password = passwd(os.environ["JUPYTER_PASSWORD"])
PYEOF

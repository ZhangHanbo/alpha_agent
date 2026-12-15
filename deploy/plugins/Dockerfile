FROM python:3.11-slim
COPY sdk/alpha_agent_sdk/__init__.py /opt/rigo/alpha_agent_sdk/__init__.py
COPY deploy/plugins/worker.py /opt/rigo/worker.py
USER 65534:65534
WORKDIR /work

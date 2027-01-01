FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 IDEAS_MODE=live IDEAS_DATA_ROOT=/project IDEAS_STATE_DIR=/state
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m -u 10001 ideas && mkdir -p /state /project && chown ideas:ideas /state
COPY app ./app
USER ideas
EXPOSE 8000
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--no-access-log"]

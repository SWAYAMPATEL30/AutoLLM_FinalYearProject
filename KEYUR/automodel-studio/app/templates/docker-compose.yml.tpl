services:
  automodel-__JOB_ID__:
    build: .
    image: automodel-__JOB_ID__:latest
    container_name: automodel-__JOB_ID__
    ports:
      - "8000:8000"
    environment:
      - PYTHONUNBUFFERED=1
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status==200 else 1)"]
      interval: 10s
      timeout: 5s
      start_period: 120s
      retries: 12
    restart: unless-stopped

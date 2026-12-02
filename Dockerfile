FROM python:3.12-slim
WORKDIR /app
COPY app.py engine.py llm.py commands.py evaluate.py jobs.json ./
COPY static ./static
RUN useradd --create-home appuser
USER appuser
ENV HOST=0.0.0.0 PORT=8000 PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "app.py"]

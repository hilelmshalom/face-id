FROM python:3.12-slim
WORKDIR /srv
RUN pip install --no-cache-dir gunicorn==23.0.0
COPY nube.py .
COPY static/alta.html static/estilo.css static/app.js static/marca.svg static/*.woff2 ./static/
USER 65534
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 12 'nube:produccion()'"]

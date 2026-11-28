"""Identidad fija de los datasets: de dónde salen y en qué versión."""

# revisión fija: las imágenes se identifican por posición (shard, fila), que solo es estable en un commit dado
CASIA_REPO = "SaffalPoosh/casia_web_face"
CASIA_REV = "08863130fcd1bbdfcbd91442359b80b01d1db741"
CASIA_GCS_PREFIX = f"casia_web_face/{CASIA_REV}"  # copia propia en el bucket, misma estructura que HF

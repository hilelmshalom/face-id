# Face ID en vivo

Demo para la muestra de Watch Wizards. Corre en CPU con el MobileFaceNet ArcFace
entrenado en CASIA (`mbf-arcface-afin-s0`). Las vistas de alta y reconocimiento
comparten una galería en memoria de hasta 50 apodos.

## Presentar desde la notebook

Desde la raíz del repo, en una terminal de Windows con `uv` disponible:

```powershell
.\demo\iniciar.cmd --preparar
```

El primer arranque prepara el entorno de Windows. Después basta
` .\demo\iniciar.cmd` y se puede arrancar offline. El servidor verifica el
checkpoint y el detector en `D:\dataset-faceid`. Si los tenés en otro lugar,
pasá `--datos "ruta"`. Desde WSL, el equivalente con el entorno ya instalado es
`.venv/bin/python -m demo.app`.

1. Abrí [En vivo](http://localhost:8765/) en Edge o Chrome y pasá a **Alta**.
   Pedile a una persona que elija su apodo, acepte participar y encuadre solo
   su cara con buena luz. Confirmá el alta.
2. Volvé a **En vivo**, activá la cámara y pedile que vuelva al cuadro.
   El recuadro cian muestra su apodo y el coseno. Un segundo voluntario
   puede entrar sin darse de alta para mostrar el recuadro ámbar cuando queda
   por debajo del umbral. Activá **Pantalla completa** si te sirve para presentar.
3. En **Administrar tanda**, podés borrar un apodo o vaciar la galería. Al
   cerrar el proceso con **Ctrl+C**, se pierde la galería completa. Las capturas
   se procesan en memoria y la webcam no se graba.

## Alta desde Android por red local

1. Usá un teléfono como hotspot con contraseña. Conectá la notebook y el
   teléfono de alta a ese hotspot. Desactivá los datos móviles durante el
   ensayo y anotá la IPv4 asignada a Windows con `ipconfig`.
2. Antes del evento, prepará un certificado local con esa IPv4 en el SAN
   para que Chrome permita el acceso a la cámara. Por ejemplo, con
   [mkcert](https://github.com/FiloSottile/mkcert#mobile-devices), desde una
   carpeta local fuera del repo, ejecutá `mkcert <IPv4>`. Instalá solo el
   certificado público de la CA local (`rootCA.pem` en `mkcert -CAROOT`) como
   certificado de CA en el Android de alta. La clave privada queda en la
   notebook. Después del evento podés quitar la CA del teléfono.
3. Arrancá desde Windows y abrí en el Android el enlace exacto que imprime
   **Android**. Incluye un código nuevo por arranque y solo habilita altas.
   El navegador de la notebook sigue usando [localhost](http://localhost:8765/).

   ```powershell
   .\demo\iniciar.cmd --ip-alta <IPv4> --cert "C:\ruta\<IPv4>.pem" --clave "C:\ruta\<IPv4>-key.pem"
   ```

4. Verificá en el lugar que la página abre, que Chrome habilita la cámara y
   que un alta aparece sin reiniciar **En vivo**. Si Windows requiere un
   permiso de firewall, limitá TCP 8443 a la interfaz/red del hotspot. Si
   cambia la IPv4, el certificado tiene que incluir la nueva. Si falla el
   enlace, usá la vista **Alta** de la notebook con la misma galería.

## Comparar el template con la cámara

En **En vivo → Modelo, umbral y comparación**, elegí ArcFace o Triplet y un
perfil, y pulsá **Aplicar**. Cada alta calcula un vector por modelo a partir
de la misma captura. Podés alternar en medio de la tanda. Cada cara tiene una
barra de coseno entre −1 y 1 con una marca en el umbral activo. Elegí un apodo
en **Comparar con** para ver su similitud aunque otro sea el mejor candidato.
La identificación del recuadro siempre busca en toda la galería.

**Estricto** y **Flexible** se calibran por separado para cada checkpoint sobre
el mismo conjunto CASIA de galería abierta, con objetivos de hasta 1% y 5%
de falsas identificaciones en esa muestra. El perfil inicial es ArcFace
estricto. Para reproducir Triplet, agregá `--modelo mbf-triplet-afin-s0`
al comando de calibración.

## Umbral y ensayo

[calibracion.json](calibracion.json) guarda el umbral exacto y los conteos
para los archivos identificados por SHA-256. Se usó una partición fija de
CASIA val con 50 identidades de galería, una foto de alta por identidad y
sondas distintas. El criterio elegido fue hasta 1% de falsas identificaciones
entre las sondas desconocidas de esa partición. A ese corte se identificaron
correctamente 96 de 533 sondas conocidas y recibieron un apodo 19 de 1904
sondas desconocidas. Son resultados de calibración. El ensayo con iluminación,
distancia y voluntarios reales permite evaluar cómo se ve en el evento.

Para reproducir el cálculo usá `python -m demo.calibrar` desde el entorno de
la demo. Lee `derived/casia_val.parquet` y emite solamente JSON agregado.

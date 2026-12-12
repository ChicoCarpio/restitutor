# Restitutor

**Restitutor** (latín: el que restituye) es una red neuronal propia de [Mini Cookies](https://www.minicookies.net) que limpia la imagen de un código QR difícil: borroso, desteñido, con poca resolución o con sombras. Recibe el recorte ya enderezado del código y devuelve el mismo recorte con los cuadritos limpios, para que el lector de códigos lo pueda leer.

Trabaja junto con **Vestigator**, otra red propia que encuentra el QR en la foto y marca sus cuatro esquinas. En el sitio, las dos actúan solo en el [lector de códigos](https://www.minicookies.net/herramientas/lector-codigos) cuando se elige **«Esfuerzo: Alto»**, y corren enteras en el navegador: la imagen no sale de la computadora.

| Versión | Publicada | Archivo | SHA-256 |
|---|---|---|---|
| **Restitutor Phone V1** | 2026-11-28 | [`modelo/restitutor-phone-v1.onnx`](modelo/restitutor-phone-v1.onnx) (3,7 MB) | `1e9c42680976e56e2178009bdd409574958cb0f5c7dfbc114b621a6adb6bc2d0` |

## Cómo es
- **Arquitectura:** U-Net chica (canales 16-32-64-96-128), 921.633 parámetros, entrenada desde cero, sin pesos de terceros. Cada recorte se normaliza a su propio contraste antes de entrar.
- **Entrada:** `recorte` (N, 1, 256, 256), gris 0..1: el QR enderezado con un margen de un 10 % de su lado.
- **Salida:** `oscuro` (N, 1, 256, 256), 0..1: la probabilidad de que cada píxel pertenezca a un cuadrito oscuro.
- **Entrenamiento:** 40.000 pasos, lotes de 32, AdamW con ciclo único (lr máx. 1,5e-3), bfloat16, una GPU de escritorio. La respuesta correcta se conoce exacta: en los códigos generados es la matriz que se dibujó; en los reales, la que se leyó en la foto sin estropear.
- **Datos:** QR generados con el motor de QR propio de Mini Cookies sobre texturas CC0 de [ambientCG](https://ambientcg.com), y 3.831 recortes de fotos privadas (no se publican). Unos y otros se estropean a propósito: resolución, desenfoque, movimiento, contraste, sombras, brillos, ruido y JPEG.

## Resultados
Medidos con fotos que el lector de códigos no leía por sí solo, apartadas antes de entrenar:

| Fotos | Vestigator solo | Vestigator + Restitutor |
|---|---|---|
| Fotos estropeadas de prueba (623) | 107 (17,2 %) | **349 (56,0 %)** |
| Fotos reales sin lectura (2.000) | 10 (0,50 %) | **18 (0,90 %)** |

- Ninguna lectura falsa en esas pruebas.
- En validación, 5,77 % de centros de cuadrito equivocados.
- En el navegador (Edge), cuando encuentra el código tarda unos 300 ms por foto (mediana).

## Qué hay aquí
- `modelo/restitutor-phone-v1.onnx`: el modelo publicado, con los datos de autor y la licencia dentro del archivo (`metadata_props`).
- `ia/restaurar.py`: la red y el entrenamiento. `ia/datos.py`: cómo se pegan y se estropean los códigos. `ia/esquinas.py` y `ia/comun.py`: geometría y rutas. `ia/exportar.py`: la exportación a ONNX y la firma.
- Las fotos de entrenamiento no se publican, así que el entrenamiento no se puede repetir tal cual con este repositorio.

## Licencia
[Licencia de Código Fuente y Modelos de Mini Cookies 1.3](LICENSE.md). El código se puede leer y estudiar; **el modelo solo se puede usar dentro de las herramientas de minicookies.net**: no se permite copiarlo para otro uso, redistribuirlo, modificarlo, reentrenarlo ni usarlo para entrenar otros modelos sin permiso escrito. Para pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

La licencia es la misma del sitio; sus menciones a `vendor/` y `creditos.html` se refieren al repositorio [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) y a los [créditos del sitio](https://www.minicookies.net/creditos). Este repositorio no incluye código de terceros: las librerías que usa (PyTorch, ONNX y otras) se instalan aparte, cada una con su licencia.

Este repositorio no acepta contribuciones: los *pull requests* se cierran sin revisarlos. Para avisar de un error o pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados.

---

## English
**Restitutor** is a Mini Cookies in-house neural network that cleans the straightened crop of a hard QR code (blurred, faded, low resolution or shadowed) so the code reader can read it. It works with **Vestigator**, which finds the QR in the photo. On the site both run only in the code reader with **"Effort: High"**, fully inside the browser.

- Small U-Net, 921,633 parameters, trained from scratch on generated QR codes and 3,831 crops from private photos (not published).
- On held-out photos the code reader could not read: degraded test photos 17.2 % → **56.0 %** read (Vestigator alone vs. Vestigator + Restitutor); real unreadable photos 0.50 % → **0.90 %**; no false reads.
- License: [Mini Cookies Source Code and Models License 1.3](LICENSE.md) (source-available, not open source). The code may be read and studied; the model may only be used inside the tools of minicookies.net: without written permission you may not copy it for other uses, redistribute, modify or retrain it, or use it to train other models. The Spanish text of the license prevails.
- The license is the same as the site's; its references to `vendor/` and `creditos.html` point to the [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) repository and the [site credits](https://www.minicookies.net/en/creditos). This repository includes no third-party code: the libraries it uses (PyTorch, ONNX and others) are installed separately, each under its own license.
- This repository does not accept contributions: pull requests are closed without review. To report a bug or ask for a permission: [minicookies.net/contacto](https://www.minicookies.net/en/contacto).

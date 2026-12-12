"""Exporta Restitutor a ONNX con los datos de autor dentro del archivo y comprueba que calcula lo mismo que PyTorch.

  py exportar.py --carpeta <carpeta del entrenamiento dentro de RESTITUTOR_DATOS/modelos> --experimento <código>

Entra «recorte» (N,1,256,256) gris 0..1; sale «oscuro» (N,1,256,256) en 0..1 (1 = cuadrito oscuro).
"""
import argparse, hashlib, sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from comun import AQUI, MODELOS
from restaurar import Restaurador

SALIDA = AQUI.parent / 'modelo'
FECHA = '2026-11-28'

AUTOR = 'Daniels Torres Solano (Mini Cookies)'
COPYRIGHT = '© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados. All rights reserved.'
LICENCIA = ('Licencia de Código Fuente y Modelos de Mini Cookies: https://www.minicookies.net/terminos#modelos-ia. Este modelo solo se puede usar dentro de las herramientas de minicookies.net. Sin permiso escrito del titular no se permite copiarlo para otro uso, redistribuirlo, alojarlo en otro sitio, integrarlo en otro producto o servicio, modificarlo, convertirlo, reentrenarlo o ajustarlo, ni usar sus pesos o sus salidas para entrenar o destilar otro modelo. Estos datos son información sobre la gestión de derechos (Ley N.º 8039 de Costa Rica, arts. 2 bis y 63): no se pueden quitar ni alterar. / '
            "Mini Cookies Source Code and Models License: https://www.minicookies.net/en/terminos#modelos-ia. This model may only be used inside the tools of minicookies.net. Without the holder's written permission you may not copy it for any other use, redistribute it, host it elsewhere, build it into another product or service, modify, convert, retrain or fine-tune it, or use its weights or outputs to train or distil another model. This notice is rights management information (Costa Rica, Ley N.º 8039, arts. 2 bis and 63): it may not be removed or altered.")
SITIO = 'https://www.minicookies.net'
REPOSITORIO = 'https://github.com/ChicoCarpio/MiniCookies-Home'

_REALES = 'documentos privados'
_DIBUJADOS = 'códigos QR generados con el motor propio de Mini Cookies sobre texturas CC0 de ambientCG'
DATOS = {
    'nombre': 'Restitutor Phone V1',
    'descripcion': ('IA propia de Mini Cookies que limpia el recorte enderezado de un código QR borroso o desteñido para que se pueda leer. Entrenada desde cero, sin pesos de terceros. / '
                    'Mini Cookies in-house AI that cleans the straightened crop of a blurred or faded QR code so it can be read. Trained from scratch, no third-party weights.'),
    'entrada_salida': ('Entrada «recorte» (N, 1, 256, 256), gris 0..1: el QR enderezado con un margen de un 10 % de su lado; salida «oscuro» (N, 1, 256, 256) en 0..1 '
                       '(1 = cuadrito oscuro).'),
    'datos_de_entrenamiento': (f'{_DIBUJADOS[0].upper() + _DIBUJADOS[1:]} y recortes de {_REALES}, estropeados a propósito (resolución, desenfoque, movimiento, contraste, '
                               'sombras, brillos, ruido y JPEG).'),
}


class Salida(nn.Module):
    def __init__(self, red):
        super().__init__()
        self.red = red

    def forward(self, x):
        return self.red(x).sigmoid()


def firmar(ruta, experimento):
    m = onnx.load(str(ruta))
    campos = {'nombre': DATOS['nombre'], 'autor': AUTOR, 'copyright': COPYRIGHT, 'licencia': LICENCIA, 'sitio': SITIO,
              'repositorio': REPOSITORIO, 'descripcion': DATOS['descripcion'], 'experimento': experimento, 'fecha': FECHA,
              'entrada_salida': DATOS['entrada_salida'], 'datos_de_entrenamiento': DATOS['datos_de_entrenamiento']}
    m.producer_name = 'Mini Cookies'
    m.producer_version = DATOS['nombre']
    m.domain = 'net.minicookies'
    m.doc_string = f"{DATOS['nombre']} - {COPYRIGHT} {LICENCIA}"
    m.graph.doc_string = m.doc_string
    # el exportador deja en cada nodo rutas de la computadora: fuera
    for nodo in m.graph.node:
        nodo.doc_string = ''
        del nodo.metadata_props[:]
    del m.metadata_props[:]
    for k, v in campos.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, str(ruta))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--carpeta', required=True)
    ap.add_argument('--experimento', required=True)
    a = ap.parse_args()
    SALIDA.mkdir(exist_ok=True)
    torch.manual_seed(0)
    red = Restaurador()
    red.load_state_dict(torch.load(MODELOS / a.carpeta / 'mejor.pt', map_location='cpu'))
    m = Salida(red).eval()
    ruta = SALIDA / 'restitutor-phone-v1.onnx'
    torch.onnx.export(m, torch.rand(1, 1, 256, 256), str(ruta), input_names=['recorte'], output_names=['oscuro'],
                      dynamic_axes={'recorte': {0: 'lote'}, 'oscuro': {0: 'lote'}}, opset_version=17, dynamo=False)
    firmar(ruta, a.experimento)
    sesion = ort.InferenceSession(str(ruta), providers=['CPUExecutionProvider'])
    peor = 0.0
    for forma in [(1, 1, 256, 256), (3, 1, 256, 256)]:
        x = torch.rand(forma) * .6 + .2
        with torch.no_grad():
            esperado = m(x)
        peor = max(peor, float(np.abs(sesion.run(None, {'recorte': x.numpy()})[0] - esperado.numpy()).max()))
    datos = ruta.read_bytes()
    print(f'{ruta.name}: {len(datos) / 1e6:.2f} MB · mayor diferencia con PyTorch {peor:.2e}')
    print(f'  sha256 {hashlib.sha256(datos).hexdigest()}')
    print(f'  rutas de la computadora dentro del archivo: {sum(datos.count(t) for t in (b"Users", b"site-packages", b":/", b":\\"))}')


if __name__ == '__main__':
    main()

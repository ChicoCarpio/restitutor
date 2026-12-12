"""Segunda red: «mejorar la imagen». Entra el recorte enderezado de un QR (borroso, desteñido, con ruido) y sale
el mismo recorte con los cuadritos limpios, para dárselo otra vez al lector de códigos.

  py restaurar.py preparar                       # matrices de los QR reales (una vez)
  py restaurar.py entrenar --nombre restitutor --pasos 40000 [--reanudar]

La respuesta correcta se conoce exacta: en las sintéticas es la matriz que se dibujó; en las reales, la que el lector de
códigos leyó en la foto sin estropear (comprobando la huella del contenido y que el dibujo coincida con la foto).
"""
import argparse, base64, io, json, math, struct, subprocess, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter

from comun import AQUI, MODELOS, PRIV, banco, etiquetas, homografia, proyectar, ruta_cache
from datos import Muestras, perspectiva, ruido_suave

LADO = 256


def cuadro(lado, margen):
    """Las 4 esquinas del símbolo dentro de un recorte de `lado` px con `margen` (fracción del símbolo) alrededor."""
    s = lado / (1 + 2 * margen)
    a, b = margen * s, lado - margen * s
    return np.array([[a, a], [b, a], [b, b], [a, b]], float)


def dibujar_objetivo(matriz, salida_a_foto, foto_a_matriz, sobre=2):
    """La matriz ideal vista a través de la misma transformación que el recorte. Devuelve (oscuro 0..1, peso)."""
    n = matriz.shape[0]
    t = ((np.arange(LADO * sobre) + 0.5) / sobre).astype(np.float32)
    x, y = t[None, :], t[:, None]
    m = (foto_a_matriz @ salida_a_foto).astype(np.float32)
    z = m[2, 0] * x + m[2, 1] * y + m[2, 2]
    u = (m[0, 0] * x + m[0, 1] * y + m[0, 2]) / z
    v = (m[1, 0] * x + m[1, 1] * y + m[1, 2]) / z
    ui, vi = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
    dentro = (ui >= 0) & (ui < n) & (vi >= 0) & (vi < n)
    oscuro = np.zeros(u.shape, np.float32)
    oscuro[dentro] = matriz[vi[dentro], ui[dentro]] < 128
    centro = dentro & (np.abs(u - ui - .5) < .25) & (np.abs(v - vi - .5) < .25)
    junta = lambda a: a.reshape(LADO, sobre, LADO, sobre).mean((1, 3)).astype(np.float32)
    return junta(oscuro), 1 + 3 * junta(centro.astype(np.float32))


def preparar():
    """Matriz de cada QR real comprobado: se lee su recorte enderezado a buena resolución."""
    p = subprocess.Popen(['node', str(AQUI / 'matriz.mjs')], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    filas, total, n = [], 0, 0
    for f in etiquetas():
        if f['conjunto'] == 'prueba':
            continue
        with Image.open(ruta_cache(f)) as im:
            foto = im.convert('L')
        for c in f['codigos']:
            if not c['comprobado']:
                continue
            total += 1
            d = c['tamano']
            lado, margen = d * 8 + 64, 32 / (d * 8)
            h = homografia(cuadro(lado, margen), c['esquinas'])
            recorte = perspectiva(foto, h, (lado, lado), 255)
            p.stdin.write(struct.pack('<II', lado, lado) + recorte.tobytes())
            p.stdin.flush()
            hallados = [r for r in json.loads(p.stdout.readline()) if r['huella'] == c['huella'] and r['ancho'] == d == r['alto']
                        and not r['espejado']]
            if not hallados:
                continue
            bits = np.frombuffer(base64.b64decode(hallados[0]['bits']), np.uint8).reshape(d, d)
            # control: el dibujo tiene que parecerse a la foto (orientación y esquinas correctas)
            t = ((np.arange(d) + .5) * 8 + 32).astype(int)
            muestra = np.asarray(recorte, np.float32)[np.ix_(t, t)]
            parecido = np.corrcoef(muestra.ravel(), bits.ravel().astype(float))[0, 1]
            if parecido < .5:
                continue
            filas.append({'sha256': f['sha256'], 'conjunto': f['conjunto'], 'esquinas': c['esquinas'], 'tamano': d,
                          'bits': base64.b64encode(np.packbits(bits < 128).tobytes()).decode()})
            n += 1
    p.stdin.close()
    p.wait()
    (PRIV / 'matrices.jsonl').write_text(''.join(json.dumps(f) + '\n' for f in filas), encoding='utf-8')
    print(f'{n} matrices de {total} QR comprobados (sin la prueba)')


def matriz_de(f):
    d = f['tamano']
    oscuros = np.unpackbits(np.frombuffer(base64.b64decode(f['bits']), np.uint8))[:d * d].reshape(d, d)
    return ((1 - oscuros) * 255).astype(np.uint8)


class Recortes(torch.utils.data.Dataset):
    def __init__(self, reales, cuantas, semilla=0):
        self.reales, self.cuantas, self.semilla = reales, cuantas, semilla
        self.pegador = None

    def __len__(self):
        return self.cuantas

    def __getitem__(self, i):
        if self.pegador is None:
            self.pegador = Muestras([], 0)
            self.pegador.cargar_bancos()
        rng = np.random.default_rng((self.semilla, i))
        if rng.random() < .45:                 # un QR real, estropeado
            f = self.reales[int(rng.integers(len(self.reales)))]
            matriz, q = matriz_de(f), np.array(f['esquinas'], float)
            lado = np.mean(np.linalg.norm(q - np.roll(q, 1, 0), axis=1))
            c = q.mean(0)
            r = np.ptp(q, axis=0).max()
            x0, y0 = int(c[0] - r), int(c[1] - r)
            with Image.open(self.reales_ruta(f)) as im:
                trozo = im.convert('L').crop((x0, y0, int(c[0] + r), int(c[1] + r)))
            q = q - [x0, y0]
        else:                                  # uno dibujado, sobre una textura
            matriz = self.pegador.qr[int(rng.integers(len(self.pegador.qr)))]
            d = matriz.shape[0]
            lado = d * math.exp(rng.uniform(math.log(1.1), math.log(7)))
            tam = int(lado * 2.2) + 16
            ruta = self.pegador.texturas[int(rng.integers(len(self.pegador.texturas)))]
            with Image.open(ruta) as t:
                trozo = t.convert('L').resize((tam, tam))
            q = None
            for _ in range(5):
                q = self.pegador.pegar(rng, trozo, [], matriz, lado)
                if q is not None:
                    break
            if q is None:
                return self[(i + 1) % self.cuantas]
        # estropear el trozo: la resolución (px por módulo) es lo que más cuesta
        escala = 1.0
        px = lado / matriz.shape[0]
        if rng.random() < .7:
            objetivo = math.exp(rng.uniform(math.log(1.1), math.log(max(1.2, min(px, 5)))))
            escala = min(1.0, objetivo / px)
        if escala < 1:
            antes = trozo.size
            trozo = trozo.resize((max(8, round(trozo.width * escala)), max(8, round(trozo.height * escala))),
                                 Image.Resampling.BOX if rng.random() < .6 else Image.Resampling.BILINEAR)
            q = q * [trozo.width / antes[0], trozo.height / antes[1]]
        trozo = self.degradar(rng, trozo)
        # enderezar con las esquinas un poco erradas, como las daría el localizador
        s = np.mean(np.linalg.norm(q - np.roll(q, 1, 0), axis=1))
        visto = q + rng.normal(0, rng.uniform(0, .018) * s, (4, 2))
        margen = rng.uniform(.06, .16)
        salida_a_foto = homografia(cuadro(LADO, margen), visto)
        recorte = perspectiva(trozo, salida_a_foto, (LADO, LADO), 255)
        n = matriz.shape[0]
        foto_a_matriz = homografia(q, np.array([[0, 0], [n, 0], [n, n], [0, n]], float))
        objetivo, peso = dibujar_objetivo(matriz, salida_a_foto / salida_a_foto[2, 2], foto_a_matriz)
        return (torch.from_numpy(np.asarray(recorte, np.uint8).copy()), torch.from_numpy(objetivo), torch.from_numpy(peso))

    @staticmethod
    def reales_ruta(f):
        return ruta_cache(f)

    @staticmethod
    def degradar(rng, im):
        if rng.random() < .55:
            im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.5)))
        a = np.asarray(im, np.float32)
        h, w = a.shape
        if rng.random() < .15:
            n, ang = int(rng.integers(2, 6)), rng.uniform(0, math.pi)
            suma = np.zeros_like(a)
            for k in range(n):
                t = k - (n - 1) / 2
                suma += np.roll(a, (round(t * math.sin(ang)), round(t * math.cos(ang))), (0, 1))
            a = suma / n
        if rng.random() < .7:
            a = (a - a.mean()) * rng.uniform(.3, 1.2) + a.mean() + rng.uniform(-35, 35)
        if rng.random() < .3:
            a = a * (1 + (ruido_suave(rng, w, h, int(rng.integers(2, 6))) - .5) * rng.uniform(.3, 1.0))
        if rng.random() < .25:
            blanco = np.clip((ruido_suave(rng, w, h, int(rng.integers(5, 14))) - .55) * rng.uniform(1.5, 3.5), 0, .85)
            a = a + (np.percentile(a, 92) - a) * blanco
        if rng.random() < .5:
            a = a + rng.standard_normal(a.shape, dtype=np.float32) * rng.uniform(2, 15)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        if rng.random() < .4:
            t = io.BytesIO()
            im.save(t, 'JPEG', quality=int(rng.integers(20, 85)))
            im = Image.open(t).convert('L')
        return im


class Bloque(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(a, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.Hardswish(),
                               nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.Hardswish())

    def forward(self, x):
        return self.f(x)


class Restaurador(nn.Module):
    """U-Net chica. Entra (B,1,256,256) en [0,1]; sale el «cuánto de oscuro» de cada píxel, sin sigmoide."""

    def __init__(self, canales=(16, 32, 64, 96, 128)):
        super().__init__()
        c = canales
        self.baja = nn.ModuleList([Bloque(1, c[0])] + [Bloque(c[i - 1], c[i]) for i in range(1, len(c))])
        self.sube = nn.ModuleList([Bloque(c[i] + c[i + 1], c[i]) for i in range(len(c) - 1)])
        self.fin = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        # cada recorte, estirado a su propio contraste
        media = x.mean((2, 3), keepdim=True)
        x = (x - media) / x.std((2, 3), keepdim=True).clamp_min(.04)
        saltos = []
        for k, b in enumerate(self.baja):
            x = b(x if k == 0 else F.max_pool2d(x, 2))
            saltos.append(x)
        for k in range(len(self.sube) - 1, -1, -1):
            x = self.sube[k](torch.cat([saltos[k], F.interpolate(x, size=saltos[k].shape[-2:], mode='bilinear', align_corners=False)], 1))
        return self.fin(x)


def entrenar(nombre, pasos, lote, lr, reanudar, procesos, cada, inicio=None, rep=0):
    carpeta = MODELOS / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    todas = [json.loads(l) for l in (PRIV / 'matrices.jsonl').open(encoding='utf-8')]
    ent = [f for f in todas if f['conjunto'] == 'entrenamiento']
    extra = PRIV / 'matrices-recuperadas.jsonl'
    if rep and extra.exists():      # matrices de las fotos difíciles recuperadas (recuperadas.py), repetidas
        ent += [f for f in map(json.loads, extra.open(encoding='utf-8')) if f['conjunto'] == 'entrenamiento'] * rep
    val = [f for f in todas if f['conjunto'] == 'validacion']
    torch.manual_seed(2)
    torch.backends.cudnn.benchmark = True
    m = Restaurador().cuda()
    if inicio:
        m.load_state_dict(torch.load(MODELOS / inicio / 'mejor.pt'))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=pasos, pct_start=0.05, final_div_factor=200)
    hechos, mejor = 0, 9.0
    if reanudar and (carpeta / 'ultimo.pt').exists():
        e = torch.load(carpeta / 'ultimo.pt', weights_only=False)
        m.load_state_dict(e['modelo']); opt.load_state_dict(e['opt']); plan.load_state_dict(e['plan'])
        hechos, mejor = e['paso'], e['mejor']
    cargador = torch.utils.data.DataLoader(Recortes(ent, (pasos - hechos) * lote, 500 + hechos), batch_size=lote, num_workers=procesos,
                                           drop_last=True, persistent_workers=True, prefetch_factor=4, pin_memory=True)
    control = torch.utils.data.DataLoader(Recortes(val, 1024, 99), batch_size=lote, num_workers=2)
    control = [b for b in control]
    print(f'{sum(p.numel() for p in m.parameters())} parámetros · {len(ent)} matrices reales · validación {len(val)} · pasos {hechos}->{pasos}', flush=True)
    t0, suma, paso = time.time(), 0.0, hechos
    for x, y, peso in cargador:
        m.train()
        x = x.cuda(non_blocking=True).float().div_(255).unsqueeze(1)
        y, peso = y.cuda(non_blocking=True).unsqueeze(1), peso.cuda(non_blocking=True).unsqueeze(1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = m(x)
        perdida = (F.binary_cross_entropy_with_logits(z.float(), y, reduction='none') * peso).sum() / peso.sum()
        if not torch.isfinite(perdida):
            raise SystemExit(f'pérdida no finita en el paso {paso}')
        opt.zero_grad(set_to_none=True)
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt.step(); plan.step()
        paso += 1
        suma += perdida.item()
        if paso % 500 == 0:
            print(f'paso {paso}  pérdida {suma / 500:.4f}  {(paso - hechos) / (time.time() - t0):.1f} pasos/s', flush=True)
            suma = 0.0
        if paso % cada == 0 or paso == pasos:
            m.eval()
            mal = n = 0
            with torch.no_grad():
                for x, y, peso in control:
                    x = x.cuda().float().div_(255).unsqueeze(1)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        z = m(x)
                    centro = peso.cuda() > 3
                    mal += (((z[:, 0] > 0) != (y.cuda() > .5)) & centro).sum().item()
                    n += centro.sum().item()
            error = mal / max(n, 1)
            print(f'== paso {paso}  validación: {error * 100:.2f} % de centros de cuadrito equivocados', flush=True)
            if error < mejor:
                mejor = error
                torch.save(m.state_dict(), carpeta / 'mejor.pt')
            torch.save({'modelo': m.state_dict(), 'opt': opt.state_dict(), 'plan': plan.state_dict(), 'paso': paso, 'mejor': mejor},
                       carpeta / 'ultimo.tmp')
            (carpeta / 'ultimo.tmp').replace(carpeta / 'ultimo.pt')
    print('fin', flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('modo', choices=['preparar', 'entrenar'])
    ap.add_argument('--nombre', default='restitutor')
    ap.add_argument('--pasos', type=int, default=40000)
    ap.add_argument('--lote', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--procesos', type=int, default=8)
    ap.add_argument('--cada', type=int, default=2000)
    ap.add_argument('--reanudar', action='store_true')
    ap.add_argument('--inicio', help='nombre del modelo propio del que partir (ajuste fino)')
    ap.add_argument('--rep', type=int, default=0, help='repeticiones de las matrices recuperadas (0 = no se usan)')
    a = ap.parse_args()
    if a.modo == 'preparar':
        preparar()
    else:
        entrenar(a.nombre, a.pasos, a.lote, a.lr, a.reanudar, a.procesos, a.cada, a.inicio, a.rep)

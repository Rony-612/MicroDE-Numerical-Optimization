"""
resumen_resultados.py

Recorre resultados/D{dim}/{funcion}_D{dim}.pkl y saca un resumen COMPACTO
en texto plano (para copiar/pegar en el chat, sin subir los .pkl pesados).

Uso:
    python resumen_resultados.py                # todo lo que exista
    python resumen_resultados.py --dim 50        # solo D=50
    python resumen_resultados.py --dim 50 --fn F20   # una función puntual

Ejecutar desde la carpeta del proyecto (donde vive resultados/).
"""
import os
import glob
import pickle
import argparse
import numpy as np

ALGORITMOS = ["DE_rand1", "DE_best1", "microDE_rand1", "microDE_best1",
              "SA_microDE_rand1", "SA_microDE_best1"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "resultados")


class _Placeholder:
    """Sustituto inofensivo para clases que no se pueden importar (p. ej. objetos
    sklearn.Pipeline guardados en 'landscapes'). No necesitamos esos objetos
    para el resumen, así que los reemplazamos en vez de exigir sklearn instalado."""
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__ = state if isinstance(state, dict) else {}

    def __reduce__(self):
        return (_Placeholder, ())


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, ModuleNotFoundError, AttributeError):
            return _Placeholder


def cargar(path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()


def resumir_funcion(path):
    data = cargar(path)
    corridas = data["corridas"]
    max_fes = data["max_fes"]
    fn = data["funcion"]
    dim = data["dimension"]

    print(f"\n=== {fn}  D={dim}  (max_fes={max_fes:,}, n_corridas={len(corridas)}) ===")
    header = f"{'Algoritmo':<18}{'Mediana':>14}{'IQR':>12}{'t_med(s)':>10}{'real_FES':>10}{'ahorro%':>9}"
    print(header)
    print("-" * len(header))

    for alg in ALGORITMOS:
        mejores = np.array([c[alg]["mejor"] for c in corridas])
        tiempos = np.array([c[alg]["tiempo"] for c in corridas])
        mediana = np.median(mejores)
        iqr = np.percentile(mejores, 75) - np.percentile(mejores, 25)
        t_med = np.median(tiempos)

        if "real_fes" in corridas[0][alg]:
            real_fes = np.array([c[alg]["real_fes"] for c in corridas])
            real_fes_med = np.median(real_fes)
            ahorro = 100 * (1 - real_fes_med / max_fes)
            real_str = f"{real_fes_med:.0f}"
            ahorro_str = f"{ahorro:.1f}"
        else:
            real_str = "-"
            ahorro_str = "-"

        print(f"{alg:<18}{mediana:>14.4e}{iqr:>12.2e}{t_med:>10.2f}{real_str:>10}{ahorro_str:>9}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=None, help="Filtrar por dimensión (10, 30, 50)")
    ap.add_argument("--fn", type=str, default=None, help="Filtrar por función (ej. F20)")
    args = ap.parse_args()

    patron = os.path.join(OUTPUT_DIR, f"D{args.dim}" if args.dim else "D*", "*.pkl")
    archivos = sorted(glob.glob(patron))

    if args.fn:
        archivos = [a for a in archivos if os.path.basename(a).startswith(args.fn + "_")]

    if not archivos:
        print(f"No se encontraron .pkl en {OUTPUT_DIR} con esos filtros.")
        return

    for path in archivos:
        try:
            resumir_funcion(path)
        except Exception as e:
            print(f"[ERROR] {path}: {e}")


if __name__ == "__main__":
    main()
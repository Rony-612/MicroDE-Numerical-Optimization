import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import pickle
import numpy as np
from joblib import Parallel, delayed
from benchmark import benchmark_funciones, get_bounds
from funciones import ejecutar_corrida
import warnings

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*"
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN EXPERIMENTAL
# ─────────────────────────────────────────────────────────────────────────────

DIMENSIONES   = [10,30,50]
NUM_CORRIDAS  = 33
MAX_FES_POR_D = 10_000          # se multiplica por D

# Parámetros DE
F_FACTOR = 0.5
CR = 0.9

# Tamaños de población
# NOTA: el comentario original decía "NP recomendado CEC = 10*D" pero la
# fórmula usaba NP = D (10*D/10). Se deja explícito con un switch para que
# decidas a propósito cuál usar, en vez de que quede ambiguo en el paper.
NP_DE_MODO    = "D"             # "D"  -> NP = D   (lo que corrió hasta ahora)
                                 # "10D" -> NP = 10*D (recomendación CEC clásica)
TAM_POB_MICRO = 5               # µDE / SA-µDE: micro población
REINICIO_CADA = 30              # generaciones entre reinicios de µDE

# Paralelismo: cuántos cores usar (-1 = todos)
N_JOBS = -1

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(BASE_DIR, "resultados_RF")
FIGURAS_DIR = os.path.join(BASE_DIR, "figuras")


def _tam_pob_de(dim):
    if NP_DE_MODO == "10D":
        return 10 * dim
    return max(10, dim)


# ─────────────────────────────────────────────────────────────────────────────
# VERIFICACIÓN DE BOUNDS ANTES DE CORRER (corre una sola vez, imprime y sigue)
# ─────────────────────────────────────────────────────────────────────────────

def verificar_bounds(dim):
    funciones = benchmark_funciones(dim)
    print(f"\n--- Bounds resueltos para D={dim} (verifica antes de lanzar todo el batch) ---")
    for nombre_fn, funcion in funciones.items():
        bounds = get_bounds(nombre_fn, dim, funcion)
        lb, ub = bounds[0]
        print(f"  {nombre_fn:<5} -> [{lb:g}, {ub:g}]")
    print("--- fin verificación de bounds ---\n")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def ruta_resultado(dim, nombre_fn):
    return os.path.join(OUTPUT_DIR, f"D{dim}", f"{nombre_fn}_D{dim}.pkl")


def ya_existe(dim, nombre_fn):
    path = ruta_resultado(dim, nombre_fn)
    existe = os.path.exists(path)
    print(f"{nombre_fn} -> {path} -> {existe}")
    return existe


def guardar(dim, nombre_fn, data):
    path = ruta_resultado(dim, nombre_fn)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print(f"  Guardado: {path}")


def cargar(dim, nombre_fn):
    with open(ruta_resultado(dim, nombre_fn), "rb") as f:
        return pickle.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# CORRIDA PARALELA DE UNA FUNCIÓN
# ─────────────────────────────────────────────────────────────────────────────

def _corrida_wrapper(idx, nombre_fn, dim, max_fes):
    funciones = benchmark_funciones(dim)
    funcion = funciones[nombre_fn]
    # Se pasa `funcion` para que get_bounds intente leer los bounds propios
    # de opfunu primero, y solo caiga a la tabla manual si no los encuentra.
    bounds = get_bounds(nombre_fn, dim, funcion)

    tam_pob_de = _tam_pob_de(dim)

    return ejecutar_corrida(
        corrida_idx  = idx,
        funcion = funcion,
        bounds = bounds,
        dimension = dim,
        tam_pob_de = tam_pob_de,
        tam_pob_micro= TAM_POB_MICRO,
        max_fes = max_fes,
        f = F_FACTOR,
        cr = CR,
        reinicio_cada= REINICIO_CADA,
    )


def ejecutar_funcion(nombre_fn, dim, max_fes):
    """Corre NUM_CORRIDAS corridas en paralelo para una función."""
    if ya_existe(dim, nombre_fn):
        print(f"  [SKIP] {nombre_fn} D={dim} ya existe.")
        return cargar(dim, nombre_fn)

    print(f"\n{'='*60}")
    print(f"  Función: {nombre_fn}  |  D={dim}  |  Max FES={max_fes:,}")
    print(f"{'='*60}")

    corridas = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(_corrida_wrapper)(i, nombre_fn, dim, max_fes)
        for i in range(1, NUM_CORRIDAS + 1)
    )

    data = {
        "funcion"  : nombre_fn,
        "dimension": dim,
        "max_fes"  : max_fes,
        "corridas" : corridas,
    }
    guardar(dim, nombre_fn, data)
    return data


# MAIN
def main():
    np.random.seed(42)

    for dim in DIMENSIONES:
        verificar_bounds(dim)
        max_fes = MAX_FES_POR_D * dim
        funciones_dim = benchmark_funciones(dim)

        for nombre_fn in funciones_dim:
            ejecutar_funcion(nombre_fn, dim, max_fes)

    print("\n Experimentos completados.")


if __name__ == "__main__":
    main()
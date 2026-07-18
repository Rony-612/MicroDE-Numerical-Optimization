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

DIMENSIONES   = [10]
NUM_CORRIDAS  = 3
MAX_FES_POR_D = 10_000          # se multiplica por D

# Parámetros DE
F_FACTOR = 0.5
CR = 0.9

# Tamaños de población
TAM_POB_DE    = 10              # DE clásico: NP recomendado CEC = 10*D, pero 10 como base micro
TAM_POB_MICRO = 5               # µDE / SA-µDE: micro población
REINICIO_CADA = 30              #generaciones entre reinicios de µDE

# Paralelismo: cuántos cores usar (-1 = todos)
N_JOBS = 1

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(BASE_DIR, "resultados")
FIGURAS_DIR = os.path.join(BASE_DIR, "figuras")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def ruta_resultado(dim, nombre_fn):
    return os.path.join(OUTPUT_DIR, f"D{dim}", f"{nombre_fn}_D{dim}.pkl")


def ya_existe(dim, nombre_fn):
    return os.path.exists(ruta_resultado(dim, nombre_fn))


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
    bounds = get_bounds(nombre_fn, dim)

    # Para DE clásico usamos NP = 10*D (estándar CEC), para micro = TAM_POB_MICRO
    tam_pob_de = max(10, 10 * dim // 10)   # 10*D/10 = D, mínimo 10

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
        max_fes = MAX_FES_POR_D * dim
        funciones_dim = benchmark_funciones(dim)
        funciones_dim = {"F3": funciones_dim["F3"]}

        for nombre_fn in funciones_dim:
            ejecutar_funcion(nombre_fn, dim, max_fes)

    print("\n Experimentos completados.")


if __name__ == "__main__":
    main()
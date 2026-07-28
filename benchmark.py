import warnings
import numpy as np
from opfunu.cec_based.cec2005 import (
    F12005, F22005, F32005, F42005, F52005, F62005, F72005, F82005, F92005, F102005,
    F112005, F122005, F132005, F142005, F152005, F162005, F172005, F182005, F192005,
    F202005, F212005, F222005, F232005, F242005, F252005,
)

# ─────────────────────────────────────────────────────────────────────────────
# BOUNDS CEC2005
#
# ANTES: solo F8 y F15 tenían un rango "especial", todo lo demás caía en el
# default (-100, 100). Eso es incorrecto para buena parte del benchmark
# (Suganthan et al. 2005, "Problem Definitions and Evaluation Criteria for
# the CEC 2005 Special Session on Real-Parameter Optimization"):
#
#   F9,F10  (Rastrigin / Rastrigin rotada)         -> [-5, 5]
#   F11     (Weierstrass)                          -> [-0.5, 0.5]
#   F12     (Schwefel 2.13)                        -> [-pi, pi]
#   F13     (F8F2 expandida, Griewank+Rosenbrock)   -> [-3, 1]
#   F15-F25 (todas las de composición híbrida)      -> [-5, 5]
#   F7      ("sin bounds" en el paper original;      caja práctica amplia
#             para poder muestrear con LHS)          -> [-600, 600]
#
# Un caso como F12 en [-100,100] en vez de [-pi,pi] agranda el espacio de
# búsqueda ~30x respecto al oficial: la comparación deja de ser CEC2005 real.
# ─────────────────────────────────────────────────────────────────────────────

CEC2005_BOUNDS_TABLE = {
    "F1":  (-100.0, 100.0),
    "F2":  (-100.0, 100.0),
    "F3":  (-100.0, 100.0),
    "F4":  (-100.0, 100.0),
    "F5":  (-100.0, 100.0),
    "F6":  (-100.0, 100.0),
    "F7":  (-600.0, 600.0),      # "sin bounds" oficialmente; caja práctica
    "F8":  ( -32.0,  32.0),      # Ackley generalizado
    "F9":  (  -5.0,   5.0),      # Rastrigin
    "F10": (  -5.0,   5.0),      # Rastrigin rotada
    "F11": (  -0.5,   0.5),      # Weierstrass
    "F12": (-np.pi, np.pi),      # Schwefel 2.13
    "F13": (  -3.0,   1.0),      # F8F2 expandida
    "F14": (-100.0, 100.0),      # Scaffer's F6 expandida
    **{f"F{i}": (-5.0, 5.0) for i in range(15, 26)},   # composición híbrida F15-F25
}

# Se conserva por compatibilidad con quien todavía importe estos nombres.
CEC2005_BOUNDS_DEFAULT = (-100.0, 100.0)
CEC2005_BOUNDS_SPECIAL = CEC2005_BOUNDS_TABLE


def _bounds_desde_opfunu(funcion_obj):
    """
    Intenta leer los bounds directamente del objeto opfunu ya instanciado
    (más confiable que cualquier tabla escrita a mano, porque es lo que la
    propia librería usa internamente). Devuelve (lb, ub) o None si no logra
    extraer nada usable.
    """
    if funcion_obj is None:
        return None

    for attr in ("bounds", "x_bounds", "lb_ub"):
        val = getattr(funcion_obj, attr, None)
        if val is None:
            continue
        try:
            arr = np.array(val, dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 2:
                # Caja simétrica esperada: mismo lb/ub en todas las dims.
                return float(arr[0, 0]), float(arr[0, 1])
        except Exception:
            pass

    lb, ub = getattr(funcion_obj, "lb", None), getattr(funcion_obj, "ub", None)
    if lb is not None and ub is not None:
        try:
            return float(np.ravel(lb)[0]), float(np.ravel(ub)[0])
        except Exception:
            pass

    return None


def get_bounds(nombre_funcion, dimension, funcion_obj=None):
    """
    Devuelve array (dimension, 2) con [lb, ub] para la función dada.

    Prioridad:
      1) bounds propios del objeto opfunu, si se pasa `funcion_obj`
         (fuente más confiable).
      2) tabla CEC2005 verificada (CEC2005_BOUNDS_TABLE).
      3) default (-100, 100) con warning, solo si la función no está
         en la tabla (no debería pasar para F1-F25).
    """
    par = _bounds_desde_opfunu(funcion_obj)

    if par is None:
        if nombre_funcion in CEC2005_BOUNDS_TABLE:
            par = CEC2005_BOUNDS_TABLE[nombre_funcion]
        else:
            warnings.warn(
                f"[get_bounds] Sin bounds conocidos para {nombre_funcion}, "
                f"usando default (-100, 100). Verifica manualmente."
            )
            par = CEC2005_BOUNDS_DEFAULT

    lb, ub = par
    return np.array([[lb, ub]] * dimension)


def benchmark_funciones(dimension):
    """
    Devuelve un diccionario con las 25 funciones CEC 2005 instanciadas.
    """
    return {
        "F1":  F12005(ndim=dimension),
        "F2":  F22005(ndim=dimension),
        "F3":  F32005(ndim=dimension),
        "F4":  F42005(ndim=dimension),
        "F5":  F52005(ndim=dimension),
        "F6":  F62005(ndim=dimension),
        "F7":  F72005(ndim=dimension),
        "F8":  F82005(ndim=dimension),
        "F9":  F92005(ndim=dimension),
        "F10": F102005(ndim=dimension),
        "F11": F112005(ndim=dimension),
        "F12": F122005(ndim=dimension),
        "F13": F132005(ndim=dimension),
        "F14": F142005(ndim=dimension),
        "F15": F152005(ndim=dimension),
        "F16": F162005(ndim=dimension),
        "F17": F172005(ndim=dimension),
        "F18": F182005(ndim=dimension),
        "F19": F192005(ndim=dimension),
        "F20": F202005(ndim=dimension),
        "F21": F212005(ndim=dimension),
        "F22": F222005(ndim=dimension),
        "F23": F232005(ndim=dimension),
        "F24": F242005(ndim=dimension),
        "F25": F252005(ndim=dimension),
    }


# Agrupación
FUNCIONES_UNIMODAL     = [f"F{i}" for i in range(1, 6)]
FUNCIONES_MULTIMODAL   = [f"F{i}" for i in range(6, 13)]
FUNCIONES_MULTIMODAL_E = [f"F{i}" for i in range(13, 16)]
FUNCIONES_HIBRIDAS     = [f"F{i}" for i in range(16, 26)]
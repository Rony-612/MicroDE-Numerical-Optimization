import numpy as np
from opfunu.cec_based.cec2005 import (F12005, F22005, F32005, F42005, F52005, F62005, F72005, F82005, F92005, F102005,
    F112005, F122005, F132005, F142005, F152005, F162005, F172005, F182005, F192005, F202005, F212005, F222005, F232005, 
    F242005, F252005,)

CEC2005_BOUNDS_DEFAULT = (-100.0, 100.0)

CEC2005_BOUNDS_SPECIAL = {
    "F8":  (-32.0,  32.0),   # Ackley generalizado
    "F15": (-5.0,    5.0),   # Híbrida con Schwefel
}


def get_bounds(nombre_funcion, dimension):
    """
    Devuelve array (dimension, 2) con [lb, ub] para la función dada.
    """
    if nombre_funcion in CEC2005_BOUNDS_SPECIAL:
        lb, ub = CEC2005_BOUNDS_SPECIAL[nombre_funcion]
    else:
        lb, ub = CEC2005_BOUNDS_DEFAULT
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
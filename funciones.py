import warnings
import time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from scipy.stats import qmc
warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in divide",
    category=RuntimeWarning,
)


# INICIALIZACIÓN LHS
def inicializar_lhs(tam_poblacion, dimension, bounds):
    """
    Inicializa la población con Latin Hypercube Sampling.
    """
    sampler = qmc.LatinHypercube(d=dimension)
    sample = sampler.random(n=tam_poblacion)
    lb = bounds[:, 0]
    ub = bounds[:, 1]
    poblacion = qmc.scale(sample, lb, ub)
    return poblacion



# FUNCIÓN OBJETIVO GENÉRICA
def evaluar(individuo, funcion):
    """
    Evalúa un individuo en la función objetivo CEC.
    Si el resultado no es finito (NaN o inf, puede pasar por underflow
    numérico en funciones de composición), se penaliza con un
    valor muy alto en vez de dejar pasar un valor inválido.
    """
    val = funcion.evaluate(individuo)
    if not np.isfinite(val):
        return 1e10
    return val


# ─────────────────────────────────────────────────────────────────────────────
# SURROGATE MLP
# ─────────────────────────────────────────────────────────────────────────────

def entrenar_surrogate(parametros, fitness):
    x = np.array(parametros)
    y = np.array(fitness)
    y_mean = y.mean()
    y_std  = y.std() if y.std() > 0 else 1.0
    y_norm = (y - y_mean) / y_std
    y_norm += np.random.normal(0, 0.01, size=y_norm.shape)

    usar_early_stop = len(x) >= 30   # solo si hay suficientes datos

    modelo = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=4000,
            alpha=0.01,
            early_stopping=usar_early_stop,
            validation_fraction=0.2,
            n_iter_no_change=20,
            random_state=42
        ))
    ])
    modelo.fit(x, y_norm)
    return modelo, y_mean, y_std


def predecir_surrogate(modelo, y_mean, y_std, individuo, n_samples=5):
    """
    Predice el fitness de un individuo usando el surrogate.
    """
    pred = modelo.predict([individuo])[0]
    mean_pred = pred * y_std + y_mean
    return mean_pred, 0.0 

def _radio_confianza(hist_arr):
    """
    Distancia típica entre puntos de entrenamiento (vecino más cercano, mediana).
    Sirve como referencia de 'qué tan lejos es demasiado lejos' para confiar en el MLP.
    """
    n = len(hist_arr)
    if n < 5:
        return np.inf   # con pocos datos, confía siempre (no hay opción)
    muestra = hist_arr[np.random.choice(n, min(n, 60), replace=False)]
    dists = []
    for p in muestra:
        d = np.sqrt(np.sum((hist_arr - p) ** 2, axis=1))
        d = d[d > 0]
        if len(d):
            dists.append(d.min())
    return np.median(dists) * 3 if dists else np.inf   # margen: 3x la separación típica


# MUTACIÓN Y CRUCE (compartidos por todos los algoritmos)

def _mutar(poblacion, fit, i, f, bounds, estrategia):
    """
    Mutación según estrategia:
        "rand"  -> DE/rand/1 : v = x_r1 + F*(x_r2 - x_r3)
        "best"  -> DE/best/1 : v = x_best + F*(x_r1 - x_r2)
    """
    tam = len(poblacion)
    indices = list(range(tam))
    indices.remove(i)
 
    if estrategia == "rand":
        r1, r2, r3 = np.random.choice(indices, 3, replace=False)
        v = poblacion[r1] + f * (poblacion[r2] - poblacion[r3])
    else:
        mejor = np.argmin(fit)  
        if mejor in indices:
            indices.remove(mejor)
        r1, r2 = np.random.choice(indices, 2, replace=False)
        v = poblacion[mejor] + f * (poblacion[r1] - poblacion[r2])
 
    return np.clip(v, bounds[:, 0], bounds[:, 1])


def _cruzar(x, v, cr, dimension):
    """Cruce binomial estándar."""
    u = x.copy()
    d_azar = np.random.randint(dimension)
    for j in range(dimension):
        if np.random.rand() < cr or j == d_azar:
            u[j] = v[j]
    return u


# DE CLÁSICO / rand/1 y best/1
def _de_core(funcion, bounds, dimension, tam_poblacion, max_fes, f, cr, estrategia):
    """
    Núcleo genérico para DE/rand/1 y DE/best/1.
    """
    poblacion = inicializar_lhs(tam_poblacion, dimension, bounds)
    fit       = np.array([evaluar(ind, funcion) for ind in poblacion])
    fes       = tam_poblacion
 
    mejor_global = float(np.min(fit))
    curva_fes    = [(fes, mejor_global)]
    tiempo_acum  = 0.0
 
    while fes < max_fes:
        for i in range(tam_poblacion):
            if fes >= max_fes:
                break
            v   = _mutar(poblacion, fit, i, f, bounds, estrategia)
            u   = _cruzar(poblacion[i], v, cr, dimension)
            t0  = time.time()
            f_u = evaluar(u, funcion)
            tiempo_acum += time.time() - t0
            fes += 1
            if f_u <= fit[i]:
                poblacion[i] = u
                fit[i]       = f_u
            mejor_global = min(mejor_global, f_u)
            curva_fes.append((fes, mejor_global))
 
    return float(np.min(fit)), curva_fes, tiempo_acum
 

# NÚCLEO DE µDE 
 
def _micro_de_core(funcion, bounds, dimension, tam_poblacion, max_fes, f, cr, estrategia, reinicio_cada=30):
    """
    Núcleo genérico para µDE/rand/1 y µDE/best/1.
    Población pequeña, sin reinicio periódico.
    """
    poblacion = inicializar_lhs(tam_poblacion, dimension, bounds)
    fit = np.array([evaluar(ind, funcion) for ind in poblacion])
    fes = tam_poblacion
 
    mejor_global = float(np.min(fit))
    curva_fes = [(fes, mejor_global)]
    tiempo_acum = 0.0
    generacion = 0
 
    while fes < max_fes:
        hijos = poblacion.copy()
        for i in range(tam_poblacion):
            if fes >= max_fes:
                break
            v = _mutar(poblacion, fit, i, f, bounds, estrategia)
            u = _cruzar(poblacion[i], v, cr, dimension)
            t0 = time.time()
            f_u = evaluar(u, funcion)
            tiempo_acum += time.time() - t0
            fes += 1
            if f_u <= fit[i]:
                hijos[i] = u
                fit[i] = f_u
            mejor_global = min(mejor_global, f_u)
            curva_fes.append((fes, mejor_global))
        poblacion = hijos
        generacion += 1

        if reinicio_cada and generacion % reinicio_cada == 0 and fes < max_fes:
            idx_mejor = np.argmin(fit)
            mejor_ind, mejor_fit = poblacion[idx_mejor].copy(), fit[idx_mejor]
            poblacion = inicializar_lhs(tam_poblacion, dimension, bounds)
            poblacion[0] = mejor_ind
            nuevo_fit = [mejor_fit]
            for ind in poblacion[1:]:
                if fes >= max_fes:
                    nuevo_fit.append(mejor_fit)
                    continue
                t0 = time.time()
                fi = evaluar(ind, funcion)
                tiempo_acum += time.time() - t0
                fes += 1
                nuevo_fit.append(fi)
                mejor_global = min(mejor_global, fi)
                curva_fes.append((fes, mejor_global))
            fit = np.array(nuevo_fit)
 
    return float(np.min(fit)), curva_fes, tiempo_acum
 
 

# NÚCLEO DE SA-µDE 

K_REENTRENO = 200   # constante global, igual que antes

def _sa_micro_de_core(funcion, bounds, dimension, tam_poblacion, max_fes, f, cr, estrategia, reinicio_cada=30):
    """
    Núcleo de SA-µDE, versión simplificada.
    - El MLP predice el fitness del candidato.
    - Se evalúa con la función real si la predicción mejora al padre, o
      con probabilidad prob_explorar (decrece con el presupuesto).
    - Se reentrena cada K_REENTRENO generaciones, con una ventana acotada
      de historial (evita que el tiempo de cómputo crezca sin control).
    - fes cuenta reales + subrogadas juntas (criterio de paro combinado).
    """
    ventana_max = max(300, 15 * dimension)

    poblacion = inicializar_lhs(tam_poblacion, dimension, bounds)
    fit = np.array([evaluar(ind, funcion) for ind in poblacion])
    fes = tam_poblacion
    real_fes_count = fes

    mejor_global = float(np.min(fit))
    curva_fes = [(fes, mejor_global)]
    curva_real_fes = [(fes, mejor_global)]
    tiempo_acum = 0.0
    generacion = 0

    hist_params = poblacion.tolist()
    hist_fitness = fit.tolist()
    modelo, y_mean, y_std = entrenar_surrogate(hist_params, hist_fitness)
    landscape_snapshots = [(fes, modelo, y_mean, y_std)]

    while fes < max_fes:
        hijos = poblacion.copy()
        nuevos_params, nuevos_fit = [], []

        for i in range(tam_poblacion):
            if fes >= max_fes:
                break

            v = _mutar(poblacion, fit, i, f, bounds, estrategia)
            u = _cruzar(poblacion[i], v, cr, dimension)

            pred, _ = predecir_surrogate(modelo, y_mean, y_std, u)
            prob_explorar = max(0.05, 0.15 * (1 - fes / max_fes))
            evaluar_real = (pred < fit[i] - 0.005 * abs(fit[i] + 1e-10)) or (np.random.rand() < prob_explorar)

            fes += 1
            if evaluar_real:
                t0 = time.time()
                f_u = evaluar(u, funcion)
                tiempo_acum += time.time() - t0
                real_fes_count += 1
                mejor_global = min(mejor_global, f_u)
                curva_real_fes.append((real_fes_count, mejor_global))
                nuevos_params.append(u.copy())
                nuevos_fit.append(f_u)
                if f_u <= fit[i]:
                    hijos[i] = u
                    fit[i] = f_u
            else:
                if pred < fit[i]:
                    hijos[i] = u
                    fit[i] = pred

            curva_fes.append((fes, mejor_global))

        if nuevos_params:
            hist_params.extend(nuevos_params)
            hist_fitness.extend(nuevos_fit)
            if len(hist_params) > ventana_max:
                hist_params = hist_params[-ventana_max:]
                hist_fitness = hist_fitness[-ventana_max:]

        generacion += 1
        if nuevos_params and generacion % K_REENTRENO == 0:
            modelo, y_mean, y_std = entrenar_surrogate(hist_params, hist_fitness)
            landscape_snapshots.append((fes, modelo, y_mean, y_std))

        poblacion = hijos

        if reinicio_cada and generacion % reinicio_cada == 0 and fes < max_fes:
            idx_mejor = np.argmin(fit)
            mejor_ind, mejor_fit = poblacion[idx_mejor].copy(), fit[idx_mejor]
            nueva_poblacion = inicializar_lhs(tam_poblacion, dimension, bounds)
            nueva_poblacion[0] = mejor_ind
            nuevo_fit = [mejor_fit]
            for ind in nueva_poblacion[1:]:
                if fes >= max_fes:
                    nuevo_fit.append(mejor_fit)
                    continue
                t0 = time.time()
                fi = evaluar(ind, funcion)
                tiempo_acum += time.time() - t0
                fes += 1
                real_fes_count += 1
                nuevo_fit.append(fi)
                mejor_global = min(mejor_global, fi)
                curva_fes.append((fes, mejor_global))
                curva_real_fes.append((real_fes_count, mejor_global))
                hist_params.append(ind.copy())
                hist_fitness.append(fi)
            poblacion = nueva_poblacion
            fit = np.array(nuevo_fit)

    landscape_snapshots.append((fes, modelo, y_mean, y_std))
    return mejor_global, curva_fes, tiempo_acum, real_fes_count, landscape_snapshots, curva_real_fes
 
 
def DE_rand1(funcion, bounds, dimension, tam_poblacion, max_fes, f=0.5, cr=0.9):
    """DE/rand/1."""
    return _de_core(funcion, bounds, dimension, tam_poblacion, max_fes, f, cr, "rand")
 
def DE_best1(funcion, bounds, dimension, tam_poblacion, max_fes, f=0.5, cr=0.9):
    """DE/best/1."""
    return _de_core(funcion, bounds, dimension, tam_poblacion, max_fes, f, cr, "best")
 
def microDE_rand1(funcion, bounds, dimension, tam_poblacion, max_fes, f=0.5, cr=0.9, reinicio_cada=30):
    return _micro_de_core(funcion, bounds, dimension, tam_poblacion, max_fes, f, cr, "rand", reinicio_cada)

def microDE_best1(funcion, bounds, dimension, tam_poblacion, max_fes, f=0.5, cr=0.9, reinicio_cada=30):
    return _micro_de_core(funcion, bounds, dimension, tam_poblacion, max_fes, f, cr, "best", reinicio_cada)

def SA_microDE_rand1(funcion, bounds, dimension, tam_poblacion, max_fes, f=0.5, cr=0.9, reinicio_cada=30):
    return _sa_micro_de_core(funcion, bounds, dimension, tam_poblacion, max_fes, f, cr, "rand", reinicio_cada)

def SA_microDE_best1(funcion, bounds, dimension, tam_poblacion, max_fes, f=0.5, cr=0.9, reinicio_cada=30):
    return _sa_micro_de_core(funcion, bounds, dimension, tam_poblacion, max_fes, f, cr, "best", reinicio_cada)
 
 

# RUNNER DE UNA CORRIDA

def ejecutar_corrida(corrida_idx, funcion, bounds, dimension, tam_pob_de, tam_pob_micro, max_fes, f=0.5, cr=0.9, reinicio_cada=30):
    """
    Ejecuta los 6 algoritmos para una sola corrida sobre una función.
    """
    resultados = {}
 
    mejor, curva, t = DE_rand1(funcion, bounds, dimension, tam_pob_de, max_fes, f, cr)
    resultados["DE_rand1"] = {"mejor": mejor, "curva_fes": curva, "tiempo": t}
 
    mejor, curva, t = DE_best1(funcion, bounds, dimension, tam_pob_de, max_fes, f, cr)
    resultados["DE_best1"] = {"mejor": mejor, "curva_fes": curva, "tiempo": t}
 
    mejor, curva, t = microDE_rand1(funcion, bounds, dimension, tam_pob_micro, max_fes, f, cr, reinicio_cada)
    resultados["microDE_rand1"] = {"mejor": mejor, "curva_fes": curva, "tiempo": t}
 
    mejor, curva, t = microDE_best1(funcion, bounds, dimension, tam_pob_micro, max_fes, f, cr, reinicio_cada)
    resultados["microDE_best1"] = {"mejor": mejor, "curva_fes": curva, "tiempo": t}
 
    mejor, curva, t, real_fes, ls, curva_real = SA_microDE_rand1(funcion, bounds, dimension, tam_pob_micro, max_fes, f, cr, reinicio_cada)
    resultados["SA_microDE_rand1"] = {"mejor": mejor, "curva_fes": curva, "tiempo": t,
                                      "real_fes": real_fes, "landscapes": ls, "curva_real_fes": curva_real}

    mejor, curva, t, real_fes, ls, curva_real = SA_microDE_best1(funcion, bounds, dimension, tam_pob_micro, max_fes, f, cr, reinicio_cada)
    resultados["SA_microDE_best1"] = {"mejor": mejor, "curva_fes": curva, "tiempo": t,
                                      "real_fes": real_fes, "landscapes": ls, "curva_real_fes": curva_real}
 
    print(f"  Corrida {corrida_idx:02d} | "
          f"DE_rand: {resultados['DE_rand1']['mejor']:.4e} | "
          f"DE_best: {resultados['DE_best1']['mejor']:.4e} | "
          f"muDE_rand: {resultados['microDE_rand1']['mejor']:.4e} | "
          f"muDE_best: {resultados['microDE_best1']['mejor']:.4e} | "
          f"SA_rand: {resultados['SA_microDE_rand1']['mejor']:.4e} (real FES: {resultados['SA_microDE_rand1']['real_fes']}) | "
          f"SA_best: {resultados['SA_microDE_best1']['mejor']:.4e} (real FES: {resultados['SA_microDE_best1']['real_fes']})")
 
    return resultados

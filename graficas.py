import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.animation import FuncAnimation, PillowWriter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(BASE_DIR, "resultados")
FIGURAS_DIR = os.path.join(BASE_DIR, "figuras")


ALGORITMOS = ["DE_rand1", "DE_best1", "microDE_rand1", "microDE_best1",
              "SA_microDE_rand1", "SA_microDE_best1"]

COLORES = {
    "DE_rand1"       : "#1f77b4",
    "DE_best1"       : "#aec7e8",
    "microDE_rand1"  : "#ff7f0e",
    "microDE_best1"  : "#ffbb78",
    "SA_microDE_rand1": "#2ca02c",
    "SA_microDE_best1": "#98df8a",
}

ETIQUETAS = {
    "DE_rand1"       : "DE/rand/1",
    "DE_best1"       : "DE/best/1",
    "microDE_rand1"  : "µDE/rand/1",
    "microDE_best1"  : "µDE/best/1",
    "SA_microDE_rand1": "SA-µDE/rand/1",
    "SA_microDE_best1": "SA-µDE/best/1",
}


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def cargar(dim, nombre_fn):
    path = os.path.join(OUTPUT_DIR, f"D{dim}", f"{nombre_fn}_D{dim}.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def interpolar_curva(curva_fes, fes_grid):
    """
    Interpola una curva (fes, mejor) en los puntos fes_grid.
    Usa el último valor conocido para puntos fuera del rango.
    """
    fes_vals  = np.array([p[0] for p in curva_fes])
    fit_vals  = np.array([p[1] for p in curva_fes])
    return np.interp(fes_grid, fes_vals, fit_vals,
                     left=fit_vals[0], right=fit_vals[-1])


def mediana_corridas(corridas, algoritmo, fes_grid):
    """
    Calcula la mediana de las curvas de convergencia de NUM_CORRIDAS corridas.
    Identifica la corrida mediana (índice) para usar en scatter de landscape.
    """
    matriz = np.array([
        interpolar_curva(c[algoritmo]["curva_fes"], fes_grid)
        for c in corridas
    ])
    mediana = np.median(matriz, axis=0)

    # Corrida cuyo valor final está más cerca de la mediana final
    valores_finales = matriz[:, -1]
    idx_mediana = int(np.argmin(np.abs(valores_finales - np.median(valores_finales))))
    return mediana, idx_mediana


# ─────────────────────────────────────────────────────────────────────────────
# GRÁFICA 1: CONVERGENCIA
# ─────────────────────────────────────────────────────────────────────────────

def grafica_convergencia(nombre_fn, dim, num_puntos=500, guardar=True, mostrar=False):
    """
    Curva de convergencia mediana para los 6 algoritmos.
    Eje X: evaluaciones reales de la función (FES).
    Eje Y: mejor fitness encontrado (escala log).
    """
    data      = cargar(dim, nombre_fn)
    corridas  = data["corridas"]
    max_fes   = data["max_fes"]
    fes_grid  = np.linspace(1, max_fes, num_puntos)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for alg in ALGORITMOS:
        mediana, _ = mediana_corridas(corridas, alg, fes_grid)
        ax.plot(fes_grid, mediana,
                color=COLORES[alg],
                label=ETIQUETAS[alg],
                linewidth=1.8)

    ax.set_xlabel("Evaluaciones de la función (FES)", fontsize=11)
    ax.set_ylabel("Mejor fitness (mediana)", fontsize=11)
    ax.set_title(f"Convergencia — {nombre_fn}  D={dim}", fontsize=12)
    ax.set_yscale("symlog")   # symlog soporta valores negativos
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    if guardar:
        ruta = os.path.join(FIGURAS_DIR, f"D{dim}", "convergencia")
        os.makedirs(ruta, exist_ok=True)
        fig.savefig(os.path.join(ruta, f"{nombre_fn}_D{dim}_conv.pdf"), dpi=150)
        fig.savefig(os.path.join(ruta, f"{nombre_fn}_D{dim}_conv.png"), dpi=150)

    if mostrar:
        plt.show()
    plt.close(fig)
    print(f"  Convergencia guardada: {nombre_fn} D={dim}")

def grafica_convergencia_zoom(nombre_fn, dim, fes_max_zoom=None, num_puntos=500,
                               guardar=True, mostrar=False):
    """
    Igual que grafica_convergencia, pero solo mostrando el tramo inicial
    (donde ocurren las diferencias reales de velocidad de convergencia).
    """
    data      = cargar(dim, nombre_fn)
    corridas  = data["corridas"]
    max_fes   = data["max_fes"]
    if fes_max_zoom is None:
        fes_max_zoom = max_fes * 0.03   # primeros 3% del presupuesto — ajusta si hace falta
    fes_grid  = np.linspace(1, fes_max_zoom, num_puntos)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for alg in ALGORITMOS:
        mediana, _ = mediana_corridas(corridas, alg, fes_grid)
        ax.plot(fes_grid, mediana, color=COLORES[alg], label=ETIQUETAS[alg], linewidth=1.8)

    ax.set_xlabel("Evaluaciones de la función (FES)", fontsize=11)
    ax.set_ylabel("Mejor fitness (mediana)", fontsize=11)
    ax.set_title(f"Convergencia (zoom, primeras {int(fes_max_zoom):,} FES) — {nombre_fn}  D={dim}", fontsize=12)
    ax.set_yscale("symlog")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    if guardar:
        ruta = os.path.join(FIGURAS_DIR, f"D{dim}", "convergencia")
        os.makedirs(ruta, exist_ok=True)
        fig.savefig(os.path.join(ruta, f"{nombre_fn}_D{dim}_conv_zoom.pdf"), dpi=150)
        fig.savefig(os.path.join(ruta, f"{nombre_fn}_D{dim}_conv_zoom.png"), dpi=150)
    if mostrar:
        plt.show()
    plt.close(fig)
    print(f"  Convergencia (zoom) guardada: {nombre_fn} D={dim}")


def grafica_convergencia_vs_fes_reales(nombre_fn, dim, num_puntos=500, guardar=True, mostrar=False):
    """
    Convergencia usando SOLO evaluaciones reales en el eje X para todos los algoritmos.
    Para DE/µDE es la misma curva de siempre (ya eran 100% reales).
    Para SA-µDE usa 'curva_real_fes' en vez de 'curva_fes' -> aquí se ve la ventaja real.
    """
    data     = cargar(dim, nombre_fn)
    corridas = data["corridas"]
    max_fes  = data["max_fes"]
    fes_grid = np.linspace(1, max_fes, num_puntos)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for alg in ALGORITMOS:
        clave = "curva_real_fes" if alg in ("SA_microDE_rand1", "SA_microDE_best1") else "curva_fes"
        matriz = np.array([
            interpolar_curva(c[alg][clave], fes_grid) for c in corridas
        ])
        mediana = np.median(matriz, axis=0)
        ax.plot(fes_grid, mediana, color=COLORES[alg], label=ETIQUETAS[alg], linewidth=1.8)

    ax.set_xlabel("Evaluaciones REALES de la función", fontsize=11)
    ax.set_ylabel("Mejor fitness (mediana)", fontsize=11)
    ax.set_title(f"Convergencia vs FES reales — {nombre_fn}  D={dim}", fontsize=12)
    ax.set_yscale("symlog")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    if guardar:
        ruta = os.path.join(FIGURAS_DIR, f"D{dim}", "convergencia")
        os.makedirs(ruta, exist_ok=True)
        fig.savefig(os.path.join(ruta, f"{nombre_fn}_D{dim}_conv_realfes.png"), dpi=150)
    if mostrar:
        plt.show()
    plt.close(fig)
    print(f"  Convergencia (vs FES reales) guardada: {nombre_fn} D={dim}")


# ─────────────────────────────────────────────────────────────────────────────
# GRÁFICA 2: SCATTER LANDSCAPE (real vs predicho)
# ─────────────────────────────────────────────────────────────────────────────

def grafica_landscape_scatter(nombre_fn, dim, algoritmo="SA_microDE_rand1",
                               guardar=True, mostrar=False, max_snapshots=15):
    """
    Scatter plot del landscape aprendido por el surrogate MLP.
    Eje X: fitness real evaluado con la función objetivo.
    Eje Y: fitness predicho por el MLP surrogate.
    Cada punto es una evaluación real; coloreado por snapshot (tiempo evolutivo).

    Solo disponible para SA_microDE_rand1 / SA_microDE_best1.
    """
    if algoritmo not in ("SA_microDE_rand1", "SA_microDE_best1"):
        print(f"Landscape scatter solo disponible para SA-µDE. Algoritmo: {algoritmo}")
        return

    data     = cargar(dim, nombre_fn)
    corridas = data["corridas"]
    max_fes  = data["max_fes"]
    fes_grid = np.linspace(1, max_fes, 500)

    # Corrida mediana
    _, idx_med = mediana_corridas(corridas, algoritmo, fes_grid)
    corrida = corridas[idx_med]
    landscapes = corrida[algoritmo]["landscapes"]   # list de (fes, modelo, y_mean, y_std)

    # Recolectar todos los puntos evaluados realmente
    # Los landscapes guardan el modelo entrenado; necesitamos los puntos del historial.
    # Estrategia: re-predecir con el último modelo sobre todos los puntos reales
    # (el runner guarda hist_params / hist_fitness dentro de landscapes si los incluimos)
    # → Aquí usamos el modelo final para predecir sobre todos los snapshots

    if len(landscapes) == 0:
        print(f"  Sin landscape para {nombre_fn} D={dim}")
        return

    # Submuestrear a max_snapshots, y quedarnos solo con modelos ÚNICOS
    indices_unicos = []
    ultimo_modelo = None
    for i, (fes_i, modelo_i, *_ ) in enumerate(landscapes):
        if modelo_i is not ultimo_modelo:
            indices_unicos.append(i)
            ultimo_modelo = modelo_i
    paso = max(1, len(indices_unicos) // max_snapshots)
    indices_plot = indices_unicos[::paso]
    landscapes_plot = [landscapes[i] for i in indices_plot]

    # Precalcular UNA sola vez, fuera del loop
    bounds = np.array(cargar_bounds(nombre_fn, dim))
    from benchmark import benchmark_funciones
    fn = benchmark_funciones(dim)[nombre_fn]
    n_test = 200
    test_pts = np.random.uniform(bounds[:, 0], bounds[:, 1], size=(n_test, dim))
    y_real_full = np.array([fn.evaluate(p) for p in test_pts[:50]])

    fig, ax = plt.subplots(figsize=(6, 5))
    n_snaps = len(landscapes_plot)
    cmap = cm.get_cmap("viridis", n_snaps)

    for snap_idx, (snap_fes, modelo, y_mean, y_std) in enumerate(landscapes_plot):
        color = cmap(snap_idx / max(n_snaps - 1, 1))
        y_pred_norm = modelo.predict(test_pts[:50])
        y_pred_plot = y_pred_norm * y_std + y_mean
        ax.scatter(y_real_full, y_pred_plot, s=8, alpha=0.5,
                   color=color, label=f"Snap {snap_idx} (FES={snap_fes})" if snap_idx % 3 == 0 else None)

    # Línea ideal y = x
    lims = [ax.get_xlim(), ax.get_ylim()]
    vmin = min(lims[0][0], lims[1][0])
    vmax = max(lims[0][1], lims[1][1])
    ax.plot([vmin, vmax], [vmin, vmax], "r--", linewidth=1.2, label="y = x (ideal)")

    sm = plt.cm.ScalarMappable(cmap="viridis",
                                norm=plt.Normalize(vmin=0, vmax=n_snaps - 1))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Snapshot (progresión temporal)")

    ax.set_xlabel("Fitness real", fontsize=11)
    ax.set_ylabel("Fitness predicho (MLP surrogate)", fontsize=11)
    ax.set_title(f"Landscape Surrogate — {nombre_fn}  D={dim}\n"
                 f"({ETIQUETAS[algoritmo]}, corrida mediana)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", markerscale=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if guardar:
        ruta = os.path.join(FIGURAS_DIR, f"D{dim}", "landscape")
        os.makedirs(ruta, exist_ok=True)
        fig.savefig(os.path.join(ruta, f"{nombre_fn}_D{dim}_{algoritmo}_landscape.pdf"), dpi=150)
        fig.savefig(os.path.join(ruta, f"{nombre_fn}_D{dim}_{algoritmo}_landscape.png"), dpi=150)

    if mostrar:
        plt.show()
    plt.close(fig)
    print(f"  Landscape scatter guardado: {nombre_fn} D={dim} {algoritmo}")



def grafica_landscape_animada(nombre_fn, dim, algoritmo="SA_microDE_rand1",
                               guardar=True, n_test=200, fps=2):
    """
    Genera un GIF mostrando cómo evoluciona el scatter real-vs-predicho
    del surrogate a lo largo de la corrida.
    """
    if algoritmo not in ("SA_microDE_rand1", "SA_microDE_best1"):
        print(f"Landscape animado solo disponible para SA-µDE. Algoritmo: {algoritmo}")
        return

    data      = cargar(dim, nombre_fn)
    corridas  = data["corridas"]
    max_fes   = data["max_fes"]
    fes_grid  = np.linspace(1, max_fes, 500)

    _, idx_med = mediana_corridas(corridas, algoritmo, fes_grid)
    corrida    = corridas[idx_med]
    landscapes = corrida[algoritmo]["landscapes"]
    if len(landscapes) == 0:
        print(f"  Sin landscape para {nombre_fn} D={dim}")
        return

    # Quedarnos solo con modelos ÚNICOS (evita frames duplicados/redundantes)
    frames = []
    ultimo_modelo = None
    for entry in landscapes:
        if entry[1] is not ultimo_modelo:
            frames.append(entry)
            ultimo_modelo = entry[1]

    # Puntos de prueba fijos, precalculados UNA sola vez (mismo criterio en todos los frames)
    bounds = np.array(cargar_bounds(nombre_fn, dim))
    from benchmark import benchmark_funciones
    fn = benchmark_funciones(dim)[nombre_fn]
    test_pts = np.random.uniform(bounds[:, 0], bounds[:, 1], size=(n_test, dim))
    y_real = np.array([fn.evaluate(p) for p in test_pts[:50]])

    fig, ax = plt.subplots(figsize=(6, 5))

    def update(frame_idx):
        ax.clear()
        snap_fes, modelo, y_mean, y_std = frames[frame_idx]
        y_pred = modelo.predict(test_pts[:50]) * y_std + y_mean
        ax.scatter(y_real, y_pred, s=15, alpha=0.6, color="#2ca02c")
        lims = [min(y_real.min(), y_pred.min()), max(y_real.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", linewidth=1.2, label="y = x (ideal)")
        ax.set_xlabel("Fitness real")
        ax.set_ylabel("Fitness predicho (MLP surrogate)")
        ax.set_title(f"{nombre_fn} D={dim} — {ETIQUETAS[algoritmo]}\nFES={snap_fes}  (frame {frame_idx+1}/{len(frames)})")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000/fps)

    if guardar:
        ruta = os.path.join(FIGURAS_DIR, f"D{dim}", "landscape")
        os.makedirs(ruta, exist_ok=True)
        out_path = os.path.join(ruta, f"{nombre_fn}_D{dim}_{algoritmo}_landscape.gif")
        anim.save(out_path, writer=PillowWriter(fps=fps))
        print(f"  Landscape animado guardado: {out_path}")

    plt.close(fig)


def cargar_bounds(nombre_fn, dim):
    from benchmark import get_bounds
    return get_bounds(nombre_fn, dim)


# ─────────────────────────────────────────────────────────────────────────────
# RUNNER DE GRÁFICAS
# ─────────────────────────────────────────────────────────────────────────────

def generar_todas(dimensiones=(10, 30, 50), funciones=None):
    """Genera convergencia + landscape para todas las funciones/dimensiones disponibles."""
    from benchmark import benchmark_funciones

    for dim in dimensiones:
        fns = funciones or list(benchmark_funciones(dim).keys())
        for nombre_fn in fns:
            ruta_pkl = os.path.join(OUTPUT_DIR, f"D{dim}", f"{nombre_fn}_D{dim}.pkl")
            if not os.path.exists(ruta_pkl):
                print(f"  [SKIP] Sin datos: {nombre_fn} D={dim}")
                continue
            try:
                grafica_convergencia(nombre_fn, dim)
                grafica_convergencia_zoom(nombre_fn, dim) 
                grafica_convergencia_vs_fes_reales(nombre_fn, dim)
                grafica_landscape_animada(nombre_fn, dim, "SA_microDE_rand1")  
                grafica_landscape_animada(nombre_fn, dim, "SA_microDE_best1") 
            except Exception as e:
                print(f"  [ERROR] Convergencia {nombre_fn} D={dim}: {e}")
            try:
                grafica_landscape_scatter(nombre_fn, dim, "SA_microDE_rand1")
                grafica_landscape_scatter(nombre_fn, dim, "SA_microDE_best1")
            except Exception as e:
                print(f"  [ERROR] Landscape {nombre_fn} D={dim}: {e}")


if __name__ == "__main__":
    generar_todas()
    print("\nGráficas generadas en:", FIGURAS_DIR)
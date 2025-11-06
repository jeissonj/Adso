# -*- coding: utf-8 -*-
"""
Experimento He3 con cabeza afín y activación "cuántica" en forma cerrada.
Incluye:
- Semillas reproducibles
- Perceptrón con f(z) (He3 clásica o "cuántica") + salida afín y_hat = a*f(z) + b
- Entrenamiento (MSE + L2), early stopping y validación
- Estimación de R por ajuste lineal sobre (V, y_pred)
- Baseline lineal
- Opción de entrenar la escala s en la activación "cuántica"
- Chequeo opcional (si hay QuTiP) de equivalencia con forma cerrada

Autor: Tú :)
"""

import os
import random
import numpy as np

# =========================
#  Semillas reproducibles
# =========================
def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

# =========================
#  Datos sintéticos (Ley de Ohm)
# =========================
def generar_datos_ohm(N=400, R=10.0, V_min=0.0, V_max=5.0, ruido_std=0.005, seed=42):
    """
    Genera V ~ U[V_min, V_max], I = V/R + N(0, ruido_std)
    Devuelve:
      V      : (N,) voltajes reales (sin normalizar)
      I      : (N,) corrientes (A)
    """
    rng = np.random.default_rng(seed)
    V = rng.uniform(V_min, V_max, size=N)
    I = V / R + rng.normal(0.0, ruido_std, size=N)
    return V, I

def split_train_val_test(V, I, frac_train=0.6, frac_val=0.2, seed=42):
    N = len(V)
    idx = np.arange(N)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_train = int(frac_train * N)
    n_val   = int(frac_val * N)
    train_idx = idx[:n_train]
    val_idx   = idx[n_train:n_train+n_val]
    test_idx  = idx[n_train+n_val:]

    return (V[train_idx], I[train_idx],
            V[val_idx],   I[val_idx],
            V[test_idx],  I[test_idx])

def estandarizar_entrenamiento(x_train):
    mu = np.mean(x_train, axis=0)
    sigma = np.std(x_train, axis=0)
    sigma = np.where(sigma == 0, 1.0, sigma)
    def transform(x):
        return (x - mu) / sigma
    return transform, mu, sigma

# =========================
#  Métricas y utilidades
# =========================
def mse(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean((y_pred - y_true) ** 2))

def rmse(y_true, y_pred):
    return float(np.sqrt(mse(y_true, y_pred)))

def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

def ajuste_lineal_xy(x, y):
    """
    Ajusta y ~ a*x + b por mínimos cuadrados (diseño 2D).
    Devuelve (a, b).
    """
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)
    Xd = np.column_stack([x, np.ones_like(x)])
    # lstsq devuelve coef: [a, b]
    coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    a, b = coef[0], coef[1]
    return float(a), float(b)

def estimar_resistencia_R(V, I_pred):
    """
    Estima R = 1/a ajustando I_pred ~ a*V + b.
    """
    a, b = ajuste_lineal_xy(V, I_pred)
    if a == 0:
        return np.inf
    return 1.0 / a

# =========================
#  Activaciones
# =========================
def he3(z):
    return z**3 - 3.0*z

def dhe3(z):
    return 3.0*z**2 - 3.0

class He3Activation:
    """Activación polinómica clásica: f(z) = He3(z), derivada exacta."""
    def forward(self, z):
        return he3(z)
    def dforward_dz(self, z):
        return dhe3(z)

class QubitHe3ActivationClosed:
    """
    Activación "cuántica" en forma cerrada:
      alpha(z) = s * He3(z)
      f(z)     = 0.5 * (1 + cos(2*alpha))
    Derivadas exactas para entrenamiento rápido y estable.
    """
    def __init__(self, s=0.25):
        self.s = float(s)  # puede hacerse entrenable
    def forward(self, z):
        a = self.s * he3(z)
        return 0.5 * (1.0 + np.cos(2.0 * a))
    def dforward_dz(self, z):
        a = self.s * he3(z)
        return -np.sin(2.0 * a) * (self.s * dhe3(z))
    def dforward_ds(self, z):
        h = he3(z)
        return -np.sin(2.0 * self.s * h) * h

# =========================
#  Modelo: Perceptrón con cabeza afín
# =========================
class PerceptronHe3:
    """
    Modelo:
      z  = X @ w + b_in
      fz = f(z)  (He3 clásica o "cuántica")
      y_hat = a * fz + b_out    <-- Capa de salida afín
    Entrenamiento por descenso por gradiente (MSE + L2 en w).
    Permite tasas de aprendizaje diferenciadas para cabeza, sesgo de entrada y
    el parámetro s de la activación "cuántica".
    """
    def __init__(self, D, activation, lr=1e-2, l2=1e-3, seed=42,
                 lr_head=None, lr_b=None, lr_s=None):
        set_seed(seed)  # asegura inicialización reproducible
        self.w = 0.01 * np.random.randn(D)
        self.b_in = 0.0
        self.a = 1.0       # escala salida
        self.b_out = 0.0   # sesgo salida
        self.act = activation
        self.lr = float(lr)
        self.l2 = float(l2)
        # Tasas de aprendizaje diferenciadas (por defecto usa lr base)
        self.lr_head = float(lr_head) if lr_head is not None else self.lr
        self.lr_b = float(lr_b) if lr_b is not None else self.lr
        self.lr_s = float(lr_s) if lr_s is not None else self.lr

    def predict(self, X):
        z  = X @ self.w + self.b_in
        fz = self.act.forward(z)
        return self.a * fz + self.b_out

    def _train_step(self, X, y, train_s=False, grad_clip=None,
                    s_bounds=None, lr_s=None):
        """
        Un paso de entrenamiento (batch completo).

        Parámetros
        ----------
        train_s : bool
            Si es True y la activación expone dforward_ds, también se actualiza s.
        grad_clip : float or None
            Norma máxima para grad_w (clip L2). None desactiva el clipping.
        s_bounds : tuple(float, float) or None
            Cotas mín/max para s tras la actualización (útil para evitar colapso).
        lr_s : float or None
            Tasa de aprendizaje específica para s. None usa self.lr_s.
        """
        N = X.shape[0]
        # forward
        z  = X @ self.w + self.b_in
        fz = self.act.forward(z)
        y_hat = self.a * fz + self.b_out
        delta = (y_hat - y)  # (N,)

        # gradientes de la cabeza afín
        grad_a     = (2.0 / N) * np.sum(delta * fz)
        grad_b_out = (2.0 / N) * np.sum(delta)

        # hacia z
        df_dz = self.act.dforward_dz(z)  # (N,)
        dL_dz = (2.0 / N) * delta * (self.a * df_dz)  # (N,)

        # pesos de entrada
        grad_w    = X.T @ dL_dz + 2.0 * self.l2 * self.w
        grad_b_in = np.sum(dL_dz)

        # (opcional) escala s de la activación "cuántica"
        grad_s = 0.0
        if train_s and hasattr(self.act, "dforward_ds"):
            grad_s = (2.0 / N) * np.sum(delta * self.a * self.act.dforward_ds(z))

        # clipping de gradiente (opcional, por estabilidad con He3 clásica)
        if grad_clip is not None and grad_clip > 0:
            norm_w = np.linalg.norm(grad_w)
            if norm_w > grad_clip:
                grad_w = grad_w * (grad_clip / (norm_w + 1e-12))
            # b_in, a, b_out suelen ser estables; se puede clippear si se desea

        # actualizaciones
        self.w     -= self.lr * grad_w
        self.b_in  -= self.lr_b * grad_b_in
        self.a     -= self.lr_head * grad_a
        self.b_out -= self.lr_head * grad_b_out
        if train_s:
            step_lr_s = float(lr_s) if lr_s is not None else self.lr_s
            self.act.s -= step_lr_s * grad_s
            if s_bounds is not None:
                s_min, s_max = s_bounds
                self.act.s = float(np.clip(self.act.s, s_min, s_max))

        loss_mse = np.mean(delta ** 2)  # monitorea MSE puro
        return float(loss_mse)

    def fit(self, X_train, y_train, X_val, y_val,
            epochs=5000, early_stopping_patience=200,
            train_s=False, grad_clip=None, verbose=False,
            lr_s=None, s_bounds=None, train_s_after=0):
        """
        Entrena con early stopping sobre MSE de validación.

        Parámetros adicionales
        ----------------------
        lr_s : float or None
            Tasa de aprendizaje de s. None reutiliza el valor configurado en el init.
        s_bounds : tuple(float, float) or None
            Permite restringir s a un intervalo estable.
        train_s_after : int
            Número de épocas de "warmup" antes de activar la actualización de s.
        """
        best_val = np.inf
        best_params = None
        history = {"train_mse": [], "val_mse": []}
        patience = 0

        for ep in range(1, epochs + 1):
            train_s_active = train_s and (ep >= train_s_after)
            train_mse = self._train_step(
                X_train, y_train,
                train_s=train_s_active,
                grad_clip=grad_clip,
                s_bounds=s_bounds,
                lr_s=lr_s,
            )
            val_pred  = self.predict(X_val)
            val_mse   = mse(y_val, val_pred)

            history["train_mse"].append(train_mse)
            history["val_mse"].append(val_mse)

            if val_mse < best_val - 1e-10:  # pequeña tolerancia
                best_val = val_mse
                patience = 0
                best_params = (
                    self.w.copy(), self.b_in, self.a, self.b_out,
                    getattr(self.act, "s", None)
                )
            else:
                patience += 1
                if patience >= early_stopping_patience:
                    if verbose:
                        print(f"[EarlyStopping] Época {ep}, mejor val_mse={best_val:.6f}")
                    break

            if verbose and ep % 500 == 0:
                print(f"Época {ep:5d} | train_mse={train_mse:.6f} | val_mse={val_mse:.6f}")

        # restaurar mejores parámetros
        if best_params is not None:
            self.w, self.b_in, self.a, self.b_out, s_best = best_params
            if s_best is not None:
                self.act.s = s_best

        return history

# =========================
#  Baseline lineal
# =========================
class BaselineLineal:
    """
    Ajuste lineal I ~ a*V + b por mínimos cuadrados (cierra en una pasada).
    """
    def __init__(self):
        self.a = None
        self.b = None

    def fit(self, V, I):
        a, b = ajuste_lineal_xy(V, I)
        self.a, self.b = a, b
        return self

    def predict(self, V):
        return self.a * V + self.b

# =========================
#  Chequeo opcional con QuTiP
# =========================
def check_equivalence_with_qutip(z_samples, s=1.0, atol=1e-10):
    """
    Verifica numéricamente que la salida cerrada coincide con simular
    U = exp(-i * (s*He3(z)) * sigmax) y medir <sigma_z>.
    Requiere QuTiP; si no está instalado, informa y devuelve None.
    """
    try:
        import qutip as qt
    except Exception as e:
        print("[Aviso] QuTiP no disponible; omito chequeo. (", e, ")")
        return None

    sx = qt.sigmax()
    sz = qt.sigmaz()
    ket0 = qt.basis(2, 0)

    def closed_form(z):
        alpha = s * he3(z)
        return 0.5 * (1.0 + np.cos(2.0 * alpha))

    for z in z_samples:
        alpha = s * he3(z)
        H = alpha * sx
        U = (-1j * H).expm()
        psi = U * ket0
        exp_sz = qt.expect(sz, psi)  # = cos(2*alpha)
        y_qutip = 0.5 * (1.0 + exp_sz)
        y_closed = closed_form(z)
        if not np.allclose(y_qutip, y_closed, atol=atol):
            print(f"[Fallo] z={z}, qutip={y_qutip}, cerrado={y_closed}")
            return False
    print("[OK] Equivalencia QuTiP vs. forma cerrada verificada.")
    return True

# =========================
#  Main de demostración
# =========================
def main():
    # ----- 0) Semillas -----
    set_seed(42)

    # ----- 1) Datos -----
    R_real = 10.0
    V, I = generar_datos_ohm(N=500, R=R_real, V_min=0.0, V_max=5.0, ruido_std=0.005, seed=123)

    # Split
    V_tr, I_tr, V_va, I_va, V_te, I_te = split_train_val_test(V, I, seed=123)

    # Normalización de V para el modelo (evita saturación de z)
    to_std, muV, stdV = estandarizar_entrenamiento(V_tr.reshape(-1, 1))
    X_tr = to_std(V_tr.reshape(-1, 1))
    X_va = to_std(V_va.reshape(-1, 1))
    X_te = to_std(V_te.reshape(-1, 1))

    # ----- 2) Baseline lineal (referencia) en unidades físicas -----
    base = BaselineLineal().fit(V_tr, I_tr)
    I_te_base = base.predict(V_te)
    print("== Baseline lineal ==")
    print(f"  a (A/V)     : {base.a:.6f}")
    print(f"  b (A)       : {base.b:.6f}")
    print(f"  RMSE test   : {rmse(I_te, I_te_base):.6f}")
    print(f"  R2 test     : {r2_score(I_te, I_te_base):.6f}")
    print(f"  R_hat (Ohm) : {1.0/base.a:.6f} (R_real={R_real})")
    print()

    # ----- 3) Perceptrón con He3 clásica -----
    act_clasica = He3Activation()
    model_he3 = PerceptronHe3(D=1, activation=act_clasica, lr=5e-3, l2=1e-3, seed=777)
    hist_he3 = model_he3.fit(
        X_tr, I_tr, X_va, I_va,
        epochs=5000, early_stopping_patience=400,
        train_s=False,           # He3 clásica no tiene s
        grad_clip=5.0,           # por estabilidad con polinomio
        verbose=False
    )
    I_te_he3 = model_he3.predict(X_te)
    R_hat_he3 = estimar_resistencia_R(V_te, I_te_he3)
    print("== Perceptrón He3 clásica + salida afín ==")
    print(f"  a_salida    : {model_he3.a:.6f}")
    print(f"  b_salida    : {model_he3.b_out:.6f}")
    print(f"  RMSE test   : {rmse(I_te, I_te_he3):.6f}")
    print(f"  R2 test     : {r2_score(I_te, I_te_he3):.6f}")
    print(f"  R_hat (Ohm) : {R_hat_he3:.6f} (R_real={R_real})")
    print()

    # ----- 4) Perceptrón con activación "cuántica" cerrada -----
    act_q = QubitHe3ActivationClosed(s=0.8)  # escala inicial algo mayor para evitar zonas planas
    model_q = PerceptronHe3(
        D=1,
        activation=act_q,
        lr=3e-3,
        l2=1e-3,
        seed=999,
        lr_head=3e-3,
        lr_b=3e-3,
        lr_s=5e-4,
    )
    hist_q = model_q.fit(
        X_tr, I_tr, X_va, I_va,
        epochs=5000, early_stopping_patience=400,
        train_s=True,            # ENTRENAR s pero con warmup y cotas suaves
        grad_clip=5.0,
        verbose=False,
        lr_s=5e-4,
        s_bounds=(0.2, 2.5),
        train_s_after=500,
    )
    I_te_q = model_q.predict(X_te)
    R_hat_q = estimar_resistencia_R(V_te, I_te_q)
    print('== Perceptrón "cuántico" (cerrado) + salida afín ==')
    print(f"  a_salida    : {model_q.a:.6f}")
    print(f"  b_salida    : {model_q.b_out:.6f}")
    print(f"  s (escala)  : {model_q.act.s:.6f}")
    print(f"  RMSE test   : {rmse(I_te, I_te_q):.6f}")
    print(f"  R2 test     : {r2_score(I_te, I_te_q):.6f}")
    print(f"  R_hat (Ohm) : {R_hat_q:.6f} (R_real={R_real})")
    print()

    # ----- 5) (Opcional) chequeo de equivalencia con QuTiP -----
    # Descomenta si tienes QuTiP instalado:
    # check_equivalence_with_qutip(z_samples=np.linspace(-3,3,7), s=model_q.act.s, atol=1e-10)

    # ----- 6) Gráfica rápida (si tienes matplotlib) -----
    try:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.title("Ley de Ohm: I vs V (test)")
        plt.scatter(V_te, I_te, s=18, label="Datos test (verdad)")
        plt.scatter(V_te, I_te_base, s=14, marker='x', label="Baseline lineal")
        plt.scatter(V_te, I_te_he3, s=14, marker='^', label="He3 clásica + afín")
        plt.scatter(V_te, I_te_q,   s=14, marker='s', label='"Cuántica" cerrada + afín')
        plt.xlabel("V (Voltios)")
        plt.ylabel("I (Amperios)")
        plt.legend()
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print("[Aviso] No se pudo graficar (matplotlib no disponible o sin backend).", e)

if __name__ == "__main__":
    main()

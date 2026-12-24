import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

# Configuration de la page
st.set_page_config(
    page_title="IA Réacteur Chimique",
    page_icon="⚗️",
    layout="wide"
)

# Paramètres cinétiques
R = 8.314
A1, E1 = 1.5e7, 65000
A2, E2 = 2.0e6, 55000

def k(T, A, E):
    return A * np.exp(-E / (R * T))

def cstr_steady(T, tau, CA0):
    k1 = k(T, A1, E1)
    k2 = k(T, A2, E2)
    CA = CA0 / (1 + k1 * tau)
    CB = (k1 * tau * CA0) / ((1 + k1 * tau) * (1 + k2 * tau))
    YB = CB / CA0
    SB = CB / (CB + (CA0 - CA - CB) + 1e-12)
    return YB, SB

# Entraînement du réseau de neurones (une seule fois, puis mis en cache)
@st.cache_resource(show_spinner="Entraînement du réseau de neurones...")
def entrainer_modele():
    rng = np.random.default_rng(42)
    # Colonnes : T (K), tau (s), CA0 (mol/L)
    X = rng.uniform([320, 10, 0.5], [400, 300, 5.0], size=(3000, 3))
    y, _ = cstr_steady(X[:, 0], X[:, 1], X[:, 2])
    # Le pipeline normalise lui-même les données : pas de scaler externe
    reseau = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh",
                     solver="lbfgs", max_iter=3000, random_state=42),
    )
    # La sortie (petites valeurs) est aussi normalisée pour gagner en précision
    modele = TransformedTargetRegressor(regressor=reseau, transformer=StandardScaler())
    modele.fit(X, y)
    return modele

mlp = entrainer_modele()

def predire_ia(T, tau, CA0):
    return float(mlp.predict(np.array([[T, tau, CA0]]))[0])

def optimiser():
    def objectif(x):
        return -predire_ia(x[0], x[1], x[2])
    res = differential_evolution(
        objectif,
        bounds=[(320, 400), (10, 300), (0.5, 5.0)],
        seed=42
    )
    return res.x[0], res.x[1], res.x[2], -res.fun

# ====================== INTERFACE ======================
st.title("⚗️ IA — Optimisation d'un Réacteur Chimique")
st.markdown("### Modèle substitut par Réseau de Neurones (MLP)")
st.markdown("---")

# Sidebar
st.sidebar.header("⚙️ Conditions opératoires")
T = st.sidebar.slider("Température T (K)", 320.0, 400.0, 360.0, 1.0)
tau = st.sidebar.slider("Temps de séjour τ (s)", 10.0, 300.0, 100.0, 5.0)
CA0 = st.sidebar.slider("Concentration CA₀ (mol/L)", 0.5, 5.0, 2.0, 0.1)

st.sidebar.markdown("---")
predire_btn = st.sidebar.button("🔍 Prédire avec l'IA", use_container_width=True)
optimiser_btn = st.sidebar.button("🚀 Optimiser automatiquement", use_container_width=True, type="primary")

# Corps principal
col1, col2 = st.columns([1, 1.3])

with col1:
    st.subheader("📊 Résultats")

    if predire_btn or optimiser_btn:
        if optimiser_btn:
            with st.spinner("L'IA recherche les meilleures conditions..."):
                T, tau, CA0, yb_opt = optimiser()
            st.success("✅ Optimisation terminée avec succès !")

        # Calculs
        yb_ia = predire_ia(T, tau, CA0)
        yb_phys, sb_phys = cstr_steady(T, tau, CA0)

        # Affichage des métriques
        st.metric("Rendement prédit par l'IA (YB)", f"{yb_ia:.4f}")
        st.metric("Rendement modèle physique", f"{yb_phys:.4f}")
        st.metric("Sélectivité (SB)", f"{sb_phys:.4f}")
        st.metric("Écart IA / Physique", f"{abs(yb_ia - yb_phys):.4f}")

        st.markdown("#### Conditions utilisées :")
        st.write(f"- **Température** : {T:.1f} K")
        st.write(f"- **Temps de séjour** : {tau:.1f} s")
        st.write(f"- **Concentration CA₀** : {CA0:.2f} mol/L")

    else:
        st.info("👈 Réglez les paramètres à gauche puis cliquez sur **Prédire** ou **Optimiser**.")

with col2:
    st.subheader("📈 Rendement en fonction de la température")

    T_range = np.linspace(320, 400, 120)
    yb_curve = [predire_ia(t, tau, CA0) for t in T_range]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(T_range, yb_curve, color="#1f77b4", linewidth=2.5, label="Prédiction IA")
    ax.axvline(T, color="red", linestyle="--", linewidth=2, label=f"T actuel = {T:.0f} K")
    ax.scatter([T], [predire_ia(T, tau, CA0)], color="red", s=120, zorder=5)

    ax.set_xlabel("Température T (K)", fontsize=11)
    ax.set_ylabel("Rendement YB", fontsize=11)
    ax.set_title("Variation du rendement selon la température\n(τ et CA₀ fixés)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)

st.markdown("---")
st.caption("Projet Génie des Procédés — Modélisation et Optimisation par Réseaux de Neurones")


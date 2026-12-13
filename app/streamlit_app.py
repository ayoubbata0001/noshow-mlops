import os
from datetime import date, datetime, timedelta

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8001")
API_KEY = os.getenv("API_KEY", "dev-key")

JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
DELAI_RARE = 68   # 99e centile des délais dans les données d'entraînement
DELAI_MAX = 179   # délai maximal observé dans les données d'entraînement
QUARTIERS = [  # 18 quartiers les plus fréquents du jeu de données
    "JARDIM CAMBURI", "MARIA ORTIZ", "RESISTÊNCIA", "JARDIM DA PENHA", "ITARARÉ",
    "CENTRO", "TABUAZEIRO", "SANTA MARTHA", "JESUS DE NAZARETH", "BONFIM",
    "SANTO ANTÔNIO", "SANTO ANDRÉ", "CARATOÍRA", "JABOUR", "SÃO PEDRO",
    "ILHA DO PRÍNCIPE", "NOVA PALESTINA", "ANDORINHAS",
]
AUTRE = "Autre quartier…"

EXEMPLES = {
    "Jeune, long délai, sans SMS": dict(age=19, genre="M", jours=45, quartier="ITARARÉ",
                                        sms=False, bourse=False, hyper=False, diab=False,
                                        alco=False, handi=0),
    "Adulte, rendez-vous proche, SMS envoyé": dict(age=42, genre="F", jours=3,
                                                   quartier="JARDIM CAMBURI", sms=True,
                                                   bourse=False, hyper=False, diab=False,
                                                   alco=False, handi=0),
    "Senior suivi (hypertension, diabète)": dict(age=71, genre="F", jours=10,
                                                 quartier="CENTRO", sms=True, bourse=False,
                                                 hyper=True, diab=True, alco=False, handi=0),
}

st.set_page_config(page_title="No-show imagerie · aide à la relance", page_icon="🩺",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
<style>
:root { --accent:#0f766e; --accent-2:#14b8a6; --ink:#0f172a; --muted:#64748b; }
.block-container { padding-top: 4rem; max-width: 1180px; }
.hero { background: linear-gradient(120deg,#0f766e 0%,#0e7490 60%,#1e3a8a 100%);
        border-radius: 18px; padding: 26px 30px; color: #fff; margin-bottom: 18px; }
.hero h1 { margin:0; font-size: 1.9rem; font-weight: 750; letter-spacing:-.01em; }
.hero p { margin:.35rem 0 0 0; opacity:.92; font-size:.98rem; }
.card { background: var(--secondary-background-color); border:1px solid rgba(100,116,139,.25);
        border-radius: 16px; padding: 20px 22px; }
.sect { font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; color:var(--muted);
        font-weight:700; margin: 4px 0 8px 0; }
.big { font-size: 3.1rem; font-weight: 800; line-height:1; letter-spacing:-.02em; }
.tag { display:inline-block; padding:4px 12px; border-radius:999px; font-size:.82rem;
       font-weight:700; }
.tag.hi { background:#fee2e2; color:#b91c1c; }
.tag.mid { background:#fef3c7; color:#b45309; }
.tag.lo { background:#dcfce7; color:#15803d; }
.gauge { position:relative; height:16px; border-radius:999px; margin:16px 0 6px 0;
         background: linear-gradient(90deg,#22c55e 0%,#facc15 45%,#ef4444 100%); }
.gauge .mark { position:absolute; top:-6px; width:6px; height:28px; border-radius:3px;
               background:#0f172a; box-shadow:0 0 0 2px #fff; }
.gauge .thr { position:absolute; top:-4px; width:2px; height:24px; background:#fff;
              border-left:2px dashed #0f172a; }
.scale { display:flex; justify-content:space-between; font-size:.75rem; color:var(--muted); }
.pill-ok { color:#15803d; font-weight:700; } .pill-ko { color:#b91c1c; font-weight:700; }
div[data-testid="stMetricValue"] { font-size:1.35rem; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- état
defaults = dict(age=35, genre="F", d_prise=date.today(),
                d_rdv=date.today() + timedelta(days=14), quartier_sel="JARDIM CAMBURI",
                quartier_libre="", sms=False, bourse=False, hyper=False, diab=False,
                alco=False, handi=0)
for k, v in defaults.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("attente", [])      # demandes en attente (mode hors ligne)
st.session_state.setdefault("historique", [])   # estimations de la session


def charger_exemple():
    ex = EXEMPLES[st.session_state["exemple"]]
    st.session_state.update(
        age=ex["age"], genre=ex["genre"], d_prise=date.today(),
        d_rdv=date.today() + timedelta(days=ex["jours"]), quartier_sel=ex["quartier"],
        sms=ex["sms"], bourse=ex["bourse"], hyper=ex["hyper"], diab=ex["diab"],
        alco=ex["alco"], handi=ex["handi"])


# ---------------------------------------------------------------- API
def appeler_api(payload):
    return requests.post(f"{API_URL}/predict", json=payload,
                         headers={"X-API-Key": API_KEY}, timeout=5)


@st.cache_data(ttl=8, show_spinner=False)
def etat_service(_ticket):
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        if r.status_code == 200:
            return True, r.json()
    except requests.RequestException:
        pass
    return False, {}


def niveau(risque, seuil):
    if risque >= max(seuil * 2.5, 0.3):
        return "hi", "Risque élevé"
    if risque >= seuil:
        return "mid", "Risque modéré"
    return "lo", "Risque faible"


def afficher(res, contexte=None):
    risque, seuil = res["risque"], res["seuil"]
    cls, libelle = niveau(risque, seuil)
    pct = round(risque * 100)
    pos = min(max(risque, 0.0), 1.0) * 100
    thr = min(max(seuil, 0.0), 1.0) * 100
    action = ("À rappeler / envoyer un SMS en priorité."
              if res["relancer"] else "Pas de rappel prioritaire.")
    st.markdown(
        f"""
<div class="card">
  <div class="sect">Résultat{(' · ' + contexte) if contexte else ''}</div>
  <div style="display:flex;align-items:center;gap:18px;flex-wrap:wrap">
    <div class="big">{pct}&nbsp;%</div>
    <div><span class="tag {cls}">{libelle}</span>
         <div style="margin-top:6px;font-weight:600">{action}</div></div>
  </div>
  <div class="gauge"><div class="thr" style="left:{thr}%"></div>
       <div class="mark" style="left:calc({pos}% - 3px)"></div></div>
  <div class="scale"><span>0 %</span><span>seuil de décision : {round(thr)} %</span><span>100 %</span></div>
</div>""",
        unsafe_allow_html=True,
    )
    st.caption(f"Modèle : {res['modele']} · seuil de décision : {res['seuil']}")
    if res.get("avertissement"):
        st.info(res["avertissement"], icon="ℹ️")


def noter(payload, res):
    st.session_state.historique.insert(0, {
        "Heure": datetime.now().strftime("%H:%M:%S"),
        "Âge": payload["Age"], "Sexe": payload["Gender"],
        "Délai (j)": payload["lead_days"], "Quartier": payload["Neighbourhood"],
        "Risque (%)": round(res["risque"] * 100),
        "Décision": "Relancer" if res["relancer"] else "Pas de rappel prioritaire",
        "Modèle": res["modele"],
    })


# ---------------------------------------------------------------- sidebar
ok_service, meta = etat_service(st.session_state.get("ticket", 0))
with st.sidebar:
    st.markdown("### 🩺 No-show imagerie")
    st.caption("Aide à la relance des rendez-vous")
    st.divider()
    st.markdown('<div class="sect">Service</div>', unsafe_allow_html=True)
    if ok_service:
        st.markdown('<span class="pill-ok">● En ligne</span>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric("Version", f"v{meta.get('version', '?')}")
        c2.metric("Seuil", meta.get("threshold", "?"))
        st.caption(f"Modèle **{meta.get('name', '?')}** · alias `{meta.get('alias', '?')}`")
    else:
        st.markdown('<span class="pill-ko">● Hors ligne</span>', unsafe_allow_html=True)
        st.caption("Les demandes seront mises en attente puis renvoyées.")
    if st.button("Actualiser l'état", use_container_width=True):
        st.session_state["ticket"] = st.session_state.get("ticket", 0) + 1
        st.rerun()
    st.divider()
    st.markdown('<div class="sect">Exemples</div>', unsafe_allow_html=True)
    st.selectbox("Charger un profil d'exemple", list(EXEMPLES), key="exemple",
                 label_visibility="collapsed")
    st.button("Remplir le formulaire", on_click=charger_exemple, use_container_width=True)
    st.divider()
    compteurs = st.empty()  # rempli en fin de script (valeurs à jour)
    st.divider()
    with st.expander("Données et responsabilité"):
        st.markdown(
            "- Aucune donnée n'est enregistrée : l'historique vit dans cette session.\n"
            "- Le modèle **propose**, une personne **décide**.\n"
            "- Cadre : loi 09-08 (protection des données personnelles, Maroc)."
        )

# ---------------------------------------------------------------- en-tête
st.markdown(
    """
<div class="hero">
  <h1>Risque de rendez-vous non honoré</h1>
  <p>Outil d'aide à la décision pour le secrétariat : il aide à choisir qui rappeler,
     il ne remplace pas votre jugement.</p>
</div>""",
    unsafe_allow_html=True,
)

tab_est, tab_att, tab_hist = st.tabs(["Estimation", "En attente", "Historique"])

# ---------------------------------------------------------------- estimation
with tab_est:
    col_form, col_res = st.columns([1.15, 1], gap="large")

    with col_form:
        st.markdown('<div class="sect">Patient</div>', unsafe_allow_html=True)
        a, b = st.columns([2, 1])
        a.slider("Âge du patient", 0, 110, key="age")
        b.radio("Sexe", ["F", "M"], key="genre", horizontal=True)

        st.markdown('<div class="sect">Rendez-vous</div>', unsafe_allow_html=True)
        c, d = st.columns(2)
        c.date_input("Date de prise du rendez-vous", key="d_prise")
        d.date_input("Date du rendez-vous", key="d_rdv")
        delai = (st.session_state.d_rdv - st.session_state.d_prise).days
        if delai < 0:
            st.error("La date du rendez-vous doit être après la date de prise.")
        else:
            m1, m2 = st.columns(2)
            m1.metric("Délai d'attente", f"{delai} jours")
            m2.metric("Jour du rendez-vous", JOURS[st.session_state.d_rdv.weekday()])
            if delai > DELAI_MAX:
                st.warning(f"Délai hors de la plage observée (max {DELAI_MAX} jours dans les "
                           "données) : l'estimation est peu fiable.", icon="⚠️")
            elif delai > DELAI_RARE:
                st.info(f"Délai rare (moins de 1 % des rendez-vous dépassent {DELAI_RARE} jours) : "
                        "estimation à prendre avec prudence.", icon="ℹ️")

        st.selectbox("Quartier", QUARTIERS + [AUTRE], key="quartier_sel")
        if st.session_state.quartier_sel == AUTRE:
            st.text_input("Nom du quartier", key="quartier_libre")

        st.markdown('<div class="sect">Contexte</div>', unsafe_allow_html=True)
        e, f = st.columns(2)
        e.toggle("SMS de rappel déjà envoyé", key="sms")
        f.toggle("Aide sociale (bourse)", key="bourse")
        g, h, i = st.columns(3)
        g.toggle("Hypertension", key="hyper")
        h.toggle("Diabète", key="diab")
        i.toggle("Alcoolisme", key="alco")
        st.select_slider("Niveau de handicap", options=[0, 1, 2, 3, 4], key="handi")

        lancer = st.button("Estimer le risque", type="primary", use_container_width=True)

    with col_res:
        zone = st.container()
        if lancer:
            quartier = (st.session_state.quartier_libre
                        if st.session_state.quartier_sel == AUTRE
                        else st.session_state.quartier_sel).strip().upper()
            if delai < 0:
                zone.error("Corrigez les dates avant d'estimer le risque.")
            elif not quartier:
                zone.error("Indiquez le quartier du patient.")
            else:
                payload = {
                    "Age": int(st.session_state.age), "lead_days": int(delai),
                    "Scholarship": int(st.session_state.bourse),
                    "Hypertension": int(st.session_state.hyper),
                    "Diabetes": int(st.session_state.diab),
                    "Alcoholism": int(st.session_state.alco),
                    "Handicap": int(st.session_state.handi),
                    "SMS_received": int(st.session_state.sms),
                    "Gender": st.session_state.genre, "Neighbourhood": quartier,
                    "weekday": st.session_state.d_rdv.weekday(),
                }
                with zone:
                    try:
                        with st.spinner("Calcul en cours…"):
                            r = appeler_api(payload)
                        if r.status_code == 200:
                            res = r.json()
                            noter(payload, res)
                            afficher(res)
                            if delai > DELAI_MAX:
                                st.warning("Estimation peu fiable : le délai dépasse tout ce que le modèle a vu à l'entraînement. Ne pas s'y fier seule.", icon="⚠️")
                        elif r.status_code == 401:
                            st.error("Accès refusé : la clé d'accès est incorrecte. "
                                     "Contactez l'équipe technique.")
                        elif r.status_code == 422:
                            st.error("Certaines informations sont invalides. "
                                     "Vérifiez les champs saisis.")
                        else:
                            st.error(f"Erreur du service (code {r.status_code}). "
                                     "Réessayez plus tard.")
                    except (requests.ConnectionError, requests.Timeout):
                        st.session_state.attente.append(payload)
                        st.error("Service indisponible (hors ligne ?). Votre demande est "
                                 "**mise en attente** et pourra être renvoyée dès que le "
                                 "service sera de retour.")
        else:
            zone.markdown(
                """
<div class="card" style="text-align:center;padding:42px 22px">
  <div style="font-size:2.4rem">🩺</div>
  <div style="font-weight:700;margin-top:6px">Aucune estimation pour l'instant</div>
  <div style="color:#64748b;margin-top:4px">Renseignez le patient puis cliquez sur
  <b>Estimer le risque</b>.<br>Un profil d'exemple est disponible dans la barre latérale.</div>
</div>""",
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------- file d'attente
with tab_att:
    att = st.session_state.attente
    if not att:
        st.success("Aucune demande en attente.")
    else:
        st.warning(f"{len(att)} demande(s) enregistrée(s) pendant que le service était "
                   "indisponible.")
        st.dataframe(pd.DataFrame([{
            "Âge": p["Age"], "Sexe": p["Gender"], "Délai (j)": p["lead_days"],
            "Quartier": p["Neighbourhood"], "SMS": bool(p["SMS_received"]),
        } for p in att]), use_container_width=True, hide_index=True)
        if st.button("Renvoyer maintenant", type="primary"):
            restantes = []
            for p in att:
                try:
                    r = appeler_api(p)
                    if r.status_code == 200:
                        res = r.json()
                        noter(p, res)
                        afficher(res, contexte=f"âge {p['Age']}, délai {p['lead_days']} j")
                    else:
                        restantes.append(p)
                except (requests.ConnectionError, requests.Timeout):
                    restantes.append(p)
            st.session_state.attente = restantes
            if restantes:
                st.warning("Le service est toujours indisponible pour certaines demandes.")
            else:
                st.success("Toutes les demandes ont été traitées.")

# ---------------------------------------------------------------- historique
with tab_hist:
    hist = st.session_state.historique
    if not hist:
        st.info("Les estimations de cette session apparaîtront ici.")
    else:
        df = pd.DataFrame(hist)
        k1, k2, k3 = st.columns(3)
        k1.metric("Estimations", len(df))
        k2.metric("À relancer", int((df["Décision"] == "Relancer").sum()))
        k3.metric("Risque moyen", f"{df['Risque (%)'].mean():.0f} %")
        st.dataframe(
            df, use_container_width=True, hide_index=True,
            column_config={"Risque (%)": st.column_config.ProgressColumn(
                "Risque (%)", min_value=0, max_value=100, format="%d %%")})
        if st.button("Effacer l'historique"):
            st.session_state.historique = []
            st.rerun()

# ---------------------------------------------------------------- compteurs (sidebar)
with compteurs.container():
    c1, c2 = st.columns(2)
    c1.metric("Estimations", len(st.session_state.historique))
    c2.metric("En attente", len(st.session_state.attente))
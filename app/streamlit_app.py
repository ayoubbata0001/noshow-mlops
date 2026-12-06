import os
from datetime import date, timedelta

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8001")
API_KEY = os.getenv("API_KEY", "dev-key")

st.set_page_config(page_title="Risque de rendez-vous manqué", page_icon="🩺")
st.title("🩺 Risque de rendez-vous non honoré")
st.caption("Outil d'aide à la décision pour le secrétariat : "
           "il aide à choisir qui rappeler, il ne remplace pas votre jugement.")

if "attente" not in st.session_state:
    st.session_state.attente = []  # demandes en attente (mode hors ligne)


def appeler_api(payload):
    r = requests.post(f"{API_URL}/predict", json=payload,
                      headers={"X-API-Key": API_KEY}, timeout=5)
    return r


def afficher(res):
    pct = round(res["risque"] * 100)
    if res["relancer"]:
        st.warning(f"Risque estimé : **{pct} %** → rappeler / envoyer un SMS.")
    else:
        st.success(f"Risque estimé : **{pct} %** → pas de rappel prioritaire.")
    st.caption(f"Modèle : {res['modele']} · seuil de décision : {res['seuil']}")
    if res.get("avertissement"):
        st.info(res["avertissement"])


with st.form("patient"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Âge du patient", 0, 110, 35)
    genre = c2.selectbox("Sexe", ["F", "M"])
    d_prise = c1.date_input("Date de prise du rendez-vous", date.today())
    d_rdv = c2.date_input("Date du rendez-vous", date.today() + timedelta(days=14))
    quartier = st.text_input("Quartier", "JARDIM CAMBURI")
    sms = st.checkbox("SMS de rappel déjà envoyé")
    bourse = st.checkbox("Bénéficiaire d'une aide sociale (bourse)")
    c3, c4, c5 = st.columns(3)
    hyper = c3.checkbox("Hypertension")
    diab = c4.checkbox("Diabète")
    alco = c5.checkbox("Alcoolisme")
    handi = st.selectbox("Niveau de handicap", [0, 1, 2, 3, 4])
    ok = st.form_submit_button("Estimer le risque")

if ok:
    lead = (d_rdv - d_prise).days
    if lead < 0:
        st.error("La date du rendez-vous doit être après la date de prise.")
    else:
        payload = {"Age": int(age), "lead_days": lead, "Scholarship": int(bourse),
                   "Hypertension": int(hyper), "Diabetes": int(diab),
                   "Alcoholism": int(alco), "Handicap": int(handi),
                   "SMS_received": int(sms), "Gender": genre,
                   "Neighbourhood": quartier.strip().upper(),
                   "weekday": d_rdv.weekday()}
        try:
            r = appeler_api(payload)
            if r.status_code == 200:
                afficher(r.json())
            elif r.status_code == 401:
                st.error("Accès refusé : la clé d'accès est incorrecte. Contactez l'équipe technique.")
            elif r.status_code == 422:
                st.error("Certaines informations sont invalides. Vérifiez les champs saisis.")
            else:
                st.error(f"Erreur du service (code {r.status_code}). Réessayez plus tard.")
        except (requests.ConnectionError, requests.Timeout):
            st.session_state.attente.append(payload)
            st.error("Service indisponible (hors ligne ?). Votre demande est **mise en attente** "
                     "et pourra être renvoyée dès que le service sera de retour.")

if st.session_state.attente:
    st.divider()
    st.subheader(f"Demandes en attente ({len(st.session_state.attente)})")
    if st.button("Renvoyer maintenant"):
        restantes = []
        for p in st.session_state.attente:
            try:
                r = appeler_api(p)
                if r.status_code == 200:
                    st.write(f"Âge {p['Age']}, délai {p['lead_days']} j →")
                    afficher(r.json())
                else:
                    restantes.append(p)
            except (requests.ConnectionError, requests.Timeout):
                restantes.append(p)
        st.session_state.attente = restantes
        if restantes:
            st.warning("Le service est toujours indisponible pour certaines demandes.")
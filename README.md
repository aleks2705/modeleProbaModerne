# Projet 1.7 (Sujet B) : Processus Gaussiens & Quantification d'Incertitude

Ce projet explore l'utilisation des **Processus Gaussiens (Gaussian Processes)** pour la modélisation de fonctions non-linéaires et la quantification de l'incertitude, dans le cadre du cours "IA Probabiliste".

## 🎯 Objectif
Contrairement aux réseaux de neurones classiques qui donnent une prédiction ponctuelle (souvent avec trop de confiance), les Processus Gaussiens fournissent une distribution de probabilité sur les fonctions possibles. Cela nous permet d'obtenir :
1. Une prédiction moyenne.
2. Un intervalle de confiance (incertitude) qui varie selon la densité des données.

## 🛠 Installation
Le projet utilise Python 3 :

```bash
pip install numpy matplotlib scikit-learn
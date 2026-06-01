# Rapport Technique et Metier

# MachineGuardOps

## 1. Resume du projet

MachineGuardOps est un MVP MLOps complet pour la maintenance predictive industrielle.

L'objectif est de predire si une machine industrielle risque de tomber en panne a partir de donnees capteurs. Le probleme est formule comme une classification binaire :

- `0` : aucune panne attendue
- `1` : panne machine probable

Le projet couvre toute la chaine MLOps :

- ingestion des donnees
- preprocessing
- entrainement de plusieurs modeles
- selection du meilleur modele avec F1-score
- suivi des experiences avec MLflow
- versioning pipeline/data avec DVC
- serving avec FastAPI
- monitoring avec Prometheus
- dashboard avec Grafana
- orchestration avec Docker Compose
- tests automatises
- CI/CD avec GitHub Actions

## 2. Besoin metier

Dans un environnement industriel, une panne machine peut causer :

- arret de production
- couts de maintenance eleves
- perte de qualite
- retard de livraison
- risque de securite

La maintenance predictive permet d'anticiper les pannes en utilisant les donnees capteurs. Au lieu d'attendre qu'une machine tombe en panne, le systeme predit un risque de panne et aide les equipes maintenance a intervenir plus tot.

## 3. Objectif metier

Le modele doit repondre a la question suivante :

> A partir des donnees capteurs actuelles, est-ce que la machine risque de tomber en panne ?

Exemple d'entree :

```json
{
  "type": "L",
  "air_temperature": 298.1,
  "process_temperature": 308.6,
  "rotational_speed": 1551,
  "torque": 42.8,
  "tool_wear": 0
}
```

Exemple de sortie :

```json
{
  "machine_failure": 0,
  "label": "No failure expected",
  "failure_probability": 0.08,
  "model_version": "best_model.pkl"
}
```

## 4. Dataset utilise

Le dataset utilise est AI4I 2020 Predictive Maintenance Dataset, disponible sur UCI Machine Learning Repository.

Lien :

https://archive.ics.uci.edu/dataset/601/ai4i

Le dataset contient des donnees simulees de machines industrielles avec des variables capteurs.

Dans ce projet, les features utilisees sont :

- `Type`
- `Air temperature`
- `Process temperature`
- `Rotational speed`
- `Torque`
- `Tool wear`

La cible est :

- `Machine failure`

## 5. Pourquoi classification binaire

La variable cible `Machine failure` indique si une panne s'est produite ou non.

Donc le probleme est naturellement une classification binaire :

- classe negative : pas de panne
- classe positive : panne

## 6. Pourquoi F1-score

Le dataset est desequilibre. Les pannes sont beaucoup plus rares que les cas normaux.

Dans ce cas, l'accuracy seule peut etre trompeuse.

Exemple :

Si 97% des machines ne tombent pas en panne, un modele qui predit toujours "pas de panne" peut avoir 97% d'accuracy, mais il est inutile pour detecter les pannes.

C'est pour cela que le projet utilise le F1-score comme metrique principale.

Le F1-score combine :

- precision : parmi les pannes predites, combien sont vraiment des pannes
- recall : parmi les vraies pannes, combien sont detectees

Formule :

```text
F1 = 2 * precision * recall / (precision + recall)
```

## 7. Modeles entraines

Le projet compare 3 modeles :

1. Logistic Regression
2. Random Forest
3. XGBoost

Le meilleur modele est selectionne selon le F1-score.

Les metriques loggees sont :

- accuracy
- precision
- recall
- F1-score
- ROC-AUC

## 8. Resultats obtenus

Lors du dernier entrainement, le meilleur modele selectionne est :

```text
XGBoost
```

Metriques :

```text
accuracy  = 0.9875
precision = 0.9388
recall    = 0.6765
f1        = 0.7863
roc_auc   = 0.9753
```

Interpretation :

- l'accuracy est tres elevee
- la precision est tres bonne
- le recall est correct mais peut encore etre ameliore
- le F1-score montre un bon compromis
- ROC-AUC est tres eleve, donc le modele separe bien les classes

## 9. Architecture globale

Architecture logique :

```text
Developer
   |
   v
GitHub Actions CI/CD
   |
   v
Docker Compose Stack
   |
   +-- api
   +-- trainer
   +-- mlflow
   +-- postgres
   +-- minio
   +-- prometheus
   +-- grafana
```

Architecture d'execution :

```text
trainer
  -> dvc repro
  -> download_data
  -> preprocess
  -> train
  -> evaluate
  -> save best_model.pkl
  -> log experiments to MLflow

api
  -> load best_model.pkl
  -> expose /health
  -> expose /predict
  -> expose /metrics

prometheus
  -> scrape api:8000/metrics

grafana
  -> read Prometheus
  -> display dashboard
```

## 10. Services Docker Compose

### 10.1 api

Service FastAPI.

Responsabilites :

- charger le meilleur modele
- exposer une route de sante
- exposer une route de prediction
- exposer les metriques Prometheus

Ports :

```text
localhost:8000
```

Routes :

```text
GET  /health
POST /predict
GET  /metrics
```

### 10.2 trainer

Service responsable de l'entrainement.

Commande principale :

```bash
dvc repro
```

Le trainer execute toute la pipeline DVC :

- telechargement des donnees
- preprocessing
- training
- evaluation

### 10.3 mlflow

MLflow sert a suivre les experiences.

Il enregistre :

- les runs
- les parametres
- les metriques
- les modeles
- les artifacts

Port local utilise :

```text
localhost:5001
```

Note : dans Docker, MLflow ecoute toujours sur `5000`, mais il est expose sur `5001` cote machine locale parce que le port `5000` etait deja utilise.

### 10.4 postgres

PostgreSQL est utilise comme backend store MLflow.

Il stocke les metadonnees MLflow :

- experiments
- runs
- params
- metrics
- tags

### 10.5 minio

MinIO est un stockage compatible S3.

Il est utilise pour stocker les artifacts MLflow.

Port console :

```text
localhost:9001
```

Identifiants :

```text
user: minioadmin
password: minioadmin
```

### 10.6 prometheus

Prometheus collecte les metriques exposees par l'API.

Port local :

```text
localhost:9091
```

Note : Prometheus ecoute sur `9090` dans Docker, mais il est expose sur `9091` cote machine locale parce que le port `9090` etait deja utilise.

### 10.7 grafana

Grafana visualise les metriques Prometheus.

Port local :

```text
localhost:3001
```

Note : Grafana ecoute sur `3000` dans Docker, mais il est expose sur `3001` cote machine locale parce que le port `3000` etait deja utilise.

Identifiants :

```text
user: admin
password: admin
```

## 11. Structure du projet

```text
MachineGuardOps/
  .dvc/
  .github/
    workflows/
      ci.yml
  artifacts/
    metrics/
    models/
  data/
    raw/
    processed/
  monitoring/
    prometheus/
      prometheus.yml
    grafana/
      dashboards/
      provisioning/
  src/
    api/
      main.py
    data/
      download_data.py
      preprocess.py
    models/
      common.py
      train.py
      evaluate.py
  tests/
  docker-compose.yml
  Dockerfile
  dvc.yaml
  params.yaml
  requirements.txt
  README.md
```

## 12. Explication des fichiers principaux

### 12.1 requirements.txt

Ce fichier contient les dependances Python.

Dependances principales :

```text
fastapi
uvicorn
pandas
numpy
scikit-learn
xgboost
mlflow
dvc[s3]
ucimlrepo
joblib
prometheus-client
pytest
httpx
boto3
psycopg2-binary
```

Choix important :

```text
xgboost==1.7.6
```

Cette version est utilisee pour eviter l'installation de dependances GPU inutiles comme `nvidia-nccl-cu12`.

### 12.2 Dockerfile

Le Dockerfile construit l'image Python commune pour :

- api
- trainer
- mlflow

Il installe :

- Python 3.11
- dependances systeme minimales
- dependances Python du projet

Commande par defaut :

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### 12.3 docker-compose.yml

Ce fichier orchestre tous les services.

Il garantit que :

- Postgres demarre avant MLflow
- MinIO demarre avant MLflow
- MLflow demarre avant trainer
- trainer termine avant api
- api devient healthy avant Prometheus
- Prometheus demarre avant Grafana

### 12.4 dvc.yaml

Ce fichier definit la pipeline DVC.

Stages :

```text
download_data
preprocess
train
evaluate
```

Chaque stage declare :

- commande a executer
- dependances
- sorties
- metriques

### 12.5 params.yaml

Ce fichier contient les hyperparametres et chemins.

Exemples :

```yaml
data:
  test_size: 0.2
  random_state: 42

training:
  scoring_metric: f1
```

Avantage :

Les parametres sont separes du code. Il est donc possible de modifier un hyperparametre sans changer le script Python.

## 13. Explication du code data

### 13.1 src/data/download_data.py

Role :

- telecharger le dataset AI4I 2020 depuis UCI
- sauvegarder le fichier CSV dans `data/raw/ai4i2020.csv`

Pourquoi :

Cela rend le projet reproductible. Le dataset est recupere automatiquement par la pipeline.

Commande executee par DVC :

```bash
python -m src.data.download_data
```

### 13.2 src/data/preprocess.py

Role :

- lire `data/raw/ai4i2020.csv`
- selectionner les colonnes utiles
- separer features et target
- faire un train/test split stratifie
- sauvegarder les fichiers processed

Sorties :

```text
data/processed/X_train.csv
data/processed/X_test.csv
data/processed/y_train.csv
data/processed/y_test.csv
```

Pourquoi un split stratifie :

Le dataset est desequilibre. La stratification conserve le meme ratio de classes dans train et test.

Commande executee par DVC :

```bash
python -m src.data.preprocess
```

## 14. Explication du code model

### 14.1 src/models/common.py

Ce fichier contient les fonctions partagees :

- liste des features
- chargement du modele
- calcul des metriques
- sauvegarde JSON

Pourquoi :

Eviter de dupliquer le meme code dans `train.py`, `evaluate.py` et l'API.

### 14.2 src/models/train.py

Role :

- charger les donnees processed
- construire le preprocessing
- entrainer 3 modeles
- evaluer chaque modele
- logger les resultats dans MLflow
- selectionner le meilleur modele selon le F1-score
- sauvegarder le meilleur modele

Pipeline ML :

```text
Input data
  -> OneHotEncoder for Type
  -> StandardScaler for numeric features
  -> Model
```

Pourquoi OneHotEncoder :

La variable `Type` est categorielle (`L`, `M`, `H`). Les modeles ML ont besoin de donnees numeriques.

Pourquoi StandardScaler :

La regression logistique est sensible a l'echelle des variables. StandardScaler stabilise l'apprentissage.

Pourquoi Pipeline sklearn :

Le preprocessing et le modele sont sauvegardes ensemble. L'API peut donc charger un seul fichier `best_model.pkl`.

Commande executee par DVC :

```bash
python -m src.models.train
```

### 14.3 src/models/evaluate.py

Role :

- charger le meilleur modele
- evaluer sur le test set
- sauvegarder les metriques finales

Sortie :

```text
artifacts/metrics/evaluation_metrics.json
```

Commande executee par DVC :

```bash
python -m src.models.evaluate
```

## 15. Explication du code API

### 15.1 src/api/main.py

Ce fichier definit l'application FastAPI.

Au demarrage, l'API charge :

```text
artifacts/models/best_model.pkl
artifacts/models/model_metadata.json
```

### Route /health

Commande :

```http
GET /health
```

Role :

- verifier si l'API est active
- verifier si le modele est charge

Exemple :

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": "/app/artifacts/models/best_model.pkl",
  "model_version": "best_model.pkl"
}
```

### Route /predict

Commande :

```http
POST /predict
```

Role :

- recevoir les donnees capteurs
- convertir les champs API vers les noms de colonnes du modele
- predire la classe
- retourner la probabilite de panne

### Route /metrics

Commande :

```http
GET /metrics
```

Role :

- exposer les metriques Prometheus

Metriques custom :

```text
machineguard_predictions_total
machineguard_failure_probability
```

## 16. Monitoring

### 16.1 Prometheus

Prometheus scrape :

```text
api:8000/metrics
```

Configuration :

```text
monitoring/prometheus/prometheus.yml
```

Pour verifier Prometheus :

```powershell
curl.exe http://localhost:9091/-/healthy
```

Pour verifier les targets :

```powershell
curl.exe http://localhost:9091/api/v1/targets
```

### 16.2 Grafana

Grafana utilise Prometheus comme datasource.

Datasource :

```text
monitoring/grafana/provisioning/datasources/prometheus.yml
```

Dashboard :

```text
monitoring/grafana/dashboards/machineguardops-api.json
```

Si le dashboard affiche `No data`, il faut generer des predictions.

Commande :

```powershell
$body = @{
  type='L'
  air_temperature=298.1
  process_temperature=308.6
  rotational_speed=1551
  torque=42.8
  tool_wear=0
} | ConvertTo-Json

1..10 | ForEach-Object {
  Invoke-RestMethod -Uri http://localhost:8000/predict `
    -Method Post `
    -ContentType 'application/json' `
    -Body $body
}
```

## 17. Tests

Les tests sont dans :

```text
tests/
```

Ils verifient :

- route `/health`
- route `/predict`
- contrat des colonnes de preprocessing
- comportement si le modele n'est pas charge

Commande :

```powershell
python -m pytest -q
```

Resultat attendu :

```text
4 passed
```

## 18. CI/CD GitHub Actions

Workflow :

```text
.github/workflows/ci.yml
```

Le pipeline CI fait :

1. checkout du code
2. installation Python
3. installation des dependances
4. execution des tests
5. validation de Docker Compose
6. build des images Docker

Commande equivalente locale :

```powershell
python -m pytest -q
docker compose config --quiet
docker compose build
```

## 19. Commandes completes d'execution

### 19.1 Aller dans le projet

```powershell
cd C:\MachineGuardOps
```

### 19.2 Creer le fichier .env

```powershell
Copy-Item .env.example .env
```

Le fichier `.env` contient les variables locales Docker Compose.

Il ne faut pas le pousser sur GitHub.

### 19.3 Tester le code localement

```powershell
python -m pytest -q
```

### 19.4 Verifier Docker Compose

```powershell
docker compose config --quiet
```

### 19.5 Nettoyer Docker

```powershell
docker compose down -v
```

Optionnel :

```powershell
docker builder prune -f
```

### 19.6 Builder les images

```powershell
docker compose build --no-cache
```

### 19.7 Lancer la stack

```powershell
docker compose up -d
```

### 19.8 Verifier les services

```powershell
docker compose ps
```

### 19.9 Suivre les logs du trainer

```powershell
docker compose logs -f trainer
```

### 19.10 Suivre tous les logs

```powershell
docker compose logs -f
```

## 20. Commandes de test API

### 20.1 Health check

```powershell
curl.exe http://localhost:8000/health
```

### 20.2 Prediction avec PowerShell

```powershell
$body = @{
  type='L'
  air_temperature=298.1
  process_temperature=308.6
  rotational_speed=1551
  torque=42.8
  tool_wear=0
} | ConvertTo-Json

Invoke-RestMethod -Uri http://localhost:8000/predict `
  -Method Post `
  -ContentType 'application/json' `
  -Body $body
```

### 20.3 Generer plusieurs predictions pour Grafana

```powershell
1..20 | ForEach-Object {
  Invoke-RestMethod -Uri http://localhost:8000/predict `
    -Method Post `
    -ContentType 'application/json' `
    -Body $body
}
```

### 20.4 Voir les metriques API

```powershell
curl.exe http://localhost:8000/metrics
```

### 20.5 Verifier Prometheus

```powershell
curl.exe http://localhost:9091/-/healthy
```

### 20.6 Query Prometheus

```powershell
curl.exe "http://localhost:9091/api/v1/query?query=sum(machineguard_predictions_total)"
```

## 21. URLs utiles

```text
FastAPI docs : http://localhost:8000/docs
MLflow       : http://localhost:5001
MinIO        : http://localhost:9001
Prometheus   : http://localhost:9091
Grafana      : http://localhost:3001
```

## 22. Commandes DVC

### 22.1 Executer la pipeline via Docker

Commande recommandee :

```powershell
docker compose run --rm trainer dvc repro
```

### 22.2 Voir les metriques DVC via Docker

```powershell
docker compose run --rm trainer dvc metrics show
```

### 22.3 Voir le status DVC via Docker

```powershell
docker compose run --rm trainer dvc status
```

### 22.4 Voir le DAG DVC

```powershell
docker compose run --rm trainer dvc dag
```

### 22.5 Commandes DVC locales

Si les dependances sont installees localement :

```powershell
dvc repro
dvc metrics show
dvc status
dvc dag
```

### 22.6 Pourquoi DVC

DVC permet de versionner :

- pipelines ML
- datasets
- modeles
- metriques

Dans ce projet, DVC garantit que les etapes sont reproductibles.

Si une entree ne change pas, DVC saute le stage :

```text
Stage 'train' didn't change, skipping
```

## 23. Commandes Git

### 23.1 Initialiser Git

```powershell
cd C:\MachineGuardOps
git init
```

### 23.2 Ajouter les fichiers

```powershell
git add .
```

### 23.3 Premier commit

```powershell
git commit -m "Initial MachineGuardOps MLOps MVP"
```

### 23.4 Branche main

```powershell
git branch -M main
```

### 23.5 Ajouter le remote GitHub

```powershell
git remote add origin https://github.com/TON_USERNAME/MachineGuardOps.git
```

### 23.6 Pousser vers GitHub

```powershell
git push -u origin main
```

### 23.7 Apres modifications

```powershell
git status
git add .
git commit -m "Update MachineGuardOps"
git push
```

## 24. Commandes pour verifier les resultats

### 24.1 Verifier que le modele existe

```powershell
Test-Path C:\MachineGuardOps\artifacts\models\best_model.pkl
```

Resultat attendu :

```text
True
```

### 24.2 Voir les metriques finales

```powershell
Get-Content C:\MachineGuardOps\artifacts\metrics\evaluation_metrics.json
```

### 24.3 Voir le modele selectionne

```powershell
Get-Content C:\MachineGuardOps\artifacts\models\model_metadata.json
```

### 24.4 Verifier MLflow

Ouvrir :

```powershell
start http://localhost:5001
```

Dans MLflow, verifier :

- experiment `MachineGuardOps`
- runs `logistic_regression`, `random_forest`, `xgboost`
- metriques
- artifacts model

### 24.5 Verifier Grafana

Ouvrir :

```powershell
start http://localhost:3001
```

Puis :

```text
Dashboards -> MachineGuardOps -> MachineGuardOps API
```

Si `No data`, generer des predictions puis refresh.

## 25. Problemes rencontres et solutions

### 25.1 Port MLflow deja utilise

Erreur :

```text
Bind for 0.0.0.0:5000 failed: port is already allocated
```

Solution :

```yaml
ports:
  - "5001:5000"
```

MLflow est donc accessible sur :

```text
http://localhost:5001
```

### 25.2 Port Prometheus deja utilise

Erreur :

```text
Bind for 0.0.0.0:9090 failed: port is already allocated
```

Solution :

```yaml
ports:
  - "9091:9090"
```

Prometheus est donc accessible sur :

```text
http://localhost:9091
```

### 25.3 Port Grafana deja utilise

Erreur :

```text
Bind for 0.0.0.0:3000 failed: port is already allocated
```

Solution :

```yaml
ports:
  - "3001:3000"
```

Grafana est donc accessible sur :

```text
http://localhost:3001
```

### 25.4 XGBoost installait des dependances GPU

Probleme :

```text
nvidia-nccl-cu12
```

Solution :

Utiliser :

```text
xgboost==1.7.6
```

Cette version est adaptee au CPU pour ce MVP.

### 25.5 Grafana affichait No data

Causes :

- aucune prediction n'avait encore ete envoyee
- la datasource Prometheus n'avait pas d'UID fixe

Solutions :

- generer des predictions
- ajouter :

```yaml
uid: Prometheus
```

dans :

```text
monitoring/grafana/provisioning/datasources/prometheus.yml
```

## 26. Justification des choix techniques

### Docker

Docker garantit que le projet tourne de la meme maniere sur differentes machines.

### Docker Compose

Docker Compose orchestre tous les services avec une seule commande.

### DVC

DVC rend la pipeline ML reproductible.

### MLflow

MLflow garde l'historique des experiences, des parametres et des metriques.

### FastAPI

FastAPI est rapide, moderne, documente automatiquement les endpoints et convient tres bien au serving ML.

### Prometheus

Prometheus est un standard pour collecter des metriques.

### Grafana

Grafana permet de visualiser les metriques dans un dashboard.

### PostgreSQL

PostgreSQL est robuste pour stocker les metadonnees MLflow.

### MinIO

MinIO simule un stockage S3 local, utile pour un MVP reproductible.

### GitHub Actions

GitHub Actions automatise les tests et le build a chaque push ou pull request.

## 27. Limites du MVP

Le projet est complet pour un MVP, mais il reste des axes d'amelioration :

- ajouter un modele registry MLflow complet
- deployer sur Kubernetes
- ajouter drift detection
- ajouter alerting Prometheus
- ajouter authentification API
- ajouter validation avancee des donnees
- ajouter monitoring de performance modele en production
- ajouter signature MLflow avec input example

## 28. Conclusion

MachineGuardOps montre une chaine MLOps complete de bout en bout :

- donnees
- preprocessing
- entrainement
- evaluation
- tracking
- serving
- monitoring
- dashboarding
- tests
- CI/CD
- orchestration Docker Compose

Le MVP est reproductible avec :

```powershell
docker compose up -d
```

Le modele final selectionne est XGBoost avec un F1-score d'environ :

```text
0.7863
```

Ce projet constitue une base solide pour un systeme de maintenance predictive industriel.

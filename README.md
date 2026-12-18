# Eksperimen_SML_ASEP_HARYANA_SAPUTRA

Submission **Membangun Sistem Machine Learning** (Dicoding) — klasifikasi *poker hand*
dengan RandomForest, dilacak dengan MLflow di DagsHub dan data yang dilacak DVC.

## Isi

- `Eksperimen_SML_Full_ASEP_HARYANA_SAPUTRA.ipynb` — notebook eksperimen lengkap
  (preprocessing → training → evaluasi).
- `preprocessing/` — dataset mentah (`pokerhand_raw`, dilacak `.dvc` / `pokerhand_raw.dvc`)
  dan hasil preprocessing (`pokerhand_preprocessing/X_train.csv`, `X_test.csv`,
  `y_train.csv`, `y_test.csv`).
- `Membangun_model/` — `modelling.py`, `modelling_tuning.py`, `requirements.txt`,
  bukti run MLflow di DagsHub (`Dagshub.txt`).
- `Monitoring dan Logging/` — `prometheus_exporter.py`, `prometheus.yml`, `alert_rules.yml`,
  `docker-compose.yml`, `inference.py`, dashboard Grafana, bukti alerting.
- `Workflow-CI/` — tautan ke repo CI: <https://github.com/MythEclipse/Eksperimen_SML_Workflow-CI>
- `submission_final_v3/SMSML_ASEP_HARYANA_SAPUTRA/` — paket submission final.
- `best_model_local/`, `local_model_export/` — MLflow model artifacts.

## Menjalankan

```bash
pip install -r requirements.txt
# eksperimen: buka Eksperimen_SML_Full_ASEP_HARYANA_SAPUTRA.ipynb
# training:   python Membangun_model/modelling.py
```

Environment yang dibutuhkan ada di `.env.template` (`DAGSHUB_TOKEN`, `DOCKER_USERNAME`,
`DOCKER_PASSWORD`).

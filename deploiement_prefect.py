"""Déploiements Prefect : lancement planifié des flows (tous les jours)."""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import flow_all, flow_train

if __name__ == "__main__":
    daily_all = flow_all.to_deployment(
        name="ml-pipeline-all",
        schedules=[CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis")],
        tags=["mlops", "full-pipeline"],
    )
    daily_train = flow_train.to_deployment(
        name="ml-pipeline-train",
        schedules=[CronSchedule(cron="30 2 * * *", timezone="Africa/Tunis")],
        tags=["mlops", "train"],
    )
    serve(daily_all, daily_train)

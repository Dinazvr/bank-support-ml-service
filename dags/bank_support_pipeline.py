from pathlib import Path
from datetime import datetime, timezone
from airflow.sdk import DAG
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import Param

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_PATH = PROJECT_ROOT / ".venv/bin/python"

with DAG(
    dag_id="bank_support_pipeline",
    description="ML pipeline for bank support classification",
    start_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    default_args={"retries": 0},
    params={
        "min_macro_f1": Param(
            0.75,
            type="number",
            minimum=0.0,
            maximum=1.0
        )
    },
    tags=["ml", "bank-support"]
) as dag:

    clean = BashOperator(
        task_id="clean",
        bash_command=f'"{PYTHON_PATH}" -m pipeline.clean_artifacts',
        cwd=str(PROJECT_ROOT)
    )

    prepare = BashOperator(
        task_id="prepare",
        bash_command=f'"{PYTHON_PATH}" -m pipeline.prepare_step',
        cwd=str(PROJECT_ROOT)
    )

    train = BashOperator(
        task_id="train",
        bash_command=f'"{PYTHON_PATH}" -m pipeline.train_step',
        cwd=str(PROJECT_ROOT)
    )

    evaluate = BashOperator(
        task_id="evaluate",
        bash_command=f'"{PYTHON_PATH}" -m pipeline.evaluate_step',
        cwd=str(PROJECT_ROOT)
    )

    validate = BashOperator(
        task_id="validate",
        bash_command=(
            f'"{PYTHON_PATH}" -c "'
            "import pipeline.evaluate_independent as evaluator; "
            "evaluator.MIN_MACRO_F1 = {{ params.min_macro_f1 }}; "
            "from pipeline.validate_step import validate_step; "
            'validate_step()"'
        ),
        cwd=str(PROJECT_ROOT)
    )

    publish = BashOperator(
        task_id="publish",
        bash_command=f'"{PYTHON_PATH}" -m pipeline.publish_step',
        cwd=str(PROJECT_ROOT)
    )

    clean >> prepare >> train >> evaluate >> validate >> publish
from pipeline.prepare_step import prepare_step
from pipeline.train_step import train_step
from pipeline.evaluate_step import evaluate_step
from pipeline.validate_step import validate_step
from pipeline.publish_step import publish_step
from pipeline.clean_artifacts import clean_artifacts

def run_pipeline():
    print("\nClean")
    clean_artifacts()
    
    print("\nPrepare")
    prepare_step()

    print("\nTrain")
    train_step()

    print("\nEvaluate")
    evaluate_step()

    print("\nValidate")
    validate_step()

    print("\nPublish")
    publish_step()

    print("\nPipeline completed successfully")

if __name__ == "__main__":
    run_pipeline()
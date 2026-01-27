"""Train Vision AI custom model for political content detection.

Uses Google Cloud Vertex AI to train a custom image classifier
for political content detection focused on child safety.
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, List
import logging
import time

from google.cloud import aiplatform
from google.cloud import storage
from google.cloud.aiplatform import gapic as aip
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class PoliticalContentModelTrainer:
    """Train custom Vision AI model for political content."""

    def __init__(
        self,
        project_id: str,
        bucket_name: str,
        location: str = "us-central1",
        display_name: str = "political-content-classifier-v1"
    ):
        """Initialize trainer.
        
        Args:
            project_id: Google Cloud project ID
            bucket_name: GCS bucket for training data
            location: Google Cloud region
            display_name: Name for the trained model
        """
        self.project_id = project_id
        self.bucket_name = bucket_name
        self.location = location
        self.display_name = display_name
        
        # Initialize Vertex AI
        aiplatform.init(project=project_id, location=location)
        self.storage_client = storage.Client(project=project_id)

    def upload_training_data(self, local_dir: str) -> str:
        """Upload synthetic images to GCS."""
        bucket = self.storage_client.bucket(self.bucket_name)
        gcs_dir = "political-content-training/data"
        
        local_path = Path(local_dir)
        uploaded_count = 0
        
        for image_path in local_path.glob("**/*.png"):
            relative_path = image_path.relative_to(local_path)
            gcs_path = f"{gcs_dir}/{relative_path}"
            blob = bucket.blob(gcs_path)
            blob.upload_from_filename(str(image_path))
            uploaded_count += 1
            logger.info(f"Uploaded {gcs_path}")
        
        logger.info(f"Uploaded {uploaded_count} training images")
        return f"gs://{self.bucket_name}/{gcs_dir}"

    def upload_manifest(self, manifest_path: str) -> str:
        """Upload training manifest to GCS."""
        bucket = self.storage_client.bucket(self.bucket_name)
        gcs_path = "political-content-training/manifest.jsonl"
        blob = bucket.blob(gcs_path)
        blob.upload_from_filename(manifest_path)
        logger.info(f"Uploaded manifest to gs://{self.bucket_name}/{gcs_path}")
        return f"gs://{self.bucket_name}/{gcs_path}"

    def create_dataset(self, manifest_gcs_path: str) -> str:
        """Create Vertex AI dataset from manifest."""
        dataset = aiplatform.ImageDataset.create(
            display_name="political-content-training",
            gcs_source=manifest_gcs_path,
            import_schema_version="image_classification_single_label_gs_v1"
        )
        logger.info(f"Created dataset: {dataset.resource_name}")
        return dataset.resource_name

    def train_model(
        self,
        dataset_id: str,
        training_budget_milli_node_hours: int = 8000,
    ) -> str:
        """Train custom image classification model.
        
        Args:
            dataset_id: Vertex AI dataset resource ID
            training_budget_milli_node_hours: Training budget (8000 ~= 8 hours)
        
        Returns:
            Model resource name
        """
        job = aiplatform.AutoMLImageTrainingJob(
            display_name=self.display_name,
            prediction_type="classification",
            multi_label=False,
        )
        
        model = job.run(
            dataset=dataset_id,
            training_budget_milli_node_hours=training_budget_milli_node_hours,
            disable_early_stopping=False,
        )
        
        logger.info(f"Model trained: {model.resource_name}")
        return model.resource_name

    def deploy_model(self, model_id: str, endpoint_name: str = "political-content-endpoint") -> str:
        """Deploy trained model to endpoint."""
        model = aiplatform.Model(model_id)
        
        endpoint = aiplatform.Endpoint.create(
            display_name=endpoint_name,
        )
        
        model.deploy(endpoint=endpoint, machine_type="n1-standard-2")
        logger.info(f"Model deployed to endpoint: {endpoint.resource_name}")
        return endpoint.resource_name

    def evaluate_model(self, model_id: str) -> Dict:
        """Get model evaluation metrics."""
        model = aiplatform.Model(model_id)
        
        # Get model evaluations
        evals = aiplatform.ModelEvaluation.list(filter=f'model_id="{model_id}"')
        
        results = {}
        for eval_result in evals:
            results['precision'] = eval_result.metrics.get('precision', 'N/A')
            results['recall'] = eval_result.metrics.get('recall', 'N/A')
            results['f1_score'] = eval_result.metrics.get('f1_score', 'N/A')
            results['accuracy'] = eval_result.metrics.get('accuracy', 'N/A')
        
        logger.info(f"Model evaluation: {results}")
        return results

    def predict(self, endpoint_id: str, image_file: str) -> Dict:
        """Make prediction on single image."""
        endpoint = aiplatform.Endpoint(endpoint_id)
        
        with open(image_file, 'rb') as f:
            image_data = f.read()
        
        # Prepare request
        instances = [
            {
                "imageData": image_data.hex()
            }
        ]
        
        response = endpoint.predict(instances=instances)
        
        predictions = response.predictions[0]
        logger.info(f"Prediction: {predictions}")
        return predictions

    def batch_predict(
        self,
        model_id: str,
        input_gcs_path: str,
        output_gcs_path: str,
    ) -> str:
        """Run batch prediction on images."""
        model = aiplatform.Model(model_id)
        
        batch_predict_job = model.batch_predict(
            job_display_name="political-content-batch-predict",
            gcs_source=input_gcs_path,
            gcs_destination_prefix=output_gcs_path,
            instances_format="image",
            predictions_format="jsonl",
        )
        
        logger.info(f"Batch prediction job: {batch_predict_job.resource_name}")
        return batch_predict_job.resource_name


class PoliticalContentModelPipeline:
    """End-to-end pipeline for training political content model."""

    def __init__(
        self,
        project_id: str,
        bucket_name: str,
        dataset_dir: str = "political_dataset",
    ):
        """Initialize pipeline."""
        self.project_id = project_id
        self.bucket_name = bucket_name
        self.dataset_dir = dataset_dir
        self.trainer = PoliticalContentModelTrainer(
            project_id=project_id,
            bucket_name=bucket_name,
        )

    def run_full_pipeline(self) -> Dict[str, str]:
        """Execute full training pipeline."""
        results = {}
        
        # Step 1: Generate synthetic data
        logger.info("Step 1: Generating synthetic political content...")
        from political_content_generator import PoliticalDatasetGenerator
        generator = PoliticalDatasetGenerator(self.dataset_dir)
        paths = generator.generate_dataset(num_per_entity=50)  # More data for training
        manifest_path = generator.create_dataset_manifest(paths)
        results['generated_images'] = sum(len(p) for p in paths.values())
        logger.info(f"Generated {results['generated_images']} images")
        
        # Step 2: Upload data
        logger.info("Step 2: Uploading training data...")
        data_gcs_path = self.trainer.upload_training_data(Path(self.dataset_dir) / "synthetic")
        manifest_gcs_path = self.trainer.upload_manifest(manifest_path)
        results['data_gcs_path'] = data_gcs_path
        results['manifest_gcs_path'] = manifest_gcs_path
        
        # Step 3: Create dataset
        logger.info("Step 3: Creating Vertex AI dataset...")
        dataset_id = self.trainer.create_dataset(manifest_gcs_path)
        results['dataset_id'] = dataset_id
        
        # Step 4: Train model
        logger.info("Step 4: Training model (this may take 30-60 minutes)...")
        model_id = self.trainer.train_model(dataset_id, training_budget_milli_node_hours=8000)
        results['model_id'] = model_id
        logger.info("Model training completed!")
        
        # Step 5: Evaluate
        logger.info("Step 5: Evaluating model...")
        evals = self.trainer.evaluate_model(model_id)
        results['evaluations'] = evals
        
        # Step 6: Deploy
        logger.info("Step 6: Deploying model...")
        endpoint_id = self.trainer.deploy_model(model_id)
        results['endpoint_id'] = endpoint_id
        
        return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-id", required=True, help="Google Cloud project ID")
    parser.add_argument("--bucket", required=True, help="GCS bucket for training data")
    parser.add_argument("--dataset-dir", default="political_dataset", help="Local dataset directory")
    
    args = parser.parse_args()
    
    # Run pipeline
    pipeline = PoliticalContentModelPipeline(
        project_id=args.project_id,
        bucket_name=args.bucket,
        dataset_dir=args.dataset_dir,
    )
    
    results = pipeline.run_full_pipeline()
    
    # Save results
    with open("training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("\n=== Training Pipeline Complete ===")
    print(json.dumps(results, indent=2))

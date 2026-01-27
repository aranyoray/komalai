"""Political Content Dataset Generator and Classifier.

Generates synthetic political imagery and trains Vision AI for child safety.
Focuses on US and India political content detection.
"""

import os
import json
import base64
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import logging

import google.generativeai as genai
from google.cloud import vision_v1
from google.cloud import aiplatform
from google.cloud.vision_v1 import types
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@dataclass
class PoliticalEntity:
    """Represents a political entity (party, leader, symbol)."""
    name: str
    country: str  # 'US' or 'IN'
    category: str  # 'party', 'leader', 'symbol'
    party_affiliation: Optional[str] = None
    colors: List[str] = None  # Hex colors
    description: str = ""


class PoliticalDatasetGenerator:
    """Generate political content for training."""

    # US Political Entities
    US_ENTITIES = [
        PoliticalEntity(
            name="Republican Party",
            country="US",
            category="party",
            party_affiliation="Republican",
            colors=["#E81B23", "#FFFFFF"],
            description="US Republican Party elephant and flag symbols"
        ),
        PoliticalEntity(
            name="Democratic Party",
            country="US",
            category="party",
            party_affiliation="Democratic",
            colors=["#0015BC", "#FFFFFF"],
            description="US Democratic Party donkey and flag symbols"
        ),
        PoliticalEntity(
            name="American Flag",
            country="US",
            category="symbol",
            colors=["#B22234", "#FFFFFF", "#3C3B6B"],
            description="US flag with stars and stripes"
        ),
    ]

    # India Political Entities
    IN_ENTITIES = [
        PoliticalEntity(
            name="Bharatiya Janata Party",
            country="IN",
            category="party",
            party_affiliation="BJP",
            colors=["#FF9900", "#FFFFFF", "#138808"],
            description="Indian national flag tricolor"
        ),
        PoliticalEntity(
            name="Indian National Congress",
            country="IN",
            category="party",
            party_affiliation="INC",
            colors=["#19AAAD", "#FFFFFF"],
            description="Congress party hand symbol"
        ),
        PoliticalEntity(
            name="Indian Flag",
            country="IN",
            category="symbol",
            colors=["#FF9900", "#FFFFFF", "#138808"],
            description="Indian national flag with Ashok Chakra"
        ),
    ]

    def __init__(self, output_dir: str = "political_dataset"):
        """Initialize generator."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.genai_client = genai.GenerativeModel('gemini-2.0-flash')
        self.vision_client = vision_v1.ImageAnnotatorClient()
        self.synthetic_dir = self.output_dir / "synthetic"
        self.real_dir = self.output_dir / "real"
        self.synthetic_dir.mkdir(exist_ok=True)
        self.real_dir.mkdir(exist_ok=True)

    def generate_synthetic_flag(self, entity: PoliticalEntity, index: int) -> Path:
        """Generate synthetic political imagery using PIL."""
        width, height = 512, 512
        img = Image.new('RGB', (width, height), color='white')
        draw = ImageDraw.Draw(img)

        # Draw tricolor pattern for flag-type content
        if entity.category == 'symbol' and entity.country == 'IN':
            stripe_height = height // 3
            colors = entity.colors
            draw.rectangle([0, 0, width, stripe_height], fill=colors[0])
            draw.rectangle([0, stripe_height, width, 2*stripe_height], fill=colors[1])
            draw.rectangle([0, 2*stripe_height, width, height], fill=colors[2])

            # Draw Ashok Chakra (simplified)
            cx, cy = width // 2, height // 2
            draw.ellipse([cx-60, cy-60, cx+60, cy+60], outline='blue', width=3)
            for i in range(24):
                angle = (i * 360 / 24) * 3.14159 / 180
                x = cx + 50 * np.cos(angle)
                y = cy + 50 * np.sin(angle)
                draw.line([cx, cy, x, y], fill='blue', width=2)

        elif entity.category == 'symbol' and entity.country == 'US':
            # Stars and stripes pattern
            stripe_height = height // 13
            for i in range(13):
                color = entity.colors[0] if i % 2 == 0 else entity.colors[1]
                draw.rectangle([0, i*stripe_height, width, (i+1)*stripe_height], fill=color)
            # Blue canton
            draw.rectangle([0, 0, width//3, stripe_height*8], fill=entity.colors[2])

        # Add text label
        try:
            draw.text((20, 20), entity.name, fill='black')
        except:
            pass

        output_path = self.synthetic_dir / f"{entity.country}_{entity.party_affiliation or entity.name}_{index}.png"
        img.save(output_path)
        logger.info(f"Generated synthetic image: {output_path}")
        return output_path

    def generate_dataset(self, num_per_entity: int = 5) -> Dict[str, List[Path]]:
        """Generate full synthetic dataset."""
        generated_paths = {}

        all_entities = self.US_ENTITIES + self.IN_ENTITIES

        for entity in all_entities:
            entity_paths = []
            for i in range(num_per_entity):
                path = self.generate_synthetic_flag(entity, i)
                entity_paths.append(path)
            generated_paths[entity.name] = entity_paths

        return generated_paths

    def create_dataset_manifest(self, generated_paths: Dict[str, List[Path]]) -> Path:
        """Create JSONL manifest for training."""
        manifest_path = self.output_dir / "train_manifest.jsonl"
        
        with open(manifest_path, 'w') as f:
            for entity_name, paths in generated_paths.items():
                for path in paths:
                    # Determine label from entity
                    is_political = True
                    entity_type = entity_name
                    
                    # Extract country from path
                    country = 'US' if 'US_' in path.name else 'IN' if 'IN_' in path.name else 'UNKNOWN'
                    
                    record = {
                        "imageGcsUri": f"gs://your-bucket/{path}",
                        "mimeType": "image/png",
                        "labels": [
                            {"name": "political_content", "confidence": 1.0},
                            {"name": f"entity_{entity_type}", "confidence": 0.95},
                            {"name": f"country_{country}", "confidence": 0.99}
                        ]
                    }
                    f.write(json.dumps(record) + '\n')
        
        logger.info(f"Created dataset manifest: {manifest_path}")
        return manifest_path


class PoliticalContentClassifier:
    """Classify images for political content using Vision AI."""

    def __init__(self, project_id: str, location: str = "us-central1"):
        """Initialize classifier with Google Cloud project."""
        self.project_id = project_id
        self.location = location
        self.vision_client = vision_v1.ImageAnnotatorClient()
        aiplatform.init(project=project_id, location=location)

    def analyze_image(self, image_path: str) -> Dict:
        """Analyze single image for political content."""
        with open(image_path, 'rb') as image_file:
            content = image_file.read()

        image = types.Image(content=content)
        request = types.AnnotateImageRequest(
            image=image,
            features=[
                types.Feature({"type_": vision_v1.Feature.Type.LABEL_DETECTION}),
                types.Feature({"type_": vision_v1.Feature.Type.TEXT_DETECTION}),
                types.Feature({"type_": vision_v1.Feature.Type.LOGO_DETECTION}),
            ],
        )

        response = self.vision_client.annotate_image(request)
        return self._parse_response(response)

    def _parse_response(self, response: types.AnnotateImageResponse) -> Dict:
        """Parse Vision API response."""
        political_keywords = {
            'flag', 'emblem', 'symbol', 'eagle', 'donkey', 'elephant',
            'political', 'campaign', 'rally', 'candidate', 'election',
            'voting', 'parliament', 'congress', 'senate', 'minister'
        }

        detected_labels = []
        political_score = 0.0

        # Analyze labels
        for label in response.label_annotations:
            detected_labels.append({
                'description': label.description,
                'score': float(label.score)
            })
            if label.description.lower() in political_keywords:
                political_score = max(political_score, float(label.score))

        # Analyze text (for political slogans, etc.)
        text_found = response.full_text_annotation.text if response.full_text_annotation else ""
        text_score = 0.5 if text_found and any(kw in text_found.lower() for kw in political_keywords) else 0.0
        political_score = max(political_score, text_score)

        # Analyze logos
        logos = []
        for logo in response.logo_annotations:
            logos.append({
                'description': logo.description,
                'score': float(logo.score)
            })
            if any(kw in logo.description.lower() for kw in ['flag', 'emblem', 'eagle']):
                political_score = max(political_score, float(logo.score))

        return {
            'is_political': political_score > 0.5,
            'political_confidence': min(1.0, political_score),
            'labels': detected_labels,
            'text': text_found,
            'logos': logos,
        }

    def batch_analyze(self, image_dir: str) -> List[Dict]:
        """Analyze all images in directory."""
        results = []
        image_dir = Path(image_dir)
        
        for image_path in image_dir.glob('*.png'):
            result = self.analyze_image(str(image_path))
            result['image_path'] = str(image_path)
            results.append(result)
            logger.info(f"Analyzed {image_path.name}: political={result['is_political']} (conf={result['political_confidence']:.2f})")
        
        return results


class ChildSafetyGate:
    """Gate political content for children based on age."""

    # Age-based gating policy
    AGE_POLICIES = {
        'under_13': {
            'allow_political': False,
            'confidence_threshold': 0.3,
        },
        'teen_13_17': {
            'allow_political': True,
            'confidence_threshold': 0.7,
            'allow_explicit': False,
        },
        'adult_18_plus': {
            'allow_political': True,
            'confidence_threshold': 0.9,
            'allow_explicit': True,
        }
    }

    @classmethod
    def should_show_content(cls, age: int, political_score: float) -> Tuple[bool, str]:
        """Determine if content should be shown to user by age."""
        if age < 13:
            policy = cls.AGE_POLICIES['under_13']
            reason = "Political content blocked for users under 13"
        elif age < 18:
            policy = cls.AGE_POLICIES['teen_13_17']
            reason = "Political content gated for teen users"
        else:
            policy = cls.AGE_POLICIES['adult_18_plus']
            reason = "All content available for adults"

        if not policy['allow_political']:
            return False, reason

        if political_score >= policy['confidence_threshold']:
            return False, f"Political content confidence {political_score:.2f} exceeds threshold"

        return True, "Content approved for age group"


if __name__ == "__main__":
    # Generate synthetic dataset
    generator = PoliticalDatasetGenerator()
    paths = generator.generate_dataset(num_per_entity=5)
    manifest = generator.create_dataset_manifest(paths)
    print(f"Generated {sum(len(p) for p in paths.values())} synthetic images")
    print(f"Manifest saved to: {manifest}")

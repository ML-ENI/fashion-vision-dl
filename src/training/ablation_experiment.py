"""Aumentos de train sobre la caché RGB64 y con el bucle compartido."""
import json

import numpy as np
from PIL import Image

from src.data.local_dataset import AUGMENTATION_PROFILES
from src.data.elvira_augmentation_09 import augment_image
from src.models.cnn import multiply_adds
from src.training.dense_experiment import load_context as load_dense_context, model_from_config
from src.training.elvira_phased_0809 import PhasedExperiment

CONFIG = 'config/ablation_v1.json'
RESULTS = 'results/metrics/09_ablation'
WEIGHTS = 'results/models/09_ablation'


class AugmentedTrainDataset:
    def __init__(self, images, labels, normalization, parameters, seed):
        self.images, self.labels = images, labels
        self.mean = np.asarray(normalization['mean'], dtype=np.float32)[:, None, None]
        self.std = np.asarray(normalization['std'], dtype=np.float32)[:, None, None]
        self.parameters = parameters
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index].transpose(1, 2, 0))
        image = augment_image(image, self.parameters, self.rng)
        rgb = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255
        return np.ascontiguousarray((rgb - self.mean) / self.std), self.labels[index]


class AugmentationExperiment(PhasedExperiment):
    def load_context(self, root):
        # El 09 hereda la arquitectura y las clases de Dense.
        context = load_dense_context(root)
        dense = context['config']
        study = json.loads((context['root'] / self.config_path).read_text(encoding='utf-8'))
        context['dense_config'] = dense
        variants = study['variants']
        for variant in variants:
            profile = variant['augmentation_profile']
            if profile and AUGMENTATION_PROFILES[profile] != variant['augmentation_parameters']:
                raise ValueError(f'El perfil {profile} no coincide con lo registrado en el diseño')
        context['config'] = {
            'architecture': dense['architecture'],
            'training': {**dense['training'], 'max_epochs': study['max_epochs'], 'augmentation': 'per_variant'},
            'bootstrap': dense['bootstrap'],
            'cost_feasibility': dense['cost_feasibility'],
            'phases': {study['phase']: {
                'variants': variants,
                'max_total_training_seconds': study['max_total_training_seconds'],
            }},
        }
        return context

    def training_dataset(self, context, tensors, labels, variant, seed):
        if variant['augmentation_profile'] is None:
            return super().training_dataset(context, tensors, labels, variant, seed)
        return AugmentedTrainDataset(
            context['raw_train'], labels, context['augmentation_normalization'],
            variant['augmentation_parameters'], seed,
        )


EXPERIMENT = AugmentationExperiment(
    CONFIG, RESULTS, WEIGHTS,
    [CONFIG, 'config/dense_baseline_v1.json', 'config/experimental_protocol_v1.json',
     'src/data/local_dataset.py', 'src/data/elvira_augmentation_09.py', 'src/models/dense.py', 'src/training/dense_experiment.py',
     'src/training/elvira_phased_0809.py', 'src/training/ablation_experiment.py'],
    lambda config, variant: model_from_config(config, variant['dropout']),
    lambda model, config: multiply_adds(model, config['architecture']['image_size']),
)

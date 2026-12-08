"""Configuración del 08 sobre el entrenamiento y almacenamiento comunes."""
from src.models.vision_transformer import MiniVisionTransformer, multiply_adds
from src.training.elvira_phased_0809 import PhasedExperiment

CONFIG = 'config/vision_transformer_v1.json'
VARIANT = 'mini_vit'
RESULTS = 'results/metrics/08_vision_transformer'
WEIGHTS = 'results/models/08_vision_transformer'


def model_from_config(config, variant):
    if variant['name'] != VARIANT:
        raise ValueError(f'Variante desconocida: {variant["name"]}')
    return MiniVisionTransformer(**config['architecture'])


EXPERIMENT = PhasedExperiment(
    CONFIG, RESULTS, WEIGHTS,
    [CONFIG, 'config/experimental_protocol_v1.json', 'config/dense_baseline_v1.json',
     'src/models/vision_transformer.py', 'src/training/vision_transformer_experiment.py',
     'src/training/elvira_phased_0809.py', 'src/training/dense_experiment.py'],
    model_from_config, lambda model, config: multiply_adds(model),
)

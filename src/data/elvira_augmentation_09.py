"""Función de aumentos de Elvira para 09; no modifica el lector de 02–06."""
from PIL import ImageEnhance, ImageOps

def augment_image(image, profile, rng):
    """Aplica reflejo, brillo y saturación en el orden del lector local."""
    if rng.random() < profile['horizontal_flip_probability']:
        image = ImageOps.mirror(image)
    brightness, colour = profile['brightness'], profile['colour']
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(1 - brightness, 1 + brightness))
    return ImageEnhance.Color(image).enhance(rng.uniform(1 - colour, 1 + colour))

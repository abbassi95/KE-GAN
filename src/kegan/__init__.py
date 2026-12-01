"""KE-GAN: knowledge-embedded generative adversarial network for guided-wave data generation.

Generates guided-wave measurements of a *damaged* CFRP plate from a GAN trained on *intact-state*
measurements, by adding knowledge about the damage (Pearson correlation or time of flight) to the
generator loss.

Modules: :mod:`kegan.geometry`, :mod:`kegan.data`, :mod:`kegan.physics`, :mod:`kegan.models`,
:mod:`kegan.legacy`, :mod:`kegan.evaluation`, :mod:`kegan.viz`.
"""
__version__ = "0.1.0"

# coding: utf-8
"""Simulate Chinese handwriting.

Originally created by Chenghui Li (Gsllchb); continued by shoal-rat.
Licensed under BSD 3-Clause.

A minimal example::

    from PIL import ImageFont
    from handright import Template, handwrite

    template = Template(font=ImageFont.truetype("path/to/font.ttf", 96))
    for page in handwrite("我能吞下玻璃而不伤身体。", template):
        page.show()

``handwrite`` is the core function; ``Template`` holds the page and writing
parameters. ``handright.write`` is a one-call helper that also picks paper,
style and a scan effect; ``python -m handright --help`` shows the CLI.
"""
from handright._core import handwrite
from handright._exceptions import (BackgroundTooLargeError, Error, LayoutError,
                                   MissingGlyphWarning)
from handright._template import Feature, Template
from handright.api import WriteResult, doctor, options, write, write_files

__version__ = "9.0.0.dev1"

__all__ = (
    "handwrite",
    "Template",
    "Feature",
    "write",
    "write_files",
    "options",
    "doctor",
    "WriteResult",
    "Error",
    "LayoutError",
    "BackgroundTooLargeError",
    "MissingGlyphWarning",
)

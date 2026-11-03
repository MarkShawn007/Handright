# coding: utf-8
class Error(Exception):
    pass


class LayoutError(Error):
    pass


class BackgroundTooLargeError(Error):
    """Kept for compatibility; backgrounds are no longer size-limited."""


class MissingGlyphWarning(UserWarning):
    """Some characters exist in none of the template's fonts."""

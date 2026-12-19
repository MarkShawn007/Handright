# coding: utf-8
from io import BytesIO
from typing import Callable, Hashable, Iterable, Sequence, Union

import PIL.Image

from handright.io import PathLike, _write_pdf, save_pdf
from handright._layout import layout
from handright._render import Renderer
from handright._rng import seed_entropy
from handright._template import Template


def handwrite(
        text: str,
        template: Union[Template, Sequence[Template]],
        seed: Hashable = None,
        mapper: Callable[[Callable, Iterable], Iterable] = map,
        export_pdf: bool = False,
        save_to_file: bool = False,
        file_path: PathLike = "output.pdf",
        *,
        effect=None,
) -> Union[Iterable[PIL.Image.Image], BytesIO, None]:
    """Handwrite ``text`` with the configurations in ``template`` and return
    an iterable of Pillow images, one per page.

    ``template`` is a Template or a sequence of Templates applied cyclically
    to the pages.

    ``seed`` makes the output reproducible across runs and processes.

    ``mapper`` renders the pages; pass e.g. ``multiprocessing.Pool().map`` to
    use several cores.

    With ``export_pdf=True`` return a rewound PDF BytesIO. Set
    ``save_to_file=True`` too to write it atomically to ``file_path``
    and return None. An empty PDF raises ValueError.

    ``effect`` is an optional :class:`handright.effects.Effect` (or the name
    of a preset such as ``"scan"``) that makes the page look printed,
    written on and scanned or photographed.

    Raises LayoutError if the settings make it impossible to lay out the
    text.
    """
    if isinstance(template, Template):
        templates = (template,)
    else:
        templates = tuple(template)
        if not templates:
            raise ValueError("at least one template is required")
        for t in templates:
            if not isinstance(t, Template):
                raise TypeError("templates must be Template instances, got "
                                "{!r}".format(type(t)))
    if isinstance(effect, str):
        from handright.effects import Effect
        effect = Effect(effect)
    entropy = seed_entropy(seed)
    resolved = tuple(t.resolve() for t in templates)
    drafts = layout(text, resolved, entropy)
    renderer = Renderer(resolved, entropy, effect)
    images = mapper(renderer, drafts)
    if not export_pdf:
        return images
    if save_to_file:
        save_pdf(images, file_path, dpi=None)
        return None
    stream = BytesIO()
    _write_pdf(images, stream, dpi=None)
    stream.seek(0)
    return stream

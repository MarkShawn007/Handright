# coding: utf-8
"""``handright gui``: a local web interface for writing handwriting pages.

Run ``handright gui`` (or ``python -m handright gui``); it serves a single
offline page on 127.0.0.1 at a free port and opens the browser. The same
server is a small JSON API for scripts and agents, see
:mod:`handright.gui.server`::

    from handright import gui
    gui.serve(port=8765, open_browser=False)   # blocks until Ctrl+C
"""
from handright.gui.server import (GuiServer, PageStore, main, make_server,
                                  serve)

__all__ = ("main", "serve", "make_server", "GuiServer", "PageStore")

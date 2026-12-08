"""English presentation adapters; no changes to model inputs or stored results.

Internal dataframe keys and experiment APIs retain their existing names.
Only rendered text, figure labels and console messages are translated.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

LABELS = json.loads(Path(__file__).with_name('english_labels.json').read_text(encoding='utf-8'))


def _pattern(key):
    start = r'(?<!\w)' if key[0].isalnum() else ''
    end = r'(?!\w)' if key[-1].isalnum() else ''
    return start + re.escape(key) + end


PATTERN = re.compile('|'.join(_pattern(key) for key in sorted(LABELS, key=len, reverse=True)))


def translate(value):
    """Translate display strings without parsing or changing numerical values."""
    if not isinstance(value, str):
        return value
    def replace(text):
        # A long phrase may contain a separately translated technical term.
        # Resolve the resulting phrase without revisiting embedded image data.
        for _ in range(3):
            updated = PATTERN.sub(lambda match: LABELS[match.group(0)], text)
            if updated == text:
                break
            text = updated
        return re.sub(r'(?<=\d) a (?=\d)', ' to ', text)
    if 'base64,' in value:
        parts = re.split(r'(data:image/[^;]+;base64,[A-Za-z0-9+/=\r\n]+)', value)
        return ''.join(part if part.startswith('data:image/') else
                       replace(part)
                       for part in parts)
    return replace(value)


def translate_figure(figure):
    """Translate existing Matplotlib text artists, without touching plotted data."""
    from matplotlib.text import Text
    for artist in figure.findobj(Text):
        artist.set_text(translate(artist.get_text()))
    return figure


def install():
    """Install presentation hooks for the current notebook kernel only."""
    from IPython import get_ipython
    from IPython.display import HTML, Markdown
    import pandas as pd
    from pandas.io.formats.style import Styler
    from matplotlib.text import Text

    if not getattr(Text.set_text, '_notebook_english', False):
        original_set_text = Text.set_text
        def set_text(self, text):
            return original_set_text(self, translate(text))
        set_text._notebook_english = True
        Text.set_text = set_text

    shell = get_ipython()
    if shell is None:
        return
    html = shell.display_formatter.formatters['text/html']
    from src.visualization.tables import report_table
    html.for_type(pd.DataFrame, lambda value: translate(report_table(value).to_html()))
    html.for_type(pd.Series, lambda value: translate(report_table(value).to_html()))
    html.for_type(Styler, lambda value: translate(value.to_html()))
    html.for_type(HTML, lambda value: translate(value.data))
    shell.display_formatter.formatters['text/markdown'].for_type(
        Markdown, lambda value: translate(value.data))

    # Keep the original stream's behaviour and capabilities. Model code and
    # dataframes are not edited to localize their diagnostic messages.
    import sys
    if not getattr(sys.stdout, '_notebook_english', False):
        class EnglishStream:
            _notebook_english = True
            def __init__(self, stream):
                self.stream = stream
            def write(self, text):
                self.stream.write(translate(text))
                return len(text)
            def flush(self):
                return self.stream.flush()
            def __getattr__(self, name):
                return getattr(self.stream, name)
        sys.stdout = EnglishStream(sys.stdout)

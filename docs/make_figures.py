"""Rebuild the README figures in both looks: python docs/make_figures.py

Runs the two examples with the day and the night theme in a temporary folder
and joins their figures into docs/*.png (day) and docs/*-night.png (night).
GitHub shows the night set to visitors who use dark mode. Needs Pillow; the
figures use Inter and JetBrains Mono when they are installed.
"""
import shutil
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / 'docs'
sys.path.insert(0, str(ROOT))
from wellfield.cli import run, THEMES  # noqa: E402


def row(paths, out, height=None, gap=24, bg='#ffffff'):
    ims = [Image.open(p).convert('RGB') for p in paths]
    h = height or max(im.height for im in ims)
    ims = [im.resize((round(im.width * h / im.height), h), Image.LANCZOS) for im in ims]
    canvas = Image.new('RGB', (sum(im.width for im in ims) + gap * (len(ims) - 1), h), bg)
    x = 0
    for im in ims:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    canvas.save(out, optimize=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for case in ('brine_case', 'river_case'):
            shutil.copytree(ROOT / 'examples' / case, tmp / case)
        for theme in ('day', 'night'):
            bg = THEMES[theme]['fig']
            end = '' if theme == 'day' else '-night'
            for cfg in ('plan', 'option_b'):
                run(str(tmp / 'brine_case' / f'{cfg}.toml'), theme)
            run(str(tmp / 'river_case' / 'plan.toml'), theme)
            b, r = tmp / 'brine_case', tmp / 'river_case' / 'out_plan'
            row([b / 'out_plan' / 'flow_map.png', b / 'out_option_b' / 'flow_map.png'], DOCS / f'example_maps{end}.png', 900, bg=bg)
            row([b / 'out_plan' / f for f in ('pumping_test.png', 'breakthrough.png', 'siting.png')],
                DOCS / f'example_outputs{end}.png', bg=bg)
            shutil.copy(r / 'flow_map.png', DOCS / f'river_map{end}.png')
            row([r / 'pumping_test.png', r / 'breakthrough.png'], DOCS / f'river_outputs{end}.png', bg=bg)
    print('figures written to', DOCS)


if __name__ == '__main__':
    main()

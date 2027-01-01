"""Tabletop goals beyond drawers: put, stack, slide and press, with several described things.

``scene`` draws a scene and builds its simulated world; ``loop`` plays one goal with a step
chooser (teacher, rules or Mushin over HTTP) and scores it; ``data`` writes training records;
``evaluate`` runs the dev suite.
"""

try:  # uzumaki from an installed copy, else the checkout scripts/fetch_uzumaki.sh makes (pods)
    import uzumaki_skills  # noqa: F401
except ImportError:
    from mushin.data.bodies import use_uzumaki

    use_uzumaki()

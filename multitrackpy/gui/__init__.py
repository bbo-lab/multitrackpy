"""Desktop program to check a tracking result against the videos (see docs/gui_plan.md).

Install with `pip install bbo-multitrackpy[gui]`, start with `multitrackpy-gui [RESULT]` or
`python -m multitrackpy.gui [RESULT]`.

Nothing outside this package imports Qt, VTK or this package. What is computed for display lives in the core
(scene.py: geometry of what is shown; markedobjects.py, transformations.py), so that it is tested without a display.
"""

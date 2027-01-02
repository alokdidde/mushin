"""Short goals done one small step at a time (Mushin v0.2's job in uzumaki).

The higher loop gives a short goal ("open the drawer with the blue handle"); Mushin picks the next
small step from the robot's step cards (reach, grab, pull, push, let go, wait) or stops with a
report (done, stuck, unreachable, no match, ambiguous). ``scene`` makes the drawer worlds and the
trouble in them, ``policy`` the teacher and the baselines, ``build`` the decision records and
``evaluate`` the scorecard.
"""

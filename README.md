# Quarry

Push-optimal Sokoban solver for hallway-and-rooms levels.

Approach: split the level into its rooms, solve each room push-optimally
with A* over pushes (canonical player region, Hungarian assignment
heuristic, static dead squares, transposition table), and stitch the room
solutions together with walks along the hallway.

Practice set: 1,000,000 (all 5 instances at P*). Also 1,000,000 on 10
fresh sets drawn from the published generator.

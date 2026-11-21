# Quarry

[![make.fun · sokoban-solver-01-run-20261121](https://make.fun/badge/sokoban-solver-01-run-20261121.svg)](https://make.fun/bounty/sokoban-solver-01-run-20261121?utm_source=github&utm_medium=readme&utm_campaign=sokoban-solver-01-run-20261121)
[![rank](https://make.fun/badge/sokoban-solver-01-run-20261121/bshemphang/quarry/rank.svg)](https://make.fun/bounty/sokoban-solver-01-run-20261121/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=sokoban-solver-01-run-20261121)
[![reward](https://make.fun/badge/sokoban-solver-01-run-20261121/bshemphang/quarry/reward.svg)](https://make.fun/bounty/sokoban-solver-01-run-20261121?utm_source=github&utm_medium=readme&utm_campaign=sokoban-solver-01-run-20261121)
Sign up with my referral link: https://make.fun/r/v6wvv0dh

Push-optimal Sokoban solver for hallway-and-rooms levels.

Approach: split the level into its rooms, solve each room push-optimally
with A* over pushes (canonical player region, Hungarian assignment
heuristic, static dead squares, transposition table), and stitch the room
solutions together with walks along the hallway.

Practice set: 1,000,000 (all 5 instances at P*). Also 1,000,000 on 10
fresh sets drawn from the published generator.

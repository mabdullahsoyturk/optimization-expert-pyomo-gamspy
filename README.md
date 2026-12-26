# Optimization Expert model library in GAMSPy

GAMSPy translations of the [Optimization Expert](https://github.com/OptimizationExpert/Pyomo) model library, a collection of notebooks
and scripts written for Pyomo and OR-Tools CP-SAT: routing, scheduling, supply chains, assignment, graphs, machine learning, geometry,
modelling techniques, logic and board puzzles, LinkedIn puzzles and IBM Ponder This challenges.

Translated from `OptimizationExpert/Pyomo` at commit `34372abd0f3ae6f2d8f27f47073abe544ca9abcf`.
This is an independent adaptation, not affiliated with the authors of the library.

## Usage

```sh
uv sync
uv run gamspy install solver ipopt --use-uv
uv run python models/routing/cvrp.py   # run one model
uv run pytest -n 4                     # compare every model with its reference value
```

The models use solvers that come with GAMSPy, and IPOPT, which the second command installs. Some of them exceed the demo limits and need a full or academic GAMSPy license.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares them with `oracle/expected_a.json` and
`oracle/expected_b.json`. The kinds of reference values are

- executed: the original model was run, with Pyomo and HiGHS or Ipopt, or with CP-SAT;
- published: printed in the original notebook;
- derived: computed without GAMSPy by a separate program.

The scripts in `oracle/` record the values from a checkout of the original repository. Remarks on single models are in the `note`
fields. Where a problem has several optimal solutions, only the objective is compared. Constraints of CP-SAT such as all-different,
circuit and no-overlap are written as mixed-integer constraints.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [assignment/christmas_gifts](models/assignment/christmas_gifts.py) | One gift per person with the largest total happiness within a budget (Gift-Christmas.ipynb). | `Gift-Christmas.ipynb` | executed |
| [assignment/pairing](models/assignment/pairing.py) | Assigning tasks to workers, with pairs of tasks for two different workers (Pairing CP.ipynb). | `Pairing CP.ipynb` | executed |
| [assignment/secret_santa](models/assignment/secret_santa.py) | Secret Santa as a round trip through all persons (Secret_Santa_Circuit_Advanced_CP.ipynb). | `Secret_Santa_Circuit_Advanced_CP.ipynb` | executed |
| [assignment/social_golfer](models/assignment/social_golfer.py) | Social golfer problem with 15 golfers, five flights and seven days (Social golfer.ipynb). | `Social golfer.ipynb` | published |
| [assignment/stable_marriage](models/assignment/stable_marriage.py) | Stable matching with the largest total satisfaction (stable_marriage_CP.ipynb). | `stable_marriage_CP.ipynb` | executed |
| [assignment/student_professor](models/assignment/student_professor.py) | Assigning students to professors with three objectives (StudenttoProf.ipynb). | `StudenttoProf.ipynb` | executed |
| [chess_and_board_puzzles/board_puzzle](models/chess_and_board_puzzles/board_puzzle.py) | Fill a tic-tac-toe board of any size so that as few lines as possible have one colour (board-git.ipynb). | `board-git.ipynb` | executed |
| [chess_and_board_puzzles/fill_chess](models/chess_and_board_puzzles/fill_chess.py) | Fill a board with large numbers, each number needing all smaller ones next to it (fill_chess-Github.ipynb). | `fill_chess-Github.ipynb` | executed |
| [chess_and_board_puzzles/half_chess_board](models/chess_and_board_puzzles/half_chess_board.py) | Split a chess board into two connected halves, the black one mostly in the upper part (half_chess_board.ipynb). | `half_chess_board.ipynb` | executed |
| [chess_and_board_puzzles/knights_tour](models/chess_and_board_puzzles/knights_tour.py) | Longest closed knight's tour whose moves do not cross (Knight tour MILP.ipynb). | `Knight tour MILP.ipynb` | executed |
| [chess_and_board_puzzles/n_queens](models/chess_and_board_puzzles/n_queens.py) | Queens on a chess board: peaceful, with limited attacks, and dominating (N-Queen.ipynb). | `N-Queen.ipynb` | executed |
| [chess_and_board_puzzles/one_knight_stands](models/chess_and_board_puzzles/one_knight_stands.py) | Longest walk of a knight on a board with banned cells (One_Knight_Stansd_.ipynb). | `One_Knight_Stansd_.ipynb` | executed |
| [chess_and_board_puzzles/snake_chess_board](models/chess_and_board_puzzles/snake_chess_board.py) | Cells from which a path can visit the whole board but one blocked cell (snake_chess_board.ipynb). | `snake_chess_board.ipynb` | executed |
| [chess_and_board_puzzles/vertex_rectangle](models/chess_and_board_puzzles/vertex_rectangle.py) | Colour a grid so that no rectangle has four corners of one colour (vertex_rectangle.ipynb). | `vertex_rectangle.ipynb` | executed |
| [geometry_and_packing/biggest_circle](models/geometry_and_packing/biggest_circle.py) | Largest circle around the centre with equally many blue and green points (blue-green-points-biggest_circle.ipynb). | `blue-green-points-biggest_circle.ipynb` | executed |
| [geometry_and_packing/largest_box](models/geometry_and_packing/largest_box.py) | Box of at most 150 x 150 with the largest sum of point values (Largest_box_CP.ipynb). | `Largest_box_CP.ipynb` | executed |
| [geometry_and_packing/max_distance](models/geometry_and_packing/max_distance.py) | Longest path between two nodes of a layered graph (MaxDistance-Github-V2.ipynb). | `MaxDistance-Github-V2.ipynb` | published |
| [geometry_and_packing/max_points](models/geometry_and_packing/max_points.py) | Most points of a random cloud that keep a minimum distance (maxpoints-V2.ipynb). | `maxpoints-V2.ipynb` | executed |
| [geometry_and_packing/no_overlap_2d](models/geometry_and_packing/no_overlap_2d.py) | Place ten rectangles in a 20 x 10 box without overlap (2d_no_overlap.ipynb). | `2d_no_overlap.ipynb` | executed |
| [geometry_and_packing/shape_placement](models/geometry_and_packing/shape_placement.py) | Cover a board with eight shapes so that equal shapes do not touch (shape_placement.ipynb). | `shape_placement.ipynb` | executed |
| [graphs/critical_nodes](models/graphs/critical_nodes.py) | Critical node detection: remove five nodes so that few links of a network stay connected (CND-github.ipynb). | `CND-github.ipynb` | executed |
| [graphs/earthquake](models/graphs/earthquake.py) | Locating ten rescue teams in a road network after an earthquake (earthquake.ipynb). | `earthquake.ipynb` | executed |
| [graphs/edge_coloring](models/graphs/edge_coloring.py) | Coloring the edges of a graph with few colors (Edgecoloring.ipynb). | `Edgecoloring.ipynb` | executed |
| [graphs/graph_island](models/graphs/graph_island.py) | Supplying the nodes of a tree at least cost before and after links are cut (Graph-Island.ipynb). | `Graph-Island.ipynb` | executed |
| [graphs/max_distance](models/graphs/max_distance.py) | Coloring a graph with the most different colors on neighbouring nodes (max distance.ipynb). | `max distance.ipynb` | derived |
| [graphs/max_independent_set](models/graphs/max_independent_set.py) | All maximum independent sets of the Pappus graph (April Fools day max independent set.ipynb). | `April Fools day max independent set.ipynb` | executed |
| [graphs/pcb](models/graphs/pcb.py) | Connecting 16 pairs of terminals on a circuit board without crossings (PCB.py). | `PCB.py` | executed |
| [graphs/total_coloring](models/graphs/total_coloring.py) | Coloring the nodes and edges of a graph with few colors (Totalcoloring.ipynb). | `Totalcoloring.ipynb` | published |
| [graphs/vertex_coloring](models/graphs/vertex_coloring.py) | Coloring the nodes of a graph with few colors (vertexcoloring.ipynb). | `vertexcoloring.ipynb` | executed |
| [graphs/wavelength_assignment](models/graphs/wavelength_assignment.py) | Routing and wavelength assignment in an optical network (Routin_Wavelength_Assignment_CP.ipynb). | `Routin_Wavelength_Assignment_CP.ipynb` | executed |
| [ibm_ponder_this/alldifferent_january_2024](models/ibm_ponder_this/alldifferent_january_2024.py) | IBM Ponder This, January 2024: equation grid (callback_CP_IBM_Ponder_this_Challenge_Jan_2024.ipynb). | `callback_CP_IBM_Ponder_this_Challenge_Jan_2024.ipynb` | executed |
| [ibm_ponder_this/composite_sequence_march_2024](models/ibm_ponder_this/composite_sequence_march_2024.py) | IBM Ponder This, March 2024: smallest sequence of composite numbers (Prime_IBM_sequence_March2024.ipynb). | `Prime_IBM_sequence_March2024.ipynb` | published |
| [ibm_ponder_this/max_army](models/ibm_ponder_this/max_army.py) | Most valuable army of chess pieces that do not attack each other (IBM_max_Army.ipynb). | `IBM_max_Army.ipynb` | executed |
| [linkedin_puzzles/patches](models/linkedin_puzzles/patches.py) | LinkedIn Patches: cut a board into rectangles of given size or shape (patches_puzzle_CP_final.py). | `patches_puzzle_CP_final.py` | executed |
| [linkedin_puzzles/queens](models/linkedin_puzzles/queens.py) | LinkedIn Queens: one queen per row, column and region, none touching (Linkedin_CP_Puzzle.ipynb). | `Linkedin_CP_Puzzle.ipynb` | executed |
| [linkedin_puzzles/queens_multi_color](models/linkedin_puzzles/queens_multi_color.py) | Make a Queens board of connected regions (Queen_Linkedin_of_multi_color_chess_board_CP.ipynb). | `Queen_Linkedin_of_multi_color_chess_board_CP.ipynb` | executed |
| [linkedin_puzzles/tango](models/linkedin_puzzles/tango.py) | LinkedIn Tango: suns (1) and moons (0) on a 6 x 6 board (TANGO_of_Linkedin_CP_Puzzle.ipynb). | `TANGO_of_Linkedin_CP_Puzzle.ipynb` | executed |
| [linkedin_puzzles/zip](models/linkedin_puzzles/zip.py) | LinkedIn Zip: visit all cells of a grid, eight of them in a given order (ZIP_LInkedin_CP.ipynb). | `ZIP_LInkedin_CP.ipynb` | executed |
| [logic_puzzles/a_puzzle_a_day](models/logic_puzzles/a_puzzle_a_day.py) | A puzzle a day: eight pieces cover all of a calendar board but one date (A_Puzzle_A_Day_git.ipynb). | `A_Puzzle_A_Day_git.ipynb` | derived |
| [logic_puzzles/bonairo](models/logic_puzzles/bonairo.py) | Binairo: fill a grid with 0 and 1, balanced, no three alike in a row, all lines distinct (Bonairo puzzle .ipynb). | `Bonairo puzzle .ipynb` | executed |
| [logic_puzzles/calculator_cp](models/logic_puzzles/calculator_cp.py) | Fewest key presses on a calculator with the buttons +1 and x10 (calculator_cp.py). | `calculator_cp.py` | executed |
| [logic_puzzles/clock_cp](models/logic_puzzles/clock_cp.py) | Connected hours of a clock whose numbers add up to 39 (Clock_CP.ipynb). | `Clock_CP.ipynb` | executed |
| [logic_puzzles/domino](models/logic_puzzles/domino.py) | Place dominoes on a 45 x 45 grid with given line sums, as many horizontal ones as possible (domino.ipynb). | `domino.ipynb` | executed |
| [logic_puzzles/easter_photo](models/logic_puzzles/easter_photo.py) | Line up nine eggs so that many wishes to stand next to a friend are met (Easter Photo.ipynb). | `Easter Photo.ipynb` | executed |
| [logic_puzzles/empty_bucket](models/logic_puzzles/empty_bucket.py) | Empty one of three buckets by doubling the contents of another (Empty-Bucket-Github.ipynb). | `Empty-Bucket-Github.ipynb` | executed |
| [logic_puzzles/game_master_mind](models/logic_puzzles/game_master_mind.py) | Number Mind (Project Euler 185): find a number from the count of correct digits (game_Master_Mind_CP_Pyomo.ipynb). | `game_Master_Mind_CP_Pyomo.ipynb` | executed |
| [logic_puzzles/hashi](models/logic_puzzles/hashi.py) | Hashi: connect islands by one or two bridges per line without crossings (HAshi puzzle-git.ipynb). | `HAshi puzzle-git.ipynb` | executed |
| [logic_puzzles/hidato](models/logic_puzzles/hidato.py) | Hidato: number the cells of a grid along a king's walk through given numbers (Hidato-git.ipynb). | `Hidato-git.ipynb` | executed |
| [logic_puzzles/hitori_cp](models/logic_puzzles/hitori_cp.py) | Hitori: shade cells so that no number repeats among the unshaded cells of a line (Hitori_CP.ipynb). | `Hitori_CP.ipynb` | executed |
| [logic_puzzles/lcs](models/logic_puzzles/lcs.py) | Longest common subsequence of two strings (LCS-git.ipynb). | `LCS-git.ipynb` | executed |
| [logic_puzzles/magic_square](models/logic_puzzles/magic_square.py) | All magic squares of order 3 (MagicSquare.ipynb). | `MagicSquare.ipynb` | executed |
| [logic_puzzles/max_path_sum](models/logic_puzzles/max_path_sum.py) | Maximum path sum through a triangle, Project Euler 18 (maxpasssum.py). | `maxpasssum_visual_multi.py` | executed |
| [logic_puzzles/maze](models/logic_puzzles/maze.py) | Shortest path and longest path through a random maze (maze.ipynb). | `maze.ipynb` | executed |
| [logic_puzzles/mean_square](models/logic_puzzles/mean_square.py) | Minimize a sum of squares of integers (MeanSquare.ipynb). | `MeanSquare.ipynb` | executed |
| [logic_puzzles/numberlink](models/logic_puzzles/numberlink.py) | Numberlink: join equal letters by paths that do not share cells (Numberlink-V3-Git.ipynb). | `Numberlink-V3-Git.ipynb` | executed |
| [logic_puzzles/one_euro_coin](models/logic_puzzles/one_euro_coin.py) | All ways to pay one euro with coins, enumerated with a solution pool (1EuroCoin.ipynb). | `1EuroCoin.ipynb` | executed |
| [logic_puzzles/pennies](models/logic_puzzles/pennies.py) | Pack 16 pennies into a quarter disk with the largest sum of x coordinates (Pennies.py). | `Pennies.py` | executed |
| [logic_puzzles/pizza](models/logic_puzzles/pizza.py) | One pizza: choose the ingredients that please most customers (Pizza.ipynb). | `Pizza.ipynb` | executed |
| [logic_puzzles/project_family](models/logic_puzzles/project_family.py) | Ages of the children in two families, all solutions (Project_Family_Advanced_CP.ipynb). | `Project_Family_Advanced_CP.ipynb` | executed |
| [logic_puzzles/rogo](models/logic_puzzles/rogo.py) | ROGO: a loop of given length through the cells with the largest sum (ROGO_of_AddCircuit_Advanced_CP.ipynb). | `ROGO_of_AddCircuit_Advanced_CP.ipynb` | executed |
| [logic_puzzles/shikaku](models/logic_puzzles/shikaku.py) | Shikaku: split a grid into areas of given size, one clue per area (Shikaku-puzzle-github.ipynb). | `Shikaku-puzzle-github.ipynb` | executed |
| [logic_puzzles/slitherlink_puzzle](models/logic_puzzles/slitherlink_puzzle.py) | Slitherlink: one loop along grid lines, clues count its edges around a cell (slitherlink_puzzle.py). | `slitherlink_puzzle.py` | executed |
| [logic_puzzles/slitherlink_puzzle_drone](models/logic_puzzles/slitherlink_puzzle_drone.py) | Slitherlink flown by two drones that follow the edges around the clues (slitherlink_puzzle_Drone.py). | `slitherlink_puzzle_Drone.py` | executed |
| [logic_puzzles/slitherlink_puzzle_drone_v2](models/logic_puzzles/slitherlink_puzzle_drone_v2.py) | Slitherlink flown by five drones that visit the corners of the clues (slitherlink_puzzle_Drone-V2.py). | `slitherlink_puzzle_Drone-V2.py` | executed |
| [logic_puzzles/snake_cp](models/logic_puzzles/snake_cp.py) | Longest snake that enters a room of two chambers and does not touch itself (Snake_CP.ipynb). | `Snake_CP.ipynb` | executed |
| [logic_puzzles/snake_egg](models/logic_puzzles/snake_egg.py) | Snake egg: a path between two cells whose left-over cells form groups of 1, 2, ... cells (snake_egg.py). | `snake_egg.py` | executed |
| [logic_puzzles/snake_egg_modular](models/logic_puzzles/snake_egg_modular.py) | Snake egg puzzles for several pairs of end cells (snake_egg_modular.py). | `snake_egg_modular.py` | executed |
| [logic_puzzles/suguru_cp](models/logic_puzzles/suguru_cp.py) | Suguru (tectonic): fill each block with 1..size, no equal numbers touch (Suguru_CP.ipynb). | `Suguru_CP.ipynb` | executed |
| [logic_puzzles/tiling](models/logic_puzzles/tiling.py) | Cover a grid of numbers with the ten dominoes 0-0 to 3-3, each used once (Tiling.py). | `Tiling.py` | executed |
| [logic_puzzles/tower_puzzle](models/logic_puzzles/tower_puzzle.py) | Tower (skyscraper) puzzle of size 4 (tower_puzzle.py). | `tower_puzzle.py` | executed |
| [logic_puzzles/tower_puzzle_allsolutions](models/logic_puzzles/tower_puzzle_allsolutions.py) | All solutions of tower (skyscraper) puzzles (tower_puzzle_allsolutions.py). | `tower_puzzle_allsolutions.py` | executed |
| [logic_puzzles/zebra_cp](models/logic_puzzles/zebra_cp.py) | Zebra puzzle with one binary per house and attribute (zebra_CP.py). | `zebra_CP.py` | executed |
| [logic_puzzles/zebra_cp_v2](models/logic_puzzles/zebra_cp_v2.py) | Zebra puzzle with integer house numbers and all-different constraints (zebra_CP_v2.py). | `zebra_CP_v2.py` | executed |
| [machine_learning/clustering](models/machine_learning/clustering.py) | K-means and K-medoids clustering as optimization models (Clustering_Kmean_class.ipynb). | `Clustering_Kmean_class.ipynb` | derived |
| [machine_learning/kmeans](models/machine_learning/kmeans.py) | Two clusters with free centres and with data points as centres (Kmeans_Class.ipynb). | `Kmeans_Class.ipynb` | executed |
| [machine_learning/multi_curve_regression](models/machine_learning/multi_curve_regression.py) | Fitting three parabolas to random points, each point to one of them (regression-multiline-V4.ipynb). | `regression-multiline-V4.ipynb` | executed |
| [machine_learning/projectile](models/machine_learning/projectile.py) | Projectiles that are launched at different times and arrive together at given points (projectile- GitHub-V2.ipynb). | `projectile- GitHub-V2.ipynb` | executed |
| [machine_learning/svm_kernel_dual](models/machine_learning/svm_kernel_dual.py) | Dual support vector machine with a polynomial kernel (Class_kernel_Dual_of_SVM_hard_constraint.ipynb). | `Class_kernel_Dual_of_SVM_hard_constraint.ipynb` | executed |
| [machine_learning/svm_kernel_necessity](models/machine_learning/svm_kernel_necessity.py) | Support vector machine with derived features for circular data (EX_final_SVM_Primal_Class_Kernel_Necessity_.ipynb). | `EX_final_SVM_Primal_Class_Kernel_Necessity_.ipynb` | executed |
| [machine_learning/svm_primal_dual](models/machine_learning/svm_primal_dual.py) | Support vector machine in primal and dual form (EXample_SVM_Primal_Dual_Classification_.ipynb). | `EXample_SVM_Primal_Dual_Classification_.ipynb, EXample_SVM_Primal_Dual_Classification_Corn_.ipynb` | executed |
| [routing/boat_tour](models/routing/boat_tour.py) | Buying boats for a tour operator, a small integer program (BoatTour.ipynb). | `BoatTour.ipynb` | executed |
| [routing/covering_vrp](models/routing/covering_vrp.py) | Tourist tours: TSP, vehicle routing and covering tours (CCVRP_CP.ipynb, TTP_CP.ipynb). | `CCVRP_CP.ipynb, TTP_CP.ipynb` | executed |
| [routing/cvrp](models/routing/cvrp.py) | Capacitated vehicle routing with a heterogeneous fleet (CVRP_CP.ipynb, CP_VRP.ipynb). | `CVRP_CP.ipynb, CP_VRP.ipynb` | executed |
| [routing/cvrp_distance_limits](models/routing/cvrp_distance_limits.py) | Vehicle routing with a distance limit per vehicle, four objectives (Comparison_Distance_Exceed_of_CVRP_CP.ipynb). | `Comparison_Distance_Exceed_of_CVRP_CP.ipynb` | executed |
| [routing/cvrp_routing_library](models/routing/cvrp_routing_library.py) | Capacitated vehicle routing with four equal vehicles (CVRP_log.ipynb). | `CVRP_log.ipynb` | executed |
| [routing/cvrptw](models/routing/cvrptw.py) | Vehicle routing with two alternative time windows per customer (CVRPTW_CP.ipynb). | `CVRPTW_CP.ipynb` | executed |
| [routing/large_tsp](models/routing/large_tsp.py) | Decomposition heuristic for a travelling salesman problem with 2000 nodes (Large_TSP_CP.ipynb). | `Large_TSP_CP.ipynb` | executed |
| [routing/metro_stations](models/routing/metro_stations.py) | Shortest walk through all stations of a metro network (Metro map -V3-github.ipynb). | `Metro map -V3-github.ipynb` | executed |
| [routing/storage_routing](models/routing/storage_routing.py) | Picking orders in a warehouse (storage_routing.ipynb). | `storage_routing.ipynb` | executed |
| [routing/time_dependent_vrp](models/routing/time_dependent_vrp.py) | Time-dependent vehicle routing with ready times and due dates (TDCPVRP_V2.ipynb). | `TDCPVRP_V2.ipynb` | executed |
| [routing/tsp_circuit](models/routing/tsp_circuit.py) | Travelling salesman tours that leave out one given node (AddCircuit_Advanced_CP.ipynb). | `AddCircuit_Advanced_CP.ipynb` | executed |
| [routing/tsp_precedence](models/routing/tsp_precedence.py) | Travelling salesman tour with precedence constraints (precedence_AddCircuit_Advanced_CP.ipynb). | `precedence_AddCircuit_Advanced_CP.ipynb` | executed |
| [routing/waiting_paths](models/routing/waiting_paths.py) | Shortest paths through all sources to two destinations, with waiting times | `routing_shortest_path_waiting_CP_V3.ipynb` | executed |
| [routing/wiring](models/routing/wiring.py) | Wiring three pairs of terminals on a board (VRP_Circuit_CP_Wiring.ipynb, VRP_Circuit_CP_Wiring_nocross.ipynb). | `VRP_Circuit_CP_Wiring.ipynb, VRP_Circuit_CP_Wiring_nocross.ipynb` | executed |
| [scheduling/airline_two_stage](models/scheduling/airline_two_stage.py) | Two-stage planning of the seat classes of an aircraft (Airliner-twostage.ipynb). | `Airliner-twostage.ipynb` | executed |
| [scheduling/hospital_staff](models/scheduling/hospital_staff.py) | Hospital roster with balanced preference scores (Hospital_CP.ipynb). | `Hospital_CP.ipynb` | executed |
| [scheduling/job_shop_idle_time](models/scheduling/job_shop_idle_time.py) | Permutation flow shop with makespan and machine idle time (JobShop_CP_ORTools_Idle_time.ipynb). | `JobShop_CP_ORTools_Idle_time.ipynb` | executed |
| [scheduling/maintenance_job_shop](models/scheduling/maintenance_job_shop.py) | Job shop with flexible preventive maintenance (maintenance_CP.py, data_maintenance_CP.py). | `maintenance_CP.py, data_maintenance_CP.py` | executed |
| [scheduling/movie_shooting](models/scheduling/movie_shooting.py) | Assigning movie scenes to shooting days, nine variants (Movie_shooting.ipynb). | `Movie_shooting.ipynb` | executed |
| [scheduling/multi_mode_rcpsp](models/scheduling/multi_mode_rcpsp.py) | Multi-mode resource-constrained project scheduling (mrcpsp.ipynb). | `mrcpsp.ipynb` | executed |
| [scheduling/nurse_automaton](models/scheduling/nurse_automaton.py) | Nurse roster given by a finite automaton (automation.py). | `automation.py` | executed |
| [scheduling/project_schedule](models/scheduling/project_schedule.py) | Scheduling projects as early as possible, weighted with their load (Project-Class-module-github.ipynb). | `Project-Class-module-github.ipynb` | executed |
| [scheduling/project_schedule_moo](models/scheduling/project_schedule_moo.py) | Pareto front between the largest load and the weighted time of a project schedule (Project-Class-module-github- | `Project-Class-module-github-MOO.ipynb` | executed |
| [scheduling/rcpsp](models/scheduling/rcpsp.py) | Resource-constrained project scheduling (RCPSP_Cummulative_CP.ipynb). | `RCPSP_Cummulative_CP.ipynb` | executed |
| [scheduling/shift_scheduling](models/scheduling/shift_scheduling.py) | Shift scheduling with soft constraints (shift_scheduling_CP.ipynb, after the OR-Tools sample | `shift_scheduling_CP.ipynb` | published |
| [scheduling/team_meeting](models/scheduling/team_meeting.py) | Assigning team meetings to time slots with few double bookings (TeamMeeting.ipynb). | `TeamMeeting.ipynb` | executed |
| [supply_chain/bilevel](models/supply_chain/bilevel.py) | Bilevel problem solved with the KKT conditions of the lower level (bilevel-github-single-bilevel-multi-EX2.ipynb). | `bilevel-github-single-bilevel-multi-EX2.ipynb` | executed |
| [supply_chain/covering_tour](models/supply_chain/covering_tour.py) | Shortest tour that passes every point within a given distance (CSP-git-V1.ipynb). | `CSP-git-V1.ipynb` | executed |
| [supply_chain/farmer](models/supply_chain/farmer.py) | Dividing a field into rectangles of given areas (Farmer_CP_V1.ipynb). | `Farmer_CP_V1.ipynb` | executed |
| [supply_chain/gerrymandering](models/supply_chain/gerrymandering.py) | Dividing a 5 x 10 grid into five connected regions so that the minority wins three of them | `Final_Gerrymandering_CP.ipynb` | executed |
| [supply_chain/yield_selection](models/supply_chain/yield_selection.py) | Selecting items of similar value (yield.ipynb). | `yield.ipynb` | executed |
| [techniques/multiple_instances](models/techniques/multiple_instances.py) | Two variants of a model, one of them with a fixed variable (multiple_instances.py). | `multiple_instances.py` | executed |
| [techniques/mutable_parameter](models/techniques/mutable_parameter.py) | Change a parameter and solve again (mutable prarameter.ipynb). | `mutable prarameter.ipynb` | executed |
| [techniques/neos_pyomo](models/techniques/neos_pyomo.py) | Small knapsack that upstream sends to the NEOS server (NEOS Pyomo.ipynb). | `NEOS Pyomo.ipynb` | executed |
| [techniques/pyomo_dae](models/techniques/pyomo_dae.py) | Heat conduction in a slab, a cylinder and a sphere by finite differences (Pyomo_dae.ipynb). | `Pyomo_dae.ipynb` | executed |
| [techniques/pyomo_example](models/techniques/pyomo_example.py) | Solve a model again after its objective coefficients change (Pyomo_example_on_Google_Colab.ipynb). | `Pyomo_example_on_Google_Colab.ipynb` | executed |
| [techniques/pyomo_on_google_colab](models/techniques/pyomo_on_google_colab.py) | Small production LP used to test solver installations (Pyomo_on_Google_Colab.ipynb). | `Pyomo_on_Google_Colab.ipynb` | executed |
| [techniques/seven_seen](models/techniques/seven_seen.py) | Haft-sin table: place seven of nine items and some extras far apart (7seenPyomo.ipynb). | `7seenPyomo.ipynb` | executed |
| [techniques/simple_cp](models/techniques/simple_cp.py) | Tiny integer program: best solution and list of all solutions (simple_CP.py). | `simple_CP.py` | executed |
| [techniques/xij_cp](models/techniques/xij_cp.py) | Variables over pairs i, j without the diagonal, integer version (Xij_cp.ipynb). | `Xij_cp.ipynb` | executed |
| [techniques/xij_pyomo](models/techniques/xij_pyomo.py) | Variables over pairs i, j without the diagonal, continuous version (Xij_Pyomo.ipynb). | `Xij_Pyomo.ipynb` | executed |
| [unlisted/balanced_academic](models/unlisted/balanced_academic.py) | Balanced academic curriculum with decreasing load per period (balanced_academic.py). | `balanced_academic.py` | executed |
| [unlisted/concert](models/unlisted/concert.py) | Assign concerts with fixed times to halls to maximize the revenue (concert.py). | `concert.py` | executed |
| [unlisted/cyrus_cp](models/unlisted/cyrus_cp.py) | Shortest paths over the open roads, then a capacitated vehicle routing problem (cyrus_cp.py, cyrus_data.py). | `cyrus_cp.py` | executed |
| [unlisted/inventory](models/unlisted/inventory.py) | Replenishment with an express and a regular supplier, both with minimum orders (inventory.py). | `inventory.py` | executed |
| [unlisted/nurikabe_cp](models/unlisted/nurikabe_cp.py) | Nurikabe, first part of a model (Nurikabe_CP.py). | `Nurikabe_CP.py` | executed |
| [unlisted/pmu_cp](models/unlisted/pmu_cp.py) | Fewest measurement units that observe every bus of a power grid (PMU_CP.py, pmu_data.py). | `PMU_CP.py` | executed |
| [unlisted/rehearsal](models/unlisted/rehearsal.py) | Order nine pieces so that five players spend little time at the rehearsal (rehearsal.py). | `rehearsal.py` | executed |
| [unlisted/sp_interdict](models/unlisted/sp_interdict.py) | Shortest path interdiction: attack arcs to make a shortest path as long as possible (sp_interdict.py). | `sp_interdict.py` | executed |

## Not translated

- `routing_shortest_path_waiting_CP_V3.ipynb`, second run: it sends two sources to nodes that are not destinations and is infeasible.
- `Kmeans_Class.ipynb`, first part: the iterative K-means heuristic contains no optimization model.
- `projectile- GitHub-V2.ipynb`: the 3377 targets taken from the pixels of a logo. The model is solved for the random
  instance with ten targets that the notebook defines and overwrites.
- `EXample_SVM_Primal_Dual_Classification_Corn_.ipynb`: same model as `EXample_SVM_Primal_Dual_Classification_.ipynb`. Its data file
  `corn_seed.csv` is not included because its terms are unclear; the saved run of the notebook ends with a missing file.
- `earthquake.ipynb`: the network files `net.csv` and `node.csv` (Chicago Sketch) are not included because their terms are unclear.
  The model runs on a synthetic network with 200 nodes.
- `base.py` and `tools.py` (helpers of the slitherlink scripts), `data_pmu.py` (empty).
- `pmu_data.py`: PMU placement runs on the 40 networks with at most 1000 buses. The larger ones, up to 82000 buses, are left out to keep
  the data small.
- `N-Queen.ipynb`: the attack limits 3, 4 and 5, whose optimality proofs are slow. Limits 0, 1 and 2 are included.
- Plots, animations and the text output of the notebooks.

## Smaller or other instances

The optimum of these instances is not proven in a reasonable time for the full data. Port and reference use the same instance.

| Model | Upstream | Here |
|---|---|---|
| `routing/cvrp.py` | 30 nodes | 14 nodes, smaller capacities |
| `routing/cvrp_distance_limits.py` | 50 nodes | 12 nodes, smaller capacities, distance limit 100 |
| `routing/covering_vrp.py` | 50 nodes | tour with 50 nodes, variants with several vehicles with 14 nodes |
| `routing/cvrptw.py` | 40 nodes, 6 vehicles | 10 nodes, 3 vehicles |
| `routing/time_dependent_vrp.py` | 15 customers, 5 vehicles | 10 customers, 3 vehicles |
| `scheduling/rcpsp.py` | 32 tasks | the first 20 tasks and the end of the project |
| `machine_learning/multi_curve_regression.py` | 20 points | 14 points |
| `machine_learning/svm_kernel_necessity.py` | 2000 points | 200 points |
| `logic_puzzles/slitherlink_puzzle.py` | file `test30x45.txt` | file `test30x20.txt` |
| `logic_puzzles/slitherlink_puzzle_drone.py`, `slitherlink_puzzle_drone_v2.py` | file `test30x45.txt` | file `test5.txt`, shortest total length |
| `logic_puzzles/tower_puzzle_allsolutions.py` | 9 x 9, stops after 11 solutions | all solutions of a 3 x 3 and a 5 x 5 puzzle |
| `logic_puzzles/snake_cp.py` | 17 x 17 | 9 x 9 |
| `logic_puzzles/snake_egg_modular.py` | random pairs without end | the first six pairs with seed 0 |
| `chess_and_board_puzzles/knights_tour.py` | 8 x 8 | 6 x 6 |
| `ibm_ponder_this/max_army.py` | 8 x 8, 278 without a proof | 6 x 6 |
| `geometry_and_packing/shape_placement.py` | 20 x 20, eight shapes, 54 without a proof | 8 x 8, five shapes |

Random data without an upstream seed were frozen with seed 0 in `data/`. `pennies.py` is nonconvex: the best local optimum from many
starting points is compared, not a proven global one.

## Differences found in the original files

- `bilevel-github-single-bilevel-multi-EX2.ipynb`: the constraints enter the Lagrangian with the wrong sign, so the printed solution
  (4, 4) with value -12 is not a solution of the stated bilevel problem. The correct one is (2, 1) with value -2. The port returns both.
- `Airliner-twostage.ipynb`: probabilities, prices and seat sizes are read from the file but never passed to the model, where
  they stay 1. The port returns the result of the notebook and the one with the data.
- `Totalcoloring.ipynb`: the constraint is stricter than a total coloring, so 14 is not the total chromatic number.
- `earthquake.ipynb`: all directly connected pairs get the length of the last link in the file. The port returns this result and
  the one with the length of each link; they are equal on the synthetic network.
- `storage_routing.ipynb`: the second model forces the tour through all 80 nodes.
- `CSP-git-V1.ipynb`: listed as cutting stock in the upstream README, but it is a covering salesman problem.
- `Large_TSP_CP.ipynb`: the connections between the cells do not always join the end points of the paths.
- `Pyomo_dae.ipynb`: the condition dT/dr = 0 at r = 0 is not linked to T, so the temperatures of the planar and the cylindrical model
  are not determined. The difference quotient at r = 0 was added to port and reference.
- `mutable prarameter.ipynb`: a typing error (`mode` instead of `model`) leaves the parameter unchanged; the saved output shows 5 twice
  instead of 5 and 7.
- `NEOS Pyomo.ipynb`: the second objective replaces the first one, and the import of `minimize` is missing.
- `Shikaku-puzzle-github.ipynb`: the model does not require rectangles, and its input file is missing. The port follows the model.
- `tower_puzzle.py`: the puzzle has two solutions; upstream prints one.
- `snake_egg.py`: the text forbids the snake to touch itself, but the model has no such constraint. The port follows the model.
- `Pennies.py`: from its default starting point ipopt ends at a locally infeasible point, although packings exist.
- `maze.ipynb`: a constraint rule returns `True` for closed cells, which Pyomo rejects.
- `Snake_CP.ipynb`: the list of subsolvers is not accepted by OR-Tools 9.15.
- `Nurikabe_CP.py`: unfinished; only the assignment of cells to areas is modelled. The port is the same fragment.

## License

MIT, as the original; the copyright notice is kept in [LICENSE](LICENSE). Three models are derived from notebooks under the Apache
License 2.0, see [NOTICE](NOTICE) and [LICENSE-APACHE](LICENSE-APACHE).

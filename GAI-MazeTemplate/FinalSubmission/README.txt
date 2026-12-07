5973377 Kim Chan Ho - Game AI Maze Agent submission

[Files]
- GAI_FP_5973377_Agent.cs     : Agent script (template FP_0000000_Agent renamed with the student ID). Contains all observations,
                                actions, respawning and rewards; it does not depend on any other project script.
- GAI_FP_5973377_RaySensor.cs : 360-degree ray sensor attached to the Agent (inherits Ray Perception Sensor 3D). When a ray hits an
                                object whose own tag is not detectable, it walks up the parents to find the tag
                                (in the template the spinning bar "Cube" is Untagged and its parent Enemy0X is tagged "obstacle").
- GAI_FP_5973377_config.yaml  : PPO configuration (the three training stages are described in the file comments).
- GAI_FP_5973377_model.onnx   : Final trained model.

[Environment rules]
- Maze, obstacles and goal are exactly as in MazeProject.unitypackage (no change of position, size, behavior or tags). No jumping
  (only horizontal velocity is controlled).
- The agent respawns only at the 8 SpawnPoints.

[Agent setup (Behavior Parameters etc.)]
- Behavior Name: FinalProject_Maze, Vector Observation 14, Stacked Vectors 1, Continuous Actions 2, Discrete 0
- Model: GAI_FP_5973377_model.onnx, Inference Device Default, Deterministic Inference ON
- Decision Requester: Decision Period 5, Take Actions Between Decisions ON, Max Step 0 (episode limit is 120 s in the script)
- GAI_FP_5973377_RaySensor: Sensor Name Maze360, Detectable Tags [wall, obstacle, goal], Rays Per Direction 12,
  Max Ray Degrees 180, Sphere Cast Radius 0.25, Ray Length 20, Stacked Raycasts 2, Start/End Vertical Offset 0.25
  (Note: the two default Ray Perception Sensor 3D components of the template are not used.)

[Observations / Actions / Rewards]
- Observations: relative goal position (x, z) / 60, own position (x, z) / 30, velocity (x, z) / 6,
  8 downward floor probes on a 1.5 m circle (edge detection), plus the ray sensor
- Actions: 2 horizontal velocity values (max 6 m/s)
- Rewards: goal +5, obstacle contact -3, fall -1, 120 s timeout -1, time -0.005 per second, wall touch -0.005,
           +0.1 for the first entry into each of the 4 maze rings in order, +0.05 per metre of progress toward the goal
           along the static-wall shortest path (the same amount is subtracted when moving away)

[Training] ML-Agents 4.1.0, Unity 6000.6, PPO, 32 parallel copies of the original environment (obstacles ON), time_scale 20
1) From scratch, 3,000,000 steps: spawn points 1, 2, 3, 7, 8 at 100%, spawn points 4, 5, 6 at 0% (stuck at the north-east corner
   of the blue ring)
2) Continued for 1,500,000 steps: route progress 0.05/m, spawn points 4/5/6 sampled 50% of the time, beta 0.01 constant
   -> all 8 spawn points 99-100%
3) Continued for 1,000,000 steps: the obstacle animators of the training copies were stepped with physics, so the rotation at 20x
   matches the rotation at 1x -> final model

[Verification] All with obstacles ON, 1x speed, deterministic inference
- Original-environment evaluation, 64 runs (8 spawn points x 8 obstacle rotation phases): goal 64/64, no collision, fall or timeout
- FPMainScene run directly (one agent, continuous episodes with random respawn), 51 episodes: goal 51/51
  Arrival time per spawn point: 1: 10.9-11.4 s, 2: 11.8-12.1, 3: 13.5-13.7, 4: 13.8-14.3, 5: 14.6-15.0,
  6: 16.3-16.6, 7: 15.0-15.6, 8: 13.0-13.4

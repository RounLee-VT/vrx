# Coastal survey worlds (vrx_gz)

Worlds for simulation-based pre-validation of the VT side of the 4-VA project
*AI-Powered Autonomous Coastal Monitoring and 3D Change Detection* (ASV survey,
LiDAR + sonar mapping, wave-disturbance compensation). Built on VRX
(Gazebo Harmonic, ROS 2 Jazzy).

| World | What it is for | Terrain | Sea state |
|---|---|---|---|
| `claytor_lake_calm` | Milestone 1 still-water ground-truth test (mapping accuracy, sensor extrinsics) | synthetic reservoir cove in hill country: 40–55 m wooded hills, ~25 m rock bluff, calibration targets, 3 km coarse surrounding valley | calm (no waves) |
| `cliff_coast_epoch0/1/2` | cliff erosion / 3D change detection (cf. proposal Fig. 1) | synthetic ~30 m layered sea cliff (true 3D mesh) with wave-cut notch, sea caves, gullies, sea stacks, jointed rock platform, pocket beach | moderate |
| `nbs_surf_epoch0/1/2` | repeat surveys (Oct 26 / Jan 27 / Mar 27) for change detection and NBS evaluation | synthetic Chesapeake-like shoreline: living shoreline (marsh + oyster sills), control beach, rock breakwaters | moderate (Hs 0.5 m, Tp 3.5 s) |
| `ocean_view_norfolk` | realistic Hampton Roads site: surf zone, breakwaters, Little Creek Inlet jetties | **real** NOAA CUDEM 1/9" topobathy (~3 m) | moderate |

No off-the-shelf Gazebo world covers a surf zone or NBS site (DAVE/UUV Simulator
only have deep seabed heightmaps), so the worlds are generated: one from public
NOAA data and the rest procedurally, with exact ground truth.

## Layout

| Path (in the vrx repo) | Content |
|---|---|
| `vrx_gz/worlds/{claytor_lake_calm,cliff_coast_epoch0-2,nbs_surf_epoch0-2,ocean_view_norfolk}.sdf` | worlds |
| `vrx_gz/models/*_terrain*/`, `vrx_gz/models/irregular_waves/` | terrain and water surface (meshes are **generated, not in git**) |
| `vrx_gz/launch/coastal_survey.launch.py` | launch: world, survey vessel, sensors, ground truth, path following, recording, RViz |
| `vrx_gz/config/survey_conditions.yaml` | waves, tide, current, wind, GNSS and IMU quality, time stamp errors |
| `vrx_urdf/wamv_gazebo/urdf/vessels/*.yaml` | survey vessels: hull, drag, thrusters, sensor positions, power |
| `vrx_gz/config/*_survey_transects.yaml` | survey lines of each world |
| `vrx_gz/config/survey_recording.yaml`, `vrx_gz/config/survey_experiments.yaml` | recorded topics, example of a list of runs |
| `vrx_gz/scripts/` | nodes: `lidar_sim`, `omniscan3d_sim`, `gnss_sim`, `imu_sim`, `path_follower`, `battery_sim`; `run_surveys.py` does many surveys |
| `vrx_gz/src/vrx_gz/`, `vrx_gz/src/*.cc` | models behind the nodes, wave, buoyancy, drag and wind plugins, sonar signal (tests in `vrx_gz/tests/`) |
| `vrx_gz/config/coastal_materials.yaml` | LiDAR reflectivity and sonar backscatter per material |
| `vrx_gz/config/coastal_spawn_poses.yaml` | default start of the vessel per world |
| `vrx_gz/config/fastdds_large_messages.xml` | shared memory for the LiDAR clouds |
| `vrx_gz/worlds/coastal/scripts/` | generators (`generate_all.sh`, `requirements.txt`) |
| `vrx_gz/worlds/coastal/ground_truth/` | DEMs, masks, targets, change maps, material maps (**generated, not in git**) |

## Run

The meshes and ground truth (~700 MB) are generated, not tracked in git, so
generate them once after cloning:

```bash
cd ~/workspace/simulator/vrx/vrx_gz/worlds/coastal/scripts
pip install -r requirements.txt     # numpy scipy pillow matplotlib pyyaml rasterio
./generate_all.sh                   # ~40 s; --skip-ocean-view to skip the NOAA download

cd ~/workspace/simulator
colcon build --merge-install --packages-select vrx_gz wamv_gazebo
#   in an active Python environment without catkin_pkg, add
#   --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash

ros2 launch vrx_gz coastal_survey.launch.py world:=nbs_surf_epoch0
ros2 launch vrx_gz coastal_survey.launch.py world:=cliff_coast_epoch0 conditions:=moderate seed:=2
ros2 launch vrx_gz coastal_survey.launch.py vessel:=blueboat transects:=auto lines:=3,4 speed:=1.5
ros2 launch vrx_gz coastal_survey.launch.py --show-args      # all arguments

python3 ~/workspace/simulator/vrx/controller.py   # keyboard teleop (another terminal)
```

The worlds also load with `competition.launch.py world:=nbs_surf_epoch0`, but
that launcher spawns at VRX's Sydney coordinates and uses the default WAM-V, so
use `coastal_survey.launch.py`.

The survey launch limits Gazebo to this computer (`GZ_IP=127.0.0.1`). Gazebo
announces its topics on every network interface; with several of them (docker)
its buffers overflow and a bridge can miss a topic for good, typically `/clock`.
Set `GZ_IP` yourself to connect another computer. To begin again, start a new
launch: a reset of the world in Gazebo removes the vessel.

**Start.** The vessel starts near the coast, where the LiDAR sees it
([`coastal_spawn_poses.yaml`](../../config/coastal_spawn_poses.yaml)):

| World | Start | Waterline | LiDAR points per sweep, about |
|---|---|---|---|
| `claytor_lake_calm` | north shore, east of the pier, heading west | 33 m | 6400 |
| `cliff_coast_epoch0/1/2` | in front of the main cave, heading east | 46 m | 17600 |
| `nbs_surf_epoch0/1/2` | west end of the control beach, heading east | 44–50 m | 900 / 300 / 450 |
| `ocean_view_norfolk` | between two breakwaters, bow to the sea | 48 m | 700 |

`x:= y:= yaw:=` start it elsewhere, and with survey lines it starts at the first of
them. The Gazebo window opens 40 m from the vessel, looking to the coast. Until a
controller runs, the vessel drifts: 3 to 6 m per minute in the default waves of the
sea worlds, but with `moderate` 13 to 18 m per minute towards their shore.

## Survey conditions

`conditions:=` chooses a set of [`survey_conditions.yaml`](../../config/survey_conditions.yaml)
or a file of your own, `set:="water_level=0.3 gnss=rtk_interrupted"` changes
single values, and `seed:=` (1 or more) draws waves, gusts, current variation and
all sensor errors. These depend on the seed and the simulation time only, so two
runs with the same arguments give the same data, except for the noise of the
camera, which comes from Gazebo, and the counters in the sonar packets, which
begin with the first ping. Sometimes a thrust command reaches Gazebo one step of
4 ms later; from then on the tracks differ, by up to 0.3 mm in surveys of three
minutes. With a controller or SLAM of your own in the loop they differ more,
because the messages arrive at slightly different times. Without `conditions:=`
only the waves of the world file and the usual sensor errors act.

| Set | Waves (Hs, Tp) | Wind | Current |
|---|---|---|---|
| `calm` | none | none | none |
| `light` | 0.25 m, 2.5 s | 3.8 m/s | 0.1 m/s |
| `moderate` | 0.5 m, 3.5 s | 5.2 m/s | 0.2 m/s |
| `rough` | 1.0 m, 4.5 s | 8.7 m/s | 0.3 m/s |

Other keys: tide (`water_level`), temperature and salinity (buoyancy, sound
speed and absorption follow), the sound speed set in the sonar, GNSS and IMU
quality and errors of the time stamps of LiDAR, sonar, GNSS and IMU.

**Waves.** 100 random components with a JONSWAP spectrum, limited by the water
depth (TMA), with directional spreading and the dispersion relation of finite
depth. The vessel feels them on ten strips along each hull: buoyancy, the
horizontal pressure force (surge, sway, yaw) and drag relative to the moving
water. The waves are the same everywhere in a world: there is no shoaling,
refraction or breaking, so the "surf zone" moves the vessel like its sea state
but has no breakers. The terrain stops the boat at the beach.

**GNSS** (`gnss_sim`). The error of each solution changes slowly (first-order
Gauss-Markov), and the position jumps when the solution changes. Sizes per axis,
horizontal / vertical; sources in `src/vrx_gz/gnss_errors.py`:

| `gnss=` | Error | |
|---|---|---|
| `rtk` | 0.017 / 0.030 m | |
| `rtk_interrupted` | 0.017 / 0.030 m, differential 35 % of the time | 30 s per interruption |
| `rtk_outage` | as `rtk` | no position at 90-120 s and 180-240 s |
| `differential` | 0.90 / 2.5 m | |
| `single` | 1.5 / 3.6 m | |

**IMU** (`imu_sim`). Angular velocity and acceleration have the white noise and
the bias of the IMU of VRX plus a slow drift of the bias. The orientation has a
slowly varying error (time constant 100 s, assumed) with the sizes of the
[SBG Ellipse series](https://support.sbg-systems.com/sc/el/latest/ellipse-documentation/performance-specifications):

| `imu=` | Roll, pitch | Heading | |
|---|---|---|---|
| `ins` (default) | 0.05° | 0.8° | with RTK GNSS, heading from the magnetometer |
| `ins_dual_antenna` | 0.05° | 0.2° | heading from two antennas at least 2 m apart |
| `ahrs` | 0.4° | 1.0° | without GNSS |
| `exact` | 0 | 0 | |

**Ground truth** (world frame, 50 Hz, equal stamps): `/wamv/ground_truth/odometry`,
`water_surface` (height and tilt of the water at the hull), `water_velocity`
(waves plus current), `current`, `wind`; exact antenna position on
`/wamv/ground_truth/gps/fix`, IMU without errors on `/wamv/ground_truth/imu`.

## Survey vessels

`vessel:=wamv16` (default) or `vessel:=blueboat`. One file per vessel in
`vrx_urdf/wamv_gazebo/urdf/vessels/` holds everything about it; copy one to
describe another boat. Positions are in `wamv/base_link` (x forward, y port,
z up, z = 0 at the bottom of the hull). `wamv` stays the name of all topics.

`urdf:=<xacro>` starts a completely different robot. Its IMU and LiDAR must have
their own noise, and it needs a system that publishes its pose, such as the
`OdometryPublisher` of Gazebo. Without it there is no transform from `world` to
the sensors, and `points_filtered` stays empty.

| | `wamv16` | `blueboat` |
|---|---|---|
| Size, mass with sensors | 4.9 m, 283 kg | 1.2 m, 26.4 kg |
| Origin of the values | hull and drag of VRX, drag ahead measured on the water | published size, mass and power of the Blue Robotics BlueBoat, drag identified on the water |
| LiDAR above the water | 2.2 m | 0.6 m: sees a flat beach only from close by |
| Battery, hotel load | 5000 Wh, 100 W (assumed) | 532 Wh, 51 W |

Values without a source are marked as assumed in the files. Added mass and the
loss of thrust with speed are not modelled.

| Sensor | ROS topic |
|---|---|
| LiDAR Ouster OS1-64: 64 beams ±21.2°, 2052 columns, 10 Hz sweeps | `/wamv/sensors/lidars/lidar_wamv_sensor/points_filtered` (above water, no self-hits, per-point `time`), `.../points` (raw) |
| Omniscan 3D 450 SS, ≤ 20 Hz | `/wamv/sensors/sonars/omniscan3d/points`, `.../os3d_point_set` and `.../end_ping_info` (packets of the device), `.../channels` with `sonar_channels:=true` |
| IMU 250 Hz | `/wamv/sensors/imu/imu/data` |
| GNSS 5 Hz | `/wamv/sensors/gps/gps/fix`, `.../fix_mode` |
| Front camera 30 Hz | `/wamv/sensors/cameras/front_camera_sensor/image_raw` |

**TF:** the launch file joins the VRX pose tree (`world → wamv/base_link`) and
the robot/sensor tree (`wamv/wamv/base_link → ...`) with an identity static
transform, so every sensor frame resolves in `world`.

## Sensor models

**LiDAR** (`lidar_sim.py`). Use the topic `points_filtered` rather than the raw cloud.
It is an Ouster OS1-64 of revision 7 in the mode 2048x10
([data sheet](https://data.ouster.io/downloads/datasheets/datasheet-rev7p1-v3p2-os1.pdf)).
For another LiDAR change `components/lidar.xacro` and the parameters of `lidar_sim`.

* **Sweep timing:** Gazebo renders full 360° snapshots at 50 Hz. Five
  successive snapshots contribute one 72° sector each to a 10 Hz sweep, clockwise
  from the back like the OS1, so the cloud contains real motion distortion.
  `time` is the offset of each point from `header.stamp` (0–80 ms in 20 ms
  steps); nothing is deskewed. Motion within a sector is not modelled.
  `lidar_scan_mode:=instantaneous` gives undistorted sweeps (`time` = 0). The raw
  `points` topic has the same timing.
* **Lost snapshots:** a snapshot has 4.2 MB. `lidar_sim` therefore subscribes with
  RELIABLE QoS, and it and the bridge use Fast DDS with 16 MB of shared memory
  ([`fastdds_large_messages.xml`](../../config/fastdds_large_messages.xml), unless
  `FASTRTPS_DEFAULT_PROFILES_FILE` is set): with the default of 0.5 MB up to 1.4 %
  were lost. Up to 50 snapshots, 1 s, wait in the queue of the node while the
  computer is busy. It logs missed snapshots every 5 s; they make a sweep longer,
  `time` stays correct.
* **Through-water returns:** VRX GPU LiDARs ignore the wave visual (visibility
  mask 7), so raw beams pass through the water and return the seabed; in the
  cliff world this is 80–90 % of the points. A real near-IR LiDAR gets no such
  returns. The node removes points below the still-water level, using the TF at
  the scan time.
* **Own vessel:** hits inside a crop box around the hull are removed. Where the OS1
  sits on the two vessels, all its beams pass over the hull.
* **Intensity:** Gazebo's intensity channel is always 0 here: it only
  supports one `laser_retro` value per visual, and each terrain is a single
  mesh. The node therefore synthesises
  `intensity = 100 · ρ(material) · cos θᵢ · (1 + 5 % noise)`, on a
  calibrated scale where 0–100 covers diffuse targets. The driver of Ouster calls
  this value `reflectivity`; its `intensity` is the received signal.
  * ρ is the near-infrared reflectivity of the point's material, looked up in the
    world's material map.
  * θᵢ is the incidence angle, from the scan-grid surface normal, falling
    back to the ground-truth DEM normal for grazing terrain hits.
* **Detection limit:** returns with `ρ·cos θᵢ·(76 m / r)^3.27 < 0.10` are
  dropped, so dark or grazing surfaces are missing at long range. A 10 % target
  is detected out to 76 m, an 80 % target out to 143 m. The data sheet gives 90 m
  and 170 m in full sunlight with 1024 columns; with 2048 columns the range is
  [0.84 times as long](https://docs.ouster.com/sensor-docs/docs/sensor-features/sensor-performance)
  (estimate of Ouster). Dry rock (40 %) is seen up to 116 m away, wet rock (20 %)
  up to 94 m, a flat beach, which the beams graze, only up to about 50 m. To keep
  every return:
  `ros2 param set /lidar_sim detection_min_reflectivity 0.0`.
* **Range noise:** 0.5 cm near the sensor to 3 cm at 143 m (1 σ, `range_noise`).
  These are the limits in the data sheet; the linear increase between them is
  assumed.
* **Rendering error:** compared with exact ray casting of the cliff mesh at the
  ground-truth pose, the median error normal to the surface before the range noise
  grows from 0.6 cm (0–20 m) to 2.6 cm (90–130 m), without directional bias. It is
  the error floor of any map built from these clouds. A ray reads the nearest pixel
  of depth maps with 1024 pixels per 90°, up to 0.056° beside it. Up to 2051 columns
  Gazebo uses only 512 pixels, with twice the error; therefore 2052 and not 2048.
* **Not modelled:** second returns, the width of the beam (0.18°), a constant range
  error (up to 2.5 cm in the data sheet) and the different azimuths of the beams in
  one column.
* **Output fields:** `x y z intensity ring material time signal_db`.
  `signal_db = 10 log10(ρ cos θᵢ / r²)` is the range-dependent return
  strength, and `material` is a ground-truth label. The driver of Ouster has other
  fields: the time is `t` in ns, and `ring` counts from the highest beam down (here
  from the lowest up).

**Material maps.** `vrx_gz/worlds/coastal/scripts/gen_material_maps.py`
builds `ground_truth/<world>_materials.npz/.png` from the exported masks and
elevation rules; it does not touch the meshes.

* Materials: sand (dry, wet, seabed), mud, grass, forest, marsh, bare soil,
  rock, wet rock, algae, oyster reef, talus, concrete, and `object` for
  anything standing clear of the terrain (targets, pilings).
* The cliff world also classifies the 3D cliff face and sea stacks by height:
  rock, wet rock in the splash zone, algae in the intertidal band.
* Per-material LiDAR reflectivity and sonar Lambert μ are in
  `config/coastal_materials.yaml`. They are representative literature-range
  values and must be tuned against real sensor data.

**Omniscan 3D 450 SS** (`omniscan3d_sim.py`, `src/SonarAcoustics.cc`). Gazebo
delivers only the geometry, a fan of rays. For every ping the node covers the
surfaces with point scatterers and adds up their echoes as complex pressure on
the 16 receivers. A beamformer then finds the angle of the strongest echo in
every range step. Speckle, the beam width of about 6°, noise, echoes over the
water surface and the seafloor, and the motion of the vessel until an echo
arrives therefore act on the points as in a real sonar.

Echoes over the water surface are reflected at the waves of the simulation
(`src/vrx_gz/wave_field.py`). Shorter waves add random slopes, together with the
variance of Cox and Munk (1954) for the wind speed. They spread the reflected sound
much wider than the transmit beam of 0.8°, so these echoes do not depend on how far
the vessel pitches, and the ways out and back have independent phases.

* `points`: `x y z angle tof pwr pt_type`, and as ground truth `material` and
  `path` (0 direct echo, 1 over the water surface, 2 over the seafloor, 3 over
  both, −1 noise or side lobe). The frame has x along the boresight and z aft.
* **One angle per range step**, and none beyond 59° from the boresight: so it is
  in all 11,168 pings of the vendor's four public recordings. Of two echoes from
  the same range only the stronger one becomes a point.
* `pwr` is the beam power in dB over noise. Like the device the node reports weak
  echoes too: use 13 dB (`pwr_med`) as cut-off for most applications; 16 dB
  (`pwr_high`) is the level of the vendor's public recordings.
* The packets `OS3D_POINT_SET` (3104) and `END_PING_INFO` (3010) follow the
  [vendor documentation](https://docs.ceruleansonar.com/c/omniscan3d); decoders
  are in `src/vrx_gz/omniscan3d.py`.
* The range window (`range_max`, 35 m) is fixed. It sets the ping rate, 20 Hz at most.
* **Mounting:** `sonar_tilt:=45` looks to starboard and down, as the vendor
  recommends. The default 0 looks straight down, which the vendor does not
  support: echoes from port and starboard compete for the same range steps.
  Simulated over 4.4 m of water with moderate waves:

  | `sonar_tilt` | Points per ping | Swath (90 % of the direct echoes) | Echoes over surface or seafloor |
  |---|---|---|---|
  | 0 | 216 | 6.5 m to both sides | 39 % |
  | 45 | 492 | 2.5 to 22 m to starboard | 3 % |

* **Calibration:** noise level and the two reflection factors were adjusted to
  these recordings, simulated over the seafloor seen in them. Real / simulated:

  | Recording | Points per ping | Far below the seafloor | Angle jumps > 10° between range steps |
  |---|---|---|---|
  | docks | 323 / 322 | 0.9 / 2.2 % | 1.8 / 2.9 % |
  | ferry | 246 / 201 | 0.8 / 0.2 % | 1.0 / 0.8 % |
  | narrow channel | 322 / 393 | 2.3 / 3.2 % | 2.4 / 4.2 % |
  | maximum range | 201 / 196 | 4.3 / 1.8 % | 2.0 / 2.3 % |

  The weakest agreement is at long range (ferry). The backscatter strengths of
  the materials come from the literature, not from the recordings.
* **Rendering error:** Gazebo reads the fan from depth maps with 1024 pixels per 90°,
  too coarse for far and flat ground. This adds echoes over the water surface: 3.5 %
  of the points in a survey with moderate waves, 2.7 % with exact rays (below).
* Not modelled: refraction by sound speed layers, water-column targets, automatic
  range.

## Survey lines, path following and energy

`transects:=auto` follows the survey lines of the world. They are the same in all
epochs, and those of the sea worlds stay near the coast. Every line has at least
1.2 m of water within 4 m on both sides (`gen_survey_lines.py`):

| World | Lines |
|---|---|
| `claytor_lake_calm` | 9 across the whole basin, 30 m apart, 3.2 km |
| `cliff_coast_epoch0/1/2` | 3 along the cliff, about 60, 85 and 110 m from it, 1.1 km. The first shows the lower 25 m of the cliff and ends at the sea stacks, the others show almost its whole height |
| `nbs_surf_epoch0/1/2` | 25 across the shore, 25 m apart, 1.7 km: from shallow water to beyond the bar, 130 m off the waterline |
| `ocean_view_norfolk` | 9 across the shore, 53 m apart, 0.7 km, up to 130 m off the waterline. Every second one begins between two breakwaters, where the LiDAR sees the beach |

They are further apart than the swath of the sonar in shallow water: for full
coverage repeat them with `line_offset`.

| Argument | |
|---|---|
| `transects:=auto` / `<file>` / `plan` | lines of the world / of a file / wait for a `nav_msgs/Path` in `world` on `/wamv/survey/plan`, which can be replaced at any time |
| `lines:=3,4,7`, `line_offset:=8` | choice and order of the lines, all shifted to their left [m] |
| `speed:=1.5` | over ground [m/s] |
| `pose:=ground_truth` / `gnss` / `<topic>` | position for steering: exact, GNSS with IMU heading, or `nav_msgs/Odometry` of `base_link` in `world`, e.g. from SLAM |
| `exit_when_done:=true` | end the launch after the last line |
| `record:=<new folder>` | bag (mcap) of the topics in `survey_recording.yaml`, with the world file, robot description, lines and `survey.yaml`: seed, all conditions and arguments, commit of the build |

The vessel waits 6 s at rest, then follows the lines with line-of-sight guidance
that compensates current, waves and wind (`src/vrx_gz/path_following.py`). A new
plan may come every second: the part already passed is skipped. Without a position
for more than 2 s the vessel goes on by dead reckoning with heading, thrust and
the drift seen before.
`/wamv/survey/leg` names the current part of the way (`line 3`, `transfer`,
`finished`, `capsized`).

`battery_sim` publishes `/wamv/battery` (`sensor_msgs/BatteryState`): the power of
each thruster grows with its thrust to the power 1.5, plus a constant hotel load.

### LiDAR and sonar without Gazebo

The motion of the vessel depends neither on the seabed nor on LiDAR and sonar. One
motion is therefore enough for data over all epochs of a world, over a seabed of your
own (`WorldSurface.from_heights`) and with other settings or mountings of the sensors.

1. `ranging:=false` runs a survey without LiDAR, sonar and camera, several times faster
   than real time. Vessel, waves, IMU and GNSS are the same: the positions with and
   without the sensors differ by 1.4 mm (rms) for the same seed.
2. `src/vrx_gz/offline_sensors.py` computes the LiDAR and sonar points for the recorded
   motion with the code of the two nodes and exact rays. It needs `open3d`
   (`pip install open3d`), and computes a survey of 340 s in about 20 s on 28 cores.

Compared with the points recorded in Gazebo for the same motion: 393.6 and 393.4 sonar
points per ping, medians of power and range equal to 0.1 dB and 1 cm, 0.06 % more LiDAR
points.

### Many runs

```bash
ros2 run vrx_gz run_surveys.py experiments.yaml /data/experiments --parallel 2
```

The file ([example](../../config/survey_experiments.yaml)) lists launch arguments
per run and the seeds, so that runs can be compared in pairs. Each run gets its
own recording and log, and `summary.csv` lists status, missing topics, duration,
distance, energy and the true distance from the lines. The same command continues
an interrupted batch: runs that did not finish are repeated, and their old
recordings are kept under another name. One survey needs about 5 CPU cores and
1 GB of graphics memory. With 28 cores one or two at once run in real time, three
at 0.8 times real time; the data do not depend on it as long as `lidar_sim` reports
no missed snapshots (none in three surveys of 150 s at once below the cliffs, where
it has most to do).

## RViz

`coastal_survey.launch.py` starts RViz with `config/coastal_survey.rviz` by
default. Use `rviz:=false` to disable it, or `rviz_config:=<file>` to use
another layout.

* **Fixed frame:** `world`. The orbit view follows the boat.
* **Water-level grid:** z = 0, 10 m cells.
* **WAM-V model and sensor frames:** LiDAR, sonar, IMU and GPS axes with names, to check extrinsics.
* **LiDAR (above water):** coloured by height. Raw LiDAR is a separate display, off by default.
* **Sonar:** Omniscan3D points kept for 120 s, so the swath map builds up as the boat moves. Coloured by depth; a second display coloured by `pwr` is off by default.
* **Ground-truth track** (orange) and **path of the path follower** (white).
* **Front camera image.**

## Cliff coast worlds

The cliff face and sea stacks are true 3D meshes rather than heightfields,
so overhangs (wave-cut notch, caves) exist in the geometry and are visible to
LiDAR, sonar and cameras. Recesses are darkened in the texture (baked
occlusion), because the scene lighting does not darken them on its own.

A face point is `P = (x, y_c(x)) + r(x, z) * n(x)`, where `n` is the seaward
normal and `r < 0` is landward. Face retreat between epochs is exactly
`dr = r_b - r_a`.

| Epoch | Prescribed change |
|---|---|
| 0 | baseline |
| 1 | block rockfall at x 40–75 m (up to 6.7 m retreat), talus cone, notch deepening (+0.8 m), slender stack loses 7 m (broken rim ±0.6 m), pocket beach −0.6 m |
| 2 | main sea cave enlarged (+3 m deep, +2 m high), second rockfall at x −185…−165 m, talus reworked, slender stack collapses to a 3 m stump, beach partly recovers |

Ground-truth files (`ground_truth/cliff_*`):
* `cliff_coast_epoch{e}.json`: caves, stacks (centre, height, radius profile, volume), epoch parameters
* `cliff_coast_epoch{e}_ground.npz` / `_plateau.npz`: platform/seabed and clifftop DEMs with validity masks;
  `mask_visible` leaves out the ground inside the rock of the cliff and the stacks
* `cliff_coast_epoch{e}_face.npz`: `r(x, z)` face-offset map (0.5 m along-shore, 0.25 m vertical)
* `cliff_coast_epoch{e}_mesh_points.npz`: points on the exact simulated surfaces without their hidden parts (use for cloud-to-cloud / M3C2 references)
* `cliff_change_epoch{a}_to_epoch{b}.npz/.png`, `cliff_change_summary.json`: face `dr`, ground `dz`, retreat volume, deposition, stack changes.
  The maps are NaN, and the volumes count nothing, where the surface is hidden in one of the epochs
  (ground inside the rock, face under the ground or talus)

The exact meshes are `vrx_gz/models/cliff_coast_terrain_epoch{e}/meshes/{ground,plateau,cliff}.obj`.

## Ground truth (`ground_truth/`)

All grids use the Gazebo world ENU frame (x east, y north, z up, metres, z = 0
= still water). `Z[row, col]` sits at `x = x_west + col*dx`,
`y = y_north - row*dx` (see each `*.json`). GeoTIFFs use a local transverse
Mercator CRS centred on the world's `spherical_coordinates` origin, which
matches Gazebo ENU / NavSat.

| File | Content |
|---|---|
| `<world>.npz / .tif / .json / .png` | DEM (`z`) plus class masks (`mask_oyster`, `mask_rock`, `mask_marsh`, …) and metadata |
| `claytor_lake_calm.json` → `targets` | exact poses/sizes of submerged boxes (3/6/10 m depth), sphere, 40 × 40 m flat patch at exactly −6.000 m, pier pilings and deck, shore landmarks |
| `change_epoch{a}_to_epoch{b}.npz / .png` | `dz` map, per-column shoreline position for both epochs |
| `nbs_change_summary.json` | erosion/deposition volumes and mean shoreline change for each section |
| `vrx_gz/config/*_survey_transects.yaml` | survey lines, identical for every epoch |

Prescribed NBS changes (see `NBS_EPOCHS` in `scripts/gen_synthetic.py`):

* **Epoch 0→1 (storm):**
  * control beach: shoreline −6 m, dune scarp
  * bar migrates 20 m offshore
  * living shoreline: marsh edge −1.5 m, lee deposition, scour at sill gaps
  * breakwaters: salients grow
* **Epoch 1→2 (partial recovery):**
  * beach partly recovers (+2.5 m)
  * bar moves 8 m back onshore
  * sill #2 damaged (crest −0.35 m, rock spread)

Fine-scale roughness is identical in every epoch, so `dz` contains only the
prescribed morphological change.

## Generate / modify

`generate_all.sh` runs all generators; the output is deterministic, so
regenerating gives byte-identical files with the same versions of the Python
packages. Run them individually to change a world:

```bash
cd ~/workspace/simulator/vrx/vrx_gz/worlds/coastal/scripts
python3 gen_synthetic.py [--sea-state calm|light|moderate|rough] [--only lake|nbs]
python3 gen_cliff_coast.py [--sea-state moderate] [--epochs 0 1 2]
python3 gen_ocean_view.py [--water-level 0.4] [--sea-state rough] [--res 3.0] \
                          [--bounds W S E N] [--name my_site]
python3 gen_survey_lines.py                   # after any terrain change
python3 gen_material_maps.py [--worlds ...]   # after any terrain change
python3 gen_water_mesh.py                     # mesh of the water surface
```

Rebuild `vrx_gz` afterwards so the assets are installed.

* `--water-level` is in NAVD88 metres. Use it to simulate tide stage: the DEM
  is shifted so that level becomes z = 0.
* `--name` keeps the other worlds and makes a new one. The two scripts after it
  find it by its ground truth; its survey lines run from north to south, 50 m apart.
  When it does not follow these, the vessel starts at the origin of the new world:
  add a start near the coast to `coastal_spawn_poses.yaml`.
* `--bounds` can point at any area covered by the same CUDEM tile. For
  another Chesapeake Bay tile, change `TILE_URL` (tile list:
  https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/NCEI_ninth_Topobathy_2014_8483/urllist8483.txt).
* Sea-state presets of the world files live in `terrain_lib.SEA_STATES`; the sets of
  `survey_conditions.yaml` replace them at launch.
* Mesh conventions: each OBJ sub-mesh carries its own vertices and normals.
  dartsim rejects sub-meshes without normals, and an empty collision mesh
  segfaults the physics engine.

## Data source

NOAA National Centers for Environmental Information, *Continuously Updated
Digital Elevation Model (CUDEM) – 1/9 Arc-Second Resolution
Bathymetric-Topographic Tiles*, tile `ncei19_n37x00_w076x25_2019v1`
(NAD83 / NAVD88), via NOAA Digital Coast.

cmake_minimum_required(VERSION 3.10.2 FATAL_ERROR)

project(vrx_gz)

include(CheckCXXCompilerFlag)
CHECK_CXX_COMPILER_FLAG("-std=c++17" COMPILER_SUPPORTS_CXX17)
if(COMPILER_SUPPORTS_CXX17)
    add_compile_options(-std=c++17)
else()
    message(FATAL_ERROR "The compiler ${CMAKE_CXX_COMPILER} has no C++17 support. Please use a different C++ compiler.")
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

find_package(gz-sim8 REQUIRED)
set(GZ_SIM_VER ${gz-sim8_VERSION_MAJOR})

find_package(gz-common5 REQUIRED COMPONENTS graphics)
set(GZ_COMMON_VER ${gz-common5_VERSION_MAJOR})
find_package(gz-fuel_tools9 REQUIRED)
find_package(gz-math7 REQUIRED)
set(GZ_MATH_VER ${gz-math7_VERSION_MAJOR})
find_package(gz-msgs10 REQUIRED)
find_package(gz-transport13 REQUIRED)
set(GZ_TRANSPORT_VER ${gz-transport13_VERSION_MAJOR})
find_package(gz-plugin2 REQUIRED COMPONENTS loader register)
set(GZ_PLUGIN_VER ${gz-plugin2_VERSION_MAJOR})
find_package(gz-rendering8 REQUIRED)
set(GZ_RENDERING_VER ${gz-rendering8_VERSION_MAJOR})
find_package(gz-sensors8 REQUIRED)
set(GZ_SENSORS_VER ${gz-sensors8_VERSION_MAJOR})
find_package(gz-utils2 REQUIRED)
set(GZ_UTILS_VER ${gz-utils2_VERSION_MAJOR})
find_package(sdformat14 REQUIRED)

find_package(std_msgs REQUIRED)

find_package(Eigen3 REQUIRED)

#============================================================================
# Hooks
ament_environment_hooks("hooks/resource_paths.dsv.in")
ament_environment_hooks("hooks/resource_paths.sh")

#============================================================================

# Waves
add_library(Waves SHARED
  src/Wavefield.cc
)
target_link_libraries(Waves PUBLIC
  gz-common${GZ_COMMON_VER}::gz-common${GZ_COMMON_VER}
  gz-sim${GZ_SIM_VER}::core
  gz-math${GZ_MATH_VER}
  Eigen3::Eigen
)
install(
  TARGETS Waves
  DESTINATION lib)

# Sonar signals, called from Python
find_package(OpenMP REQUIRED)
add_library(SonarAcoustics SHARED
  src/SonarAcoustics.cc
)
target_compile_options(SonarAcoustics PRIVATE -O3 -fno-math-errno)
target_link_libraries(SonarAcoustics PRIVATE
  Eigen3::Eigen
  OpenMP::OpenMP_CXX
)
install(
  TARGETS SonarAcoustics
  DESTINATION lib)

# Buoyancy
add_library(PolyhedraBuoyancyDrag SHARED
  src/PolyhedraBuoyancyDrag.cc
  src/PolyhedronVolume.cc
  src/ShapeVolume.cc
)
target_link_libraries(PolyhedraBuoyancyDrag PUBLIC
  gz-common${GZ_COMMON_VER}::gz-common${GZ_COMMON_VER}
  gz-sim${GZ_SIM_VER}::core
  gz-math${GZ_MATH_VER}
  Waves
)
install(
  TARGETS PolyhedraBuoyancyDrag
  DESTINATION lib)


# Base scoring plugin
add_library(ScoringPlugin SHARED
  src/ScoringPlugin.cc
)
target_link_libraries(ScoringPlugin PUBLIC
  gz-common${GZ_COMMON_VER}::gz-common${GZ_COMMON_VER}
  gz-sim${GZ_SIM_VER}::core
  gz-math${GZ_MATH_VER}
)
install(
  TARGETS ScoringPlugin
  DESTINATION lib)

# Stationkeeping scoring plugin
add_library(StationkeepingScoringPlugin SHARED
  src/StationkeepingScoringPlugin.cc
  src/WaypointMarkers.cc
)
target_link_libraries(StationkeepingScoringPlugin PUBLIC
  gz-common${GZ_COMMON_VER}::gz-common${GZ_COMMON_VER}
  gz-sim${GZ_SIM_VER}::core
  gz-math${GZ_MATH_VER}
  ScoringPlugin
)
install(
  TARGETS StationkeepingScoringPlugin
  DESTINATION lib)

# Wayfinding scoring plugin
add_library(WayfindingScoringPlugin SHARED
  src/WayfindingScoringPlugin.cc
  src/WaypointMarkers
)
target_link_libraries(WayfindingScoringPlugin PUBLIC
  gz-common${GZ_COMMON_VER}::gz-common${GZ_COMMON_VER}
  gz-sim${GZ_SIM_VER}::core
  gz-math${GZ_MATH_VER}
  ScoringPlugin
)
install(
  TARGETS WayfindingScoringPlugin
  DESTINATION lib)

# Acoustic perception scoring plugin
add_library(AcousticPerceptionScoringPlugin SHARED
  src/AcousticPerceptionScoringPlugin.cc
  src/WaypointMarkers
)
target_link_libraries(AcousticPerceptionScoringPlugin PUBLIC
  gz-common${GZ_COMMON_VER}::gz-common${GZ_COMMON_VER}
  gz-sim${GZ_SIM_VER}::core
  gz-math${GZ_MATH_VER}
  ScoringPlugin
)
install(
  TARGETS AcousticPerceptionScoringPlugin
  DESTINATION lib)

# AcousticTracking scoring plugin
add_library(AcousticTrackingScoringPlugin SHARED
  src/AcousticTrackingScoringPlugin.cc
  src/WaypointMarkers
)
target_link_libraries(AcousticTrackingScoringPlugin PUBLIC
  gz-common${GZ_COMMON_VER}::gz-common${GZ_COMMON_VER}
  gz-sim${GZ_SIM_VER}::core
  gz-math${GZ_MATH_VER}
  ScoringPlugin
)
install(
  TARGETS AcousticTrackingScoringPlugin
  DESTINATION lib)

# Plugins
list(APPEND VRX_GZ_PLUGINS
  AcousticPingerPlugin
  BallShooterPlugin
  LightBuoyPlugin
  NavigationScoringPlugin
  GymkhanaScoringPlugin
  PerceptionScoringPlugin
  PlacardPlugin
  PublisherPlugin
  ScanDockScoringPlugin
  SimpleHydrodynamics
  Surface
  USVWind
  WaveVisual
  WildlifeScoringPlugin
)

foreach(PLUGIN ${VRX_GZ_PLUGINS})
  add_library(${PLUGIN} SHARED src/${PLUGIN}.cc)
  target_link_libraries(${PLUGIN} PUBLIC
    gz-sim${GZ_SIM_VER}::core
    gz-plugin${GZ_PLUGIN_VER}::gz-plugin${GZ_PLUGIN_VER}
    gz-rendering${GZ_RENDERING_VER}::gz-rendering${GZ_RENDERING_VER}
    gz-sensors${GZ_SENSORS_VER}::gz-sensors${GZ_SENSORS_VER}
    gz-utils${GZ_UTILS_VER}::gz-utils${GZ_UTILS_VER}
    ScoringPlugin
    Waves
    Eigen3::Eigen
  )
endforeach()

install(
  TARGETS ${VRX_GZ_PLUGINS}
  DESTINATION lib)

ament_python_install_package(
  vrx_gz
  PACKAGE_DIR src/vrx_gz
)

install(PROGRAMS
  scripts/battery_sim.py
  scripts/gnss_sim.py
  scripts/imu_sim.py
  scripts/lidar_sim.py
  scripts/omniscan3d_sim.py
  scripts/path_follower.py
  scripts/run_surveys.py
  DESTINATION lib/${PROJECT_NAME})

#============================================================================
# Tests
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_wavefield tests/test_wavefield.cc)
  target_link_libraries(test_wavefield Waves)

  find_package(ament_cmake_pytest REQUIRED)
  foreach(TEST_NAME
      bedforms
      bubbles
      coastal_materials
      geodesy
      gnss_errors
      imu_errors
      lidar_returns
      node_settings
      offline_sensors
      omniscan3d
      path_following
      refraction
      rolling_scan
      ros_helpers
      sonar_acoustics
      survey_batch
      survey_lines
      survey_conditions
      terrain
      vessels
      water
      wave_field)
    ament_add_pytest_test(test_${TEST_NAME} tests/test_${TEST_NAME}.py
      APPEND_LIBRARY_DIRS $<TARGET_FILE_DIR:SonarAcoustics>)
  endforeach()
endif()

#============================================================================
# Commit of the source at the time of the build, for the records of a survey
set(VERSION_FILE ${CMAKE_CURRENT_BINARY_DIR}/version.txt)
add_custom_target(source_version ALL
  COMMAND sh -c "git describe --always --dirty --exclude '*' > '${VERSION_FILE}' || echo unknown > '${VERSION_FILE}'"
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  VERBATIM)
install(FILES ${VERSION_FILE} DESTINATION share/${PROJECT_NAME})

#============================================================================
# Resources
install(DIRECTORY
  config
  launch
  models
  worlds
  DESTINATION share/${PROJECT_NAME})

ament_package()

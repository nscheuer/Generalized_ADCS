cmake_minimum_required(VERSION 3.18)
project(GenADCS_CPP LANGUAGES C CXX)
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(GENADCS_STRICT_WARNINGS "Treat compiler warnings as errors" ON)
if(GENADCS_STRICT_WARNINGS)
    if(MSVC)
        add_compile_options(/W4 /WX)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        add_compile_options(-Wall -Wextra -Wpedantic -Werror)
    endif()
endif()

# Keep generated Python extensions out of the source tree for isolated builds
# such as sanitizer and coverage runs. The default preserves the package layout.
set(GENADCS_EXTENSION_OUTPUT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}" CACHE PATH
    "Root directory for generated Python extension modules")

set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

if(NOT pybind11_DIR)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        RESULT_VARIABLE PYBIND11_CMAKE_DIR_RESULT
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(PYBIND11_CMAKE_DIR_RESULT EQUAL 0)
        set(pybind11_DIR "${PYBIND11_CMAKE_DIR}" CACHE PATH "pybind11 CMake package directory")
    endif()
endif()

find_package(pybind11 2.12 CONFIG REQUIRED)

find_program(CCACHE_EXECUTABLE NAMES ccache)
if(CCACHE_EXECUTABLE)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_EXECUTABLE}" CACHE STRING "Compiler launcher")
    message(STATUS "Using ccache: ${CCACHE_EXECUTABLE}")
else()
    message(STATUS "ccache not found; compiling without a compiler cache")
endif()
find_package(Threads REQUIRED)
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
    include(FetchContent)
    FetchContent_Declare(eigen
        URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
        URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_GetProperties(eigen)
    if(NOT eigen_POPULATED)
        FetchContent_Populate(eigen)
    endif()
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${eigen_SOURCE_DIR}")
endif()

# Eigen 3.4 is MPL-2.0 except for a few LGPL files (some sparse and
# unsupported modules). With this definition Eigen refuses to compile if one
# of them is ever included, so every target stays MPL-2.0 only. It applies to
# all targets of this directory.
add_compile_definitions(EIGEN_MPL2_ONLY)

include(CTest)
if(BUILD_TESTING)
    add_executable(cpp_test_solver
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/solver/test_solver.cpp"
    )
    target_include_directories(cpp_test_solver PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME cpp_solver COMMAND cpp_test_solver)

    add_executable(cpp_test_coupled_solver
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/solver/test_coupled_solver.cpp"
        solver/coupled_solver.cpp
    )
    target_include_directories(cpp_test_coupled_solver PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_features(cpp_test_coupled_solver PRIVATE cxx_std_17)
    add_test(NAME cpp_coupled_solver COMMAND cpp_test_coupled_solver)

    add_executable(cpp_test_attitude_solver
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/solver/test_attitude_solver.cpp"
        solver/attitude_solver.cpp
    )
    target_link_libraries(cpp_test_attitude_solver PRIVATE separate_propagation_native)
    target_include_directories(cpp_test_attitude_solver PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_features(cpp_test_attitude_solver PRIVATE cxx_std_17)
    add_test(NAME cpp_attitude_solver COMMAND cpp_test_attitude_solver)

    add_executable(cpp_test_orbital_solver
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/solver/test_orbital_solver.cpp"
    )
    target_include_directories(cpp_test_orbital_solver PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_features(cpp_test_orbital_solver PRIVATE cxx_std_17)
    add_test(NAME cpp_orbital_solver COMMAND cpp_test_orbital_solver)

    add_executable(cpp_test_keplerian_orbit_propagator
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/test_keplerian_orbit_propagator.cpp"
        propagation/orbital_propagators/keplerian_orbit_propagator.cpp)
    target_link_libraries(cpp_test_keplerian_orbit_propagator PRIVATE Eigen3::Eigen)
    target_include_directories(cpp_test_keplerian_orbit_propagator PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME cpp_keplerian_orbit_propagator COMMAND cpp_test_keplerian_orbit_propagator)

    add_executable(cpp_test_reference_attitude_propagator
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/attitude_propagators/test_reference_attitude_propagator.cpp")
    target_link_libraries(cpp_test_reference_attitude_propagator PRIVATE Eigen3::Eigen)
    target_include_directories(cpp_test_reference_attitude_propagator PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME cpp_reference_attitude_propagator COMMAND cpp_test_reference_attitude_propagator)

    add_executable(cpp_test_bias
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/bias/test_bias.cpp"
        bias/bias.cpp
        helpers/random/philox.cpp
    )
    target_include_directories(cpp_test_bias PRIVATE bias)
    add_test(NAME cpp_bias COMMAND cpp_test_bias)

    add_library(dynamics_native_test_core STATIC
        dynamics/body_fixed_force_model/body_fixed.cpp
        dynamics/constant_torque_model/constant.cpp
        helpers/random/philox.cpp
        dynamics/drag_model/projected_area.cpp
        dynamics/drag_model/sentman.cpp
        dynamics/gravity_gradient_model/static.cpp
        dynamics/residual_dipole_model/static.cpp
        dynamics/srp_model/projected_area.cpp
        dynamics/third_body_model/lunisolar.cpp
        dynamics/zonal_model/zonal.cpp
        dynamics/_geometry.cpp
        environment/gravity/j_gravity_model.cpp
    )
    target_compile_features(dynamics_native_test_core PUBLIC cxx_std_17)
    target_include_directories(dynamics_native_test_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(dynamics_native_test_core PUBLIC Eigen3::Eigen)
    add_executable(cpp_test_dynamics_drag_model_sentman
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/dynamics/drag_model/test_sentman.cpp")
    target_include_directories(cpp_test_dynamics_drag_model_sentman PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/dynamics")
    target_link_libraries(cpp_test_dynamics_drag_model_sentman PRIVATE dynamics_native_test_core)
    add_test(NAME cpp_dynamics_drag_model_sentman COMMAND cpp_test_dynamics_drag_model_sentman)
    foreach(component drag_model gravity_gradient_model residual_dipole_model srp_model third_body_model zonal_model)
        add_executable(cpp_test_dynamics_${component}
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/dynamics/${component}/test_$<IF:$<STREQUAL:${component},gravity_gradient_model>,static,$<IF:$<STREQUAL:${component},residual_dipole_model>,static,$<IF:$<STREQUAL:${component},third_body_model>,lunisolar,$<IF:$<STREQUAL:${component},zonal_model>,zonal,projected_area>>>>.cpp")
        target_include_directories(cpp_test_dynamics_${component} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/dynamics")
        target_link_libraries(cpp_test_dynamics_${component} PRIVATE dynamics_native_test_core)
        add_test(NAME cpp_dynamics_${component} COMMAND cpp_test_dynamics_${component})
    endforeach()
    foreach(component constant_torque_model body_fixed_force_model)
        add_executable(cpp_test_dynamics_${component}
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/dynamics/${component}/test_$<IF:$<STREQUAL:${component},constant_torque_model>,constant,body_fixed>.cpp")
        target_include_directories(cpp_test_dynamics_${component} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/dynamics")
        target_link_libraries(cpp_test_dynamics_${component} PRIVATE dynamics_native_test_core)
        add_test(NAME cpp_dynamics_${component} COMMAND cpp_test_dynamics_${component})
    endforeach()
    add_library(environment_native_test_core STATIC
        environment/environment.cpp
        environment/native_models.cpp
        environment/atmosphere/atmospheric_model.cpp
        environment/atmosphere/SMAD/smad.cpp
        environment/atmosphere/NRMLSISE00/nrlmsise00.cpp
        environment/atmosphere/space_weather/space_weather.cpp
        environment/atmosphere/NRMLSISE00/_nrlmsise00_core.cpp
        environment/atmosphere/NRMLSISE00/_nrlmsise00_data.cpp
        environment/atmosphere/NRMLSISE00/nrlmsise00_core.c
        environment/ephemeris/de421/de421.cpp
        environment/star_catalogue/star_catalogue.cpp
        environment/ephemeris/ephemeris_model.cpp
        environment/magnetic_field_model/magnetic_field_model.cpp
        environment/magnetic_field_model/_spherical_harmonics.cpp
        environment/magnetic_field_model/igrf14/igrf14.cpp
        environment/magnetic_field_model/chaos8/chaos8.cpp
        environment/magnetic_field_model/wmm/wmm.cpp
        environment/gravity/j_gravity_model.cpp
        environment/planetary_body/planetary_body.cpp
        environment/planetary_body/earth.cpp
        environment/gravity/j2.cpp
        environment/gravity/j3.cpp
        environment/gravity/j4.cpp
        environment/gravity/j5.cpp
        environment/gravity/j6.cpp
        helpers/math/frames/frames.cpp
        helpers/math/frames/conversions.cpp
        helpers/math/time/conversions.cpp
    )
    target_compile_features(environment_native_test_core PUBLIC cxx_std_17)
    target_include_directories(environment_native_test_core PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        environment helpers/math helpers/math/frames helpers/math/time
        environment/atmosphere/NRMLSISE00
    )
    target_link_libraries(environment_native_test_core PUBLIC Eigen3::Eigen)
    add_executable(cpp_test_environment_environment
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/environment/test_environment.cpp"
    )
    target_link_libraries(cpp_test_environment_environment PRIVATE environment_native_test_core)
    add_test(NAME cpp_environment_environment COMMAND cpp_test_environment_environment)
    set(environment_test_cases
        atmosphere
        smad
        space_weather
        de421
        star_catalogue
        j2 j3 j4 j5 j6 gravity_invalid_inputs
        igrf14 chaos8 wmm shc
    )
    foreach(component IN LISTS environment_test_cases)
        if(component STREQUAL "atmosphere" OR component STREQUAL "space_weather" OR component STREQUAL "smad")
            set(test_source "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/environment/atmosphere/test_${component}.cpp")
        elseif(component STREQUAL "de421")
            set(test_source "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/environment/ephemeris/test_de421.cpp")
        elseif(component STREQUAL "star_catalogue")
            set(test_source "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/environment/star_catalogue/test_star_catalogue.cpp")
        elseif(component MATCHES "^j[2-6]$")
            set(test_source "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/environment/gravity/test_${component}.cpp")
        elseif(component STREQUAL "gravity_invalid_inputs")
            set(test_source "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/environment/gravity/test_invalid_inputs.cpp")
        elseif(component STREQUAL "shc")
            set(test_source "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/environment/magnetic_field_model/test_shc.cpp")
        else()
            set(test_source "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/environment/magnetic_field_model/test_${component}.cpp")
        endif()
        add_executable(cpp_test_environment_${component} "${test_source}")
        target_include_directories(cpp_test_environment_${component} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/environment"
        )
        target_link_libraries(cpp_test_environment_${component} PRIVATE environment_native_test_core)
        if(component STREQUAL "space_weather")
            target_compile_definitions(cpp_test_environment_${component} PRIVATE
                GENADCS_SPACE_WEATHER_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/space_weather")
        endif()
        add_test(NAME cpp_environment_${component} COMMAND cpp_test_environment_${component})
    endforeach()
    foreach(component satellite_geometry satellite_panel)
        add_executable(cpp_test_${component}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/satellite_geometry/test_${component}.cpp
            hardware/satellite_geometry/${component}.cpp
        )
        if(component STREQUAL "satellite_geometry")
            target_sources(cpp_test_${component} PRIVATE hardware/satellite_geometry/satellite_panel.cpp)
        endif()
        target_include_directories(cpp_test_${component} PRIVATE hardware/satellite_geometry)
        add_test(NAME cpp_${component} COMMAND cpp_test_${component})
    endforeach()
    add_executable(cpp_test_satellite
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/test_satellite.cpp"
        hardware/satellite.cpp
        hardware/satellite_geometry/satellite_geometry.cpp
        hardware/satellite_geometry/satellite_panel.cpp
    )
    target_include_directories(cpp_test_satellite PRIVATE hardware)
    add_test(NAME cpp_satellite COMMAND cpp_test_satellite)
    foreach(component adcs_subsystem magnetorquer reaction_wheel gyroscope magnetometer accelerometer coarse_sun_sensor autonomous_star_tracker fine_sun_sensor fine_earth_sensor gnss)
        if(component STREQUAL "gyroscope" OR component STREQUAL "magnetometer" OR component STREQUAL "accelerometer" OR component STREQUAL "coarse_sun_sensor" OR component STREQUAL "autonomous_star_tracker" OR component STREQUAL "fine_sun_sensor" OR component STREQUAL "fine_earth_sensor" OR component STREQUAL "gnss")
            set(test_source "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem/sensors/test_${component}.cpp")
        else()
            set(test_source "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem/test_${component}.cpp")
        endif()
        add_executable(cpp_test_${component}
            "${test_source}"
        )
        if(component STREQUAL "adcs_subsystem")
            target_sources(cpp_test_${component} PRIVATE
                hardware/ADCS_subsystem/adcs_subsystem.cpp
                hardware/ADCS_subsystem/actuators/reaction_wheel.cpp
                hardware/ADCS_subsystem/actuators/magnetorquer.cpp
                hardware/ADCS_subsystem/actuators/thruster.cpp
            )
            target_include_directories(cpp_test_${component} PRIVATE hardware/ADCS_subsystem hardware/ADCS_subsystem/actuators)
        endif()
        if(component STREQUAL "magnetorquer")
            target_sources(cpp_test_${component} PRIVATE hardware/ADCS_subsystem/actuators/magnetorquer.cpp)
            target_include_directories(cpp_test_${component} PRIVATE hardware/ADCS_subsystem/actuators)
        endif()
        if(component STREQUAL "reaction_wheel")
            target_sources(cpp_test_${component} PRIVATE hardware/ADCS_subsystem/actuators/reaction_wheel.cpp)
            target_include_directories(cpp_test_${component} PRIVATE hardware/ADCS_subsystem/actuators)
        endif()
        if(component STREQUAL "coarse_sun_sensor" OR component STREQUAL "autonomous_star_tracker" OR component STREQUAL "magnetometer" OR component STREQUAL "accelerometer" OR component STREQUAL "fine_sun_sensor" OR component STREQUAL "fine_earth_sensor" OR component STREQUAL "gyroscope" OR component STREQUAL "gnss")
            target_sources(cpp_test_${component} PRIVATE
                hardware/ADCS_subsystem/sensors/kernels.cpp
                helpers/math/rotations/sensor_kernels.cpp
                bias/bias.cpp
            )
            target_include_directories(cpp_test_${component} PRIVATE
                hardware/ADCS_subsystem/sensors helpers/math/rotations
            )
            target_link_libraries(cpp_test_${component} PRIVATE Eigen3::Eigen)
            if(component STREQUAL "fine_sun_sensor")
                target_sources(cpp_test_${component} PRIVATE
                    hardware/ADCS_subsystem/sensors/fine_sun_sensor.cpp
                    helpers/random/philox.cpp
                )
                target_include_directories(cpp_test_${component} PRIVATE helpers/random)
            endif()
            if(component STREQUAL "coarse_sun_sensor")
                target_sources(cpp_test_${component} PRIVATE
                    hardware/ADCS_subsystem/sensors/coarse_sun_sensor.cpp
                    helpers/random/philox.cpp
                )
                target_include_directories(cpp_test_${component} PRIVATE helpers/random)
            endif()
            if(component STREQUAL "autonomous_star_tracker")
                target_sources(cpp_test_${component} PRIVATE
                    hardware/ADCS_subsystem/sensors/autonomous_star_tracker.cpp
                    environment/star_catalogue/star_catalogue.cpp
                    helpers/random/philox.cpp
                )
                target_include_directories(cpp_test_${component} PRIVATE helpers/random)
            endif()
            if(component STREQUAL "magnetometer")
                target_sources(cpp_test_${component} PRIVATE
                    hardware/ADCS_subsystem/sensors/magnetometer.cpp
                    helpers/random/philox.cpp
                )
                target_include_directories(cpp_test_${component} PRIVATE helpers/random)
            endif()
            if(component STREQUAL "gyroscope")
                target_sources(cpp_test_${component} PRIVATE
                    hardware/ADCS_subsystem/sensors/gyroscope.cpp
                    helpers/random/philox.cpp
                )
                target_include_directories(cpp_test_${component} PRIVATE helpers/random)
            endif()
            if(component STREQUAL "accelerometer")
                target_sources(cpp_test_${component} PRIVATE
                    hardware/ADCS_subsystem/sensors/accelerometer.cpp
                    helpers/random/philox.cpp
                )
                target_include_directories(cpp_test_${component} PRIVATE helpers/random)
            endif()
            if(component STREQUAL "fine_earth_sensor")
                target_sources(cpp_test_${component} PRIVATE
                    hardware/ADCS_subsystem/sensors/fine_sun_sensor.cpp
                    helpers/random/philox.cpp
                )
                target_include_directories(cpp_test_${component} PRIVATE helpers/random)
            endif()
            if(component STREQUAL "gnss")
                target_sources(cpp_test_${component} PRIVATE
                    hardware/ADCS_subsystem/sensors/gnss.cpp
                    helpers/random/philox.cpp
                )
                target_include_directories(cpp_test_${component} PRIVATE helpers/random)
            endif()
        endif()
        if(NOT component STREQUAL "effects" AND NOT component STREQUAL "fine_earth_sensor" AND NOT component STREQUAL "coarse_sun_sensor" AND NOT component STREQUAL "autonomous_star_tracker" AND NOT component STREQUAL "fine_sun_sensor" AND NOT component STREQUAL "magnetometer" AND NOT component STREQUAL "accelerometer" AND NOT component STREQUAL "gyroscope" AND NOT component STREQUAL "reaction_wheel" AND NOT component STREQUAL "magnetorquer" AND NOT component STREQUAL "gnss")
            target_compile_definitions(cpp_test_${component} PRIVATE
                GENADCS_PYTHON_SITE_PACKAGES="${GENADCS_PYTHON_SITE_PACKAGES}"
                GENADCS_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/../../.."
            )
        endif()
    endforeach()
    foreach(component derivatives dynamics vector matrix_exponential)
        add_executable(cpp_test_math_${component}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/helpers/math/test_${component}.cpp
            helpers/math/${component}.cpp
        )
        if(component STREQUAL "derivatives")
            target_sources(cpp_test_math_${component} PRIVATE
                helpers/math/vector.cpp
                helpers/math/rotations/quaternion/algebra.cpp
                helpers/math/rotations/quaternion/conversions.cpp
            )
            target_include_directories(cpp_test_math_${component} PRIVATE helpers/math/rotations)
        endif()
        target_link_libraries(cpp_test_math_${component} PRIVATE Eigen3::Eigen)
        target_include_directories(cpp_test_math_${component} PRIVATE helpers/math helpers/math/rotations)
        if(component STREQUAL "derivatives")
            # GCC 15 reports Eigen's AVX load for fixed-size Vector3d expressions
            # as an array-bounds error under -Werror. This small test executable
            # does not need Eigen packetization, so keep the compiler diagnostic
            # out without weakening warnings for the rest of the C++ build.
            target_compile_definitions(cpp_test_math_${component} PRIVATE EIGEN_DONT_VECTORIZE)
        endif()
        add_test(NAME cpp_math_${component} COMMAND cpp_test_math_${component})
    endforeach()
    add_executable(cpp_test_math_attitude_math
        ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/helpers/math/test_attitude_math.cpp)
    target_link_libraries(cpp_test_math_attitude_math PRIVATE Eigen3::Eigen)
    target_include_directories(cpp_test_math_attitude_math PRIVATE helpers/math/rotations)
    add_test(NAME cpp_math_attitude_math COMMAND cpp_test_math_attitude_math)
    add_library(state_native_core STATIC
        state/attitude_state.cpp
        state/internal_state.cpp
        state/orbital_state.cpp
        state/state.cpp
        propagation/orbital_propagators/sgp4_orbit_propagator.cpp
        propagation/orbital_propagators/tle.cpp
        helpers/math/frames/frames.cpp
        helpers/math/frames/conversions.cpp
        helpers/math/time/conversions.cpp
    )
    target_compile_features(state_native_core PUBLIC cxx_std_17)
    target_include_directories(state_native_core PUBLIC state)
    target_link_libraries(state_native_core PUBLIC Eigen3::Eigen)
    set_target_properties(state_native_core PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON)
    foreach(component attitude_state internal_state orbital_state state)
        add_executable(cpp_test_${component}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/state/test_${component}.cpp
        )
        target_link_libraries(cpp_test_${component} PRIVATE state_native_core)
        if(component STREQUAL "orbital_state")
            target_link_libraries(cpp_test_${component} PRIVATE environment_native_test_core)
        endif()
        set_target_properties(cpp_test_${component} PROPERTIES
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON)
        add_test(NAME cpp_${component} COMMAND cpp_test_${component})
    endforeach()
    add_library(rotations_native_core STATIC
        helpers/math/rotations/_parameter_base.cpp
        helpers/math/rotations/quaternion/algebra.cpp
        helpers/math/rotations/quaternion/conversions.cpp
        helpers/math/rotations/quaternion/interpolation.cpp
        helpers/math/rotations/quaternion/quaternion.cpp
        helpers/math/rotations/dcm/kernels.cpp
        helpers/math/rotations/dcm/dcm.cpp
        helpers/math/rotations/mrp/kernels.cpp
        helpers/math/rotations/mrp/modified_rodrigues_parameters.cpp
        helpers/math/rotations/rodrigues/kernels.cpp
        helpers/math/rotations/rodrigues/rodrigues_parameters.cpp
    )
    target_include_directories(rotations_native_core PUBLIC helpers/math/rotations)
    target_link_libraries(rotations_native_core PUBLIC Eigen3::Eigen)
    foreach(component dcm quaternion mrp rodrigues)
        add_executable(cpp_test_rotations_${component}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/helpers/math/rotations/${component}/test_${component}.cpp
        )
        target_link_libraries(cpp_test_rotations_${component} PRIVATE rotations_native_core)
        add_test(NAME cpp_rotations_${component} COMMAND cpp_test_rotations_${component})
    endforeach()
    add_executable(cpp_test_time_conversions
        ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/helpers/math/time/test_conversions.cpp
        helpers/math/time/conversions.cpp
    )
    target_include_directories(cpp_test_time_conversions PRIVATE helpers/math/time)
    add_test(NAME cpp_time_conversions COMMAND cpp_test_time_conversions)
    add_library(frames_native_core STATIC
        helpers/math/frames/frames.cpp
        helpers/math/frames/conversions.cpp
    )
    target_compile_features(frames_native_core PUBLIC cxx_std_17)
    target_include_directories(frames_native_core PUBLIC helpers/math/frames)
    target_link_libraries(frames_native_core PUBLIC Eigen3::Eigen)
    foreach(component frames conversions)
        add_executable(cpp_test_frames_${component}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/helpers/math/frames/test_${component}.cpp
        )
        target_link_libraries(cpp_test_frames_${component} PRIVATE frames_native_core)
        add_test(NAME cpp_frames_${component} COMMAND cpp_test_frames_${component})
    endforeach()
    add_executable(cpp_test_random_philox
        ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/helpers/random/test_philox.cpp
        helpers/random/philox.cpp
    )
    target_include_directories(cpp_test_random_philox PRIVATE helpers/random)
    add_test(NAME cpp_random_philox COMMAND cpp_test_random_philox)
endif()

# MSVC link-time code generation is costly for the many CI extension modules.
# Keep normal Release optimization and omit pybind11's optional LTO on Windows.
set(GENADCS_PYBIND_OPTIONS)
if(MSVC)
    list(APPEND GENADCS_PYBIND_OPTIONS NO_EXTRAS)
endif()

pybind11_add_module(_bias ${GENADCS_PYBIND_OPTIONS}
    bias/bias_py.cpp
    bias/bias.cpp
    helpers/random/philox.cpp
)
target_compile_features(_bias PRIVATE cxx_std_17)
set_target_properties(_bias PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/bias")

file(GLOB_RECURSE STATE_PYBIND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/state/*_py.cpp")

pybind11_add_module(_state ${GENADCS_PYBIND_OPTIONS}
    ${STATE_PYBIND_SOURCES}
    state/state.cpp
    state/attitude_state.cpp
    state/internal_state.cpp
    state/orbital_state.cpp
    propagation/orbital_propagators/sgp4_orbit_propagator.cpp
    propagation/orbital_propagators/tle.cpp
    helpers/math/frames/frames.cpp
    helpers/math/frames/conversions.cpp
    helpers/math/time/conversions.cpp
)
target_compile_features(_state PRIVATE cxx_std_17)
target_link_libraries(_state PRIVATE Eigen3::Eigen)
target_include_directories(_state PRIVATE state)
set_target_properties(_state PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}")

file(GLOB_RECURSE FRAMES_PYBIND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/helpers/math/frames/*_py.cpp"
)

pybind11_add_module(_frames ${GENADCS_PYBIND_OPTIONS}
    ${FRAMES_PYBIND_SOURCES}
    helpers/math/frames/frames.cpp
    helpers/math/frames/conversions.cpp
)
target_compile_features(_frames PRIVATE cxx_std_17)
target_link_libraries(_frames PRIVATE Eigen3::Eigen)
target_include_directories(_frames PRIVATE helpers/math/frames)
set_target_properties(_frames PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/helpers/math/frames")

file(GLOB_RECURSE HELPERS_PYBIND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/helpers/math/*_py.cpp")
list(FILTER HELPERS_PYBIND_SOURCES EXCLUDE REGEX "/frames/|/sensor_kernels_py[.]cpp$")
pybind11_add_module(_helpers ${GENADCS_PYBIND_OPTIONS}
    ${HELPERS_PYBIND_SOURCES}
    helpers/math/vector.cpp
    helpers/math/derivatives.cpp
    helpers/math/dynamics.cpp
    helpers/math/rotations/_parameter_base.cpp
    helpers/math/rotations/quaternion/algebra.cpp
    helpers/math/rotations/quaternion/conversions.cpp
    helpers/math/rotations/quaternion/interpolation.cpp
    helpers/math/rotations/quaternion/quaternion.cpp
    helpers/math/rotations/dcm/kernels.cpp
    helpers/math/rotations/dcm/dcm.cpp
    helpers/math/rotations/mrp/kernels.cpp
    helpers/math/rotations/mrp/modified_rodrigues_parameters.cpp
    helpers/math/rotations/rodrigues/kernels.cpp
    helpers/math/rotations/rodrigues/rodrigues_parameters.cpp
    helpers/math/time/conversions.cpp
)
target_compile_features(_helpers PRIVATE cxx_std_17)
target_link_libraries(_helpers PRIVATE Eigen3::Eigen)
target_include_directories(_helpers PRIVATE helpers/math)
set_target_properties(_helpers PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/helpers/math")

add_library(goals_native_core STATIC
    hardware/ADCS_subsystem/goals/goal.cpp
    hardware/ADCS_subsystem/goals/_orbit_goal.cpp
    hardware/ADCS_subsystem/goals/_bfield_goal.cpp
    hardware/ADCS_subsystem/goals/no_goal.cpp
    hardware/ADCS_subsystem/goals/quaternion_goal.cpp
    hardware/ADCS_subsystem/goals/angular_rate_goal.cpp
    hardware/ADCS_subsystem/goals/vector_goal.cpp
    hardware/ADCS_subsystem/goals/two_vector_goal.cpp
    hardware/ADCS_subsystem/goals/coordinate_goal.cpp
    hardware/ADCS_subsystem/goals/coordinate_fmc_goal.cpp
    propagation/orbital_propagators/keplerian_orbit_propagator.cpp
    helpers/math/rotations/quaternion/conversions.cpp
    helpers/math/rotations/quaternion/algebra.cpp
    helpers/math/vector.cpp
    helpers/math/frames/conversions.cpp
    helpers/math/frames/frames.cpp
    helpers/math/time/conversions.cpp
    environment/ephemeris/de421/de421.cpp
    environment/native_models.cpp
    environment/magnetic_field_model/_spherical_harmonics.cpp
)
target_compile_features(goals_native_core PUBLIC cxx_std_17)
target_include_directories(goals_native_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    environment
    helpers/math
    helpers/math/frames
)
target_link_libraries(goals_native_core PUBLIC Eigen3::Eigen)
set_target_properties(goals_native_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
    add_executable(cpp_test_goals
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem/goals/test_goals.cpp"
    )
    target_include_directories(cpp_test_goals PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem"
    )
    target_link_libraries(cpp_test_goals PRIVATE goals_native_core)
    add_test(NAME cpp_goals COMMAND cpp_test_goals)

    add_executable(cpp_test_bfield_goals
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem/goals/test_bfield_goals.cpp"
        hardware/ADCS_subsystem/state_machine.cpp
    )
    target_include_directories(cpp_test_bfield_goals PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem"
    )
    target_link_libraries(cpp_test_bfield_goals PRIVATE goals_native_core controllers_native_core)
    add_test(NAME cpp_bfield_goals COMMAND cpp_test_bfield_goals)
endif()

add_library(controllers_native_core STATIC
    hardware/ADCS_subsystem/controllers/controller.cpp
    hardware/ADCS_subsystem/controllers/bdot.cpp
    hardware/ADCS_subsystem/controllers/bcross.cpp
    hardware/ADCS_subsystem/controllers/lovera.cpp
    hardware/ADCS_subsystem/controllers/magspin.cpp
    hardware/ADCS_subsystem/controllers/wisniewski.cpp
    hardware/ADCS_subsystem/controllers/wisniewski_pd.cpp
    hardware/ADCS_subsystem/controllers/attitude_controller.cpp
    hardware/ADCS_subsystem/controllers/runtime.cpp
    hardware/ADCS_subsystem/controllers/feedforward/passthrough.cpp
    hardware/ADCS_subsystem/controllers/feedback/feedback.cpp
    hardware/ADCS_subsystem/controllers/feedback/mrpfeedbacklinearization.cpp
    hardware/ADCS_subsystem/controllers/feedback/quaternionpd.cpp
    hardware/ADCS_subsystem/controllers/desaturation/hoganschaubdesaturation.cpp
    hardware/ADCS_subsystem/controllers/allocator/allocator.cpp
    hardware/ADCS_subsystem/controllers/allocator/l2allocator.cpp
    hardware/ADCS_subsystem/controllers/allocator/linftyallocator.cpp
    hardware/ADCS_subsystem/controllers/allocator/lpallocator.cpp
    hardware/ADCS_subsystem/controllers/allocator/qpallocator.cpp
    helpers/math/rotations/quaternion/conversions.cpp
    helpers/math/rotations/quaternion/algebra.cpp
    helpers/math/vector.cpp
)
target_compile_features(controllers_native_core PUBLIC cxx_std_17)
# Python (Numba) and Rust never fuse a*b + c into an fma; GCC and Clang may. The QP
# allocator's effort term amplifies such last-bit differences in A into different
# commands, so build it without contraction to match the other backends.
# The feedback error also needs separately rounded products. An FMA can
# give an exact half-turn a small signed scalar and reverse the torque.
# Wheel encoder rounding at half a count likewise depends on separate
# products for drift, gain and noise.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    set_source_files_properties(
        hardware/ADCS_subsystem/controllers/allocator/qpallocator.cpp
        hardware/ADCS_subsystem/controllers/controller.cpp
        hardware/ADCS_subsystem/sensors/wheel_speed.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
target_include_directories(controllers_native_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    helpers/math
)
target_link_libraries(controllers_native_core PUBLIC Eigen3::Eigen)
set_target_properties(controllers_native_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
    foreach(ctrl_test
        test_bdot
        test_bcross
        test_lovera
        test_magspin
        test_wisniewski
        test_wisniewski_pd
        test_attitudecontroller
        feedforward/test_passthrough
        feedback/test_mrpfeedbacklinearization
        feedback/test_quaternionpd
        desaturation/test_hoganschaubdesaturation
        allocators/test_l2allocator
        allocators/test_linftyallocator
        allocators/test_lpallocator
        allocators/test_qpallocator
        allocators/test_allocator_sizes
    )
        string(REPLACE "/" "_" ctrl_test_name "${ctrl_test}")
        add_executable(cpp_controllers_${ctrl_test_name}
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem/controllers/${ctrl_test}.cpp"
        )
        target_include_directories(cpp_controllers_${ctrl_test_name} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem"
        )
        target_link_libraries(cpp_controllers_${ctrl_test_name} PRIVATE controllers_native_core)
        if(ctrl_test STREQUAL "test_magspin")
            target_sources(cpp_controllers_${ctrl_test_name} PRIVATE hardware/ADCS_subsystem/state_machine.cpp)
            target_link_libraries(cpp_controllers_${ctrl_test_name} PRIVATE goals_native_core)
        endif()
        add_test(NAME cpp_controllers_${ctrl_test_name} COMMAND cpp_controllers_${ctrl_test_name})
    endforeach()
endif()

file(GLOB_RECURSE ADCS_SUBSYSTEM_PYBIND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/hardware/ADCS_subsystem/*_py.cpp")

pybind11_add_module(_adcs_subsystem ${GENADCS_PYBIND_OPTIONS}
    ${ADCS_SUBSYSTEM_PYBIND_SOURCES}
    hardware/ADCS_subsystem/adcs_subsystem.cpp
    hardware/ADCS_subsystem/state_machine.cpp
    hardware/ADCS_subsystem/actuators/magnetorquer.cpp
    hardware/ADCS_subsystem/actuators/reaction_wheel.cpp
    hardware/ADCS_subsystem/actuators/thruster.cpp
    hardware/ADCS_subsystem/sensors/gyroscope.cpp
    hardware/ADCS_subsystem/sensors/magnetometer.cpp
    hardware/ADCS_subsystem/sensors/kernels.cpp
    hardware/ADCS_subsystem/sensors/accelerometer.cpp
    hardware/ADCS_subsystem/sensors/coarse_sun_sensor.cpp
    hardware/ADCS_subsystem/sensors/autonomous_star_tracker.cpp
    environment/star_catalogue/star_catalogue.cpp
    hardware/ADCS_subsystem/sensors/fine_sun_sensor.cpp
    hardware/ADCS_subsystem/sensors/gnss.cpp
    bias/bias.cpp
    environment/magnetic_field_model/igrf14/igrf14.cpp
    environment/magnetic_field_model/chaos8/chaos8.cpp
    environment/magnetic_field_model/wmm/wmm.cpp
    helpers/math/rotations/sensor_kernels.cpp
    helpers/math/rotations/sensor_kernels_py.cpp
    helpers/random/philox.cpp
    helpers/random/philox_py.cpp
)
target_compile_features(_adcs_subsystem PRIVATE cxx_std_17)
target_link_libraries(_adcs_subsystem PRIVATE Eigen3::Eigen)
target_link_libraries(_adcs_subsystem PRIVATE attitude_estimator_native orbit_estimator_native goals_native_core controllers_native_core)
target_include_directories(_adcs_subsystem PRIVATE hardware/ADCS_subsystem hardware/ADCS_subsystem/actuators hardware/ADCS_subsystem/sensors helpers/random helpers/math/rotations)
set_target_properties(_adcs_subsystem PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/hardware/ADCS_subsystem")

add_library(obc_subsystem_native_core STATIC
    hardware/OBC_subsystem/fdir.cpp
    hardware/OBC_subsystem/state_machine.cpp
    hardware/OBC_subsystem/obc_subsystem.cpp
    hardware/OBC_subsystem/runtime.cpp
)
target_compile_features(obc_subsystem_native_core PUBLIC cxx_std_17)
target_include_directories(obc_subsystem_native_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    helpers/math
    helpers/math/frames
)
target_link_libraries(obc_subsystem_native_core PUBLIC Eigen3::Eigen goals_native_core)
set_target_properties(obc_subsystem_native_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

pybind11_add_module(_obc_subsystem ${GENADCS_PYBIND_OPTIONS}
    hardware/OBC_subsystem/obc_py.cpp
)
target_compile_features(_obc_subsystem PRIVATE cxx_std_17)
target_link_libraries(_obc_subsystem PRIVATE obc_subsystem_native_core)
set_target_properties(_obc_subsystem PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/hardware/OBC_subsystem")

if(BUILD_TESTING)
    add_executable(cpp_test_obc_and_adcs_state_machine
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/OBC_subsystem/test_obc_and_adcs_state_machine.cpp"
    )
    target_include_directories(cpp_test_obc_and_adcs_state_machine PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem"
    )
    target_link_libraries(cpp_test_obc_and_adcs_state_machine PRIVATE obc_subsystem_native_core)
    add_test(NAME cpp_obc_and_adcs_state_machine COMMAND cpp_test_obc_and_adcs_state_machine)
    add_executable(cpp_test_obc_conditions
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/OBC_subsystem/test_obc_conditions.cpp"
    )
    target_include_directories(cpp_test_obc_conditions PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem"
    )
    target_link_libraries(cpp_test_obc_conditions PRIVATE obc_subsystem_native_core)
    add_test(NAME cpp_obc_conditions COMMAND cpp_test_obc_conditions)
    add_executable(cpp_test_obc_timed_transitions
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/OBC_subsystem/test_obc_timed_transitions.cpp"
    )
    target_include_directories(cpp_test_obc_timed_transitions PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem"
    )
    target_link_libraries(cpp_test_obc_timed_transitions PRIVATE obc_subsystem_native_core)
    add_test(NAME cpp_obc_timed_transitions COMMAND cpp_test_obc_timed_transitions)
    add_executable(cpp_test_adcs_state_machine
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem/test_adcs_state_machine.cpp"
        hardware/ADCS_subsystem/state_machine.cpp
    )
    target_include_directories(cpp_test_adcs_state_machine PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem"
    )
    target_link_libraries(cpp_test_adcs_state_machine PRIVATE goals_native_core controllers_native_core)
    add_test(NAME cpp_adcs_state_machine COMMAND cpp_test_adcs_state_machine)
endif()

file(GLOB_RECURSE SATELLITE_GEOMETRY_PYBIND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/hardware/satellite_geometry/*_py.cpp")

pybind11_add_module(_satellite_geometry ${GENADCS_PYBIND_OPTIONS}
    ${SATELLITE_GEOMETRY_PYBIND_SOURCES}
    hardware/satellite_geometry/satellite_geometry.cpp
    hardware/satellite_geometry/satellite_panel.cpp
)
target_compile_features(_satellite_geometry PRIVATE cxx_std_17)
target_include_directories(_satellite_geometry PRIVATE hardware/satellite_geometry)
set_target_properties(_satellite_geometry PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/hardware/satellite_geometry")
if(BUILD_TESTING)
    foreach(component adcs_subsystem magnetorquer reaction_wheel gyroscope magnetometer accelerometer coarse_sun_sensor autonomous_star_tracker fine_sun_sensor fine_earth_sensor gnss)
        if(component STREQUAL "coarse_sun_sensor" OR component STREQUAL "autonomous_star_tracker" OR component STREQUAL "magnetometer" OR component STREQUAL "accelerometer" OR component STREQUAL "gyroscope" OR component STREQUAL "magnetorquer" OR component STREQUAL "gnss")
            add_test(NAME cpp_${component} COMMAND cpp_test_${component})
        elseif(component STREQUAL "reaction_wheel")
            add_test(NAME cpp_${component} COMMAND cpp_test_${component})
        elseif(component STREQUAL "adcs_subsystem")
            add_test(NAME cpp_${component} COMMAND cpp_test_${component})
        elseif(NOT component STREQUAL "effects" AND NOT component STREQUAL "fine_earth_sensor" AND NOT component STREQUAL "fine_sun_sensor" AND NOT component STREQUAL "accelerometer")
            add_dependencies(cpp_test_${component} _adcs_subsystem)
            add_test(NAME cpp_${component}
                COMMAND cpp_test_${component} "$<TARGET_FILE:_adcs_subsystem>"
            )
        else()
            add_test(NAME cpp_${component} COMMAND cpp_test_${component})
        endif()
    endforeach()
endif()

file(GLOB_RECURSE ENVIRONMENT_PYBIND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/environment/*_py.cpp")

pybind11_add_module(_environment ${GENADCS_PYBIND_OPTIONS}
    ${ENVIRONMENT_PYBIND_SOURCES}
    environment/native_models.cpp
    environment/atmosphere/NRMLSISE00/nrlmsise00.cpp
    environment/atmosphere/space_weather/space_weather.cpp
    environment/atmosphere/NRMLSISE00/_nrlmsise00_core.cpp
    environment/atmosphere/NRMLSISE00/_nrlmsise00_data.cpp
    environment/ephemeris/de421/de421.cpp
    environment/star_catalogue/star_catalogue.cpp
    environment/ephemeris/ephemeris_model.cpp
    environment/magnetic_field_model/magnetic_field_model.cpp
    environment/magnetic_field_model/_spherical_harmonics.cpp
    environment/magnetic_field_model/igrf14/igrf14.cpp
    environment/magnetic_field_model/chaos8/chaos8.cpp
    environment/magnetic_field_model/wmm/wmm.cpp
    environment/environment.cpp
    environment/planetary_body/planetary_body.cpp
    environment/planetary_body/earth.cpp
    environment/gravity/j_gravity_model.cpp
    environment/gravity/j2.cpp
    environment/gravity/j3.cpp
    environment/gravity/j4.cpp
    environment/gravity/j5.cpp
    environment/gravity/j6.cpp
    environment/atmosphere/atmospheric_model.cpp
    environment/atmosphere/SMAD/smad.cpp
    environment/atmosphere/NRMLSISE00/nrlmsise00_core.c
    helpers/math/frames/frames.cpp
    helpers/math/frames/conversions.cpp
    helpers/math/time/conversions.cpp
)
target_compile_features(_environment PRIVATE cxx_std_17)
target_link_libraries(_environment PRIVATE Eigen3::Eigen)
target_include_directories(_environment PRIVATE environment helpers/math helpers/math/frames helpers/math/time environment/atmosphere/NRMLSISE00)
set_target_properties(_environment PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/environment")

file(GLOB_RECURSE DYNAMICS_PYBIND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/dynamics/*_py.cpp")

pybind11_add_module(_dynamics ${GENADCS_PYBIND_OPTIONS}
    ${DYNAMICS_PYBIND_SOURCES}
    dynamics/_geometry.cpp
    dynamics/drag_model/projected_area.cpp
    dynamics/drag_model/sentman.cpp
    dynamics/srp_model/projected_area.cpp
    dynamics/gravity_gradient_model/static.cpp
    dynamics/residual_dipole_model/static.cpp
    dynamics/constant_torque_model/constant.cpp
    dynamics/body_fixed_force_model/body_fixed.cpp
    dynamics/third_body_model/lunisolar.cpp
    dynamics/zonal_model/zonal.cpp
    environment/gravity/j_gravity_model.cpp
    helpers/random/philox.cpp
)
target_link_libraries(_dynamics PRIVATE Eigen3::Eigen)
set_target_properties(_dynamics PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/dynamics")

file(GLOB_RECURSE CONFIG_PYBIND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/config/*_py.cpp")

pybind11_add_module(_config ${GENADCS_PYBIND_OPTIONS} ${CONFIG_PYBIND_SOURCES} config/simulation_config.cpp)
target_link_libraries(_config PRIVATE Eigen3::Eigen)
set_target_properties(_config PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/config")
if(BUILD_TESTING)
    foreach(component dynamics_config simulation_config)
        add_executable(cpp_test_${component}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/config/test_${component}.cpp
        )
        if(component STREQUAL "dynamics_config")
            target_include_directories(cpp_test_${component} PRIVATE config)
            add_test(NAME cpp_${component} COMMAND cpp_test_${component})
        else()
            target_sources(cpp_test_${component} PRIVATE config/simulation_config.cpp)
            target_include_directories(cpp_test_${component} PRIVATE config)
            add_test(NAME cpp_${component} COMMAND cpp_test_${component})
        endif()
    endforeach()
endif()

file(GLOB_RECURSE COUPLED_PYBIND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/propagation/coupled_propagators/*_py.cpp")

pybind11_add_module(_coupled ${GENADCS_PYBIND_OPTIONS}
    propagation/coupled_propagators/sensor_sampling.cpp
    hardware/ADCS_subsystem/sensors/gyroscope.cpp
    hardware/ADCS_subsystem/sensors/magnetometer.cpp
    hardware/ADCS_subsystem/sensors/accelerometer.cpp
    hardware/ADCS_subsystem/sensors/coarse_sun_sensor.cpp
    hardware/ADCS_subsystem/sensors/fine_sun_sensor.cpp
    hardware/ADCS_subsystem/sensors/autonomous_star_tracker.cpp
    environment/star_catalogue/star_catalogue.cpp
    hardware/ADCS_subsystem/sensors/gnss.cpp
    hardware/ADCS_subsystem/sensors/kernels.cpp
    bias/bias.cpp
    helpers/math/rotations/sensor_kernels.cpp
    helpers/random/philox.cpp
    ${COUPLED_PYBIND_SOURCES}
    propagation/coupled_propagators/_coupled_dynamics.cpp
    propagation/coupled_propagators/coupled_rk4_propagator.cpp
    propagation/coupled_propagators/coupled_dop853_propagator.cpp
    propagation/coupled_propagators/integrate.cpp
    dynamics/_geometry.cpp
    dynamics/drag_model/projected_area.cpp
    dynamics/drag_model/sentman.cpp
    dynamics/srp_model/projected_area.cpp
    dynamics/gravity_gradient_model/static.cpp
    dynamics/residual_dipole_model/static.cpp
    dynamics/constant_torque_model/constant.cpp
    dynamics/body_fixed_force_model/body_fixed.cpp
    dynamics/third_body_model/lunisolar.cpp
    environment/native_models.cpp
    environment/atmosphere/NRMLSISE00/nrlmsise00.cpp
    environment/atmosphere/space_weather/space_weather.cpp
    environment/atmosphere/NRMLSISE00/_nrlmsise00_core.cpp
    environment/atmosphere/NRMLSISE00/_nrlmsise00_data.cpp
    environment/atmosphere/NRMLSISE00/nrlmsise00_core.c
    environment/ephemeris/de421/de421.cpp
    environment/ephemeris/ephemeris_model.cpp
    environment/magnetic_field_model/magnetic_field_model.cpp
    environment/magnetic_field_model/_spherical_harmonics.cpp
    environment/magnetic_field_model/igrf14/igrf14.cpp
    environment/magnetic_field_model/chaos8/chaos8.cpp
    environment/magnetic_field_model/wmm/wmm.cpp
    environment/gravity/j_gravity_model.cpp
    environment/atmosphere/atmospheric_model.cpp
    environment/atmosphere/SMAD/smad.cpp
    helpers/math/frames/frames.cpp
    helpers/math/frames/conversions.cpp
    helpers/math/time/conversions.cpp)
target_link_libraries(_coupled PRIVATE Eigen3::Eigen)
target_include_directories(_coupled PRIVATE helpers/random helpers/math/rotations environment helpers/math helpers/math/frames helpers/math/time environment/atmosphere/NRMLSISE00 hardware/ADCS_subsystem/actuators)
set_target_properties(_coupled PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/propagation/coupled_propagators")

add_library(separate_propagation_native STATIC
    propagation/control_loop.cpp
    hardware/ADCS_subsystem/state_machine.cpp
    propagation/coupled_propagators/integrate.cpp
    propagation/coupled_propagators/coupled_rk4_propagator.cpp
    propagation/coupled_propagators/coupled_dop853_propagator.cpp
    propagation/attitude_propagators/simulation_sampling.cpp
    hardware/ADCS_subsystem/sensors/wheel_speed.cpp
    propagation/coupled_propagators/sensor_sampling.cpp
    hardware/ADCS_subsystem/sensors/gyroscope.cpp
    hardware/ADCS_subsystem/sensors/magnetometer.cpp
    hardware/ADCS_subsystem/sensors/accelerometer.cpp
    hardware/ADCS_subsystem/sensors/coarse_sun_sensor.cpp
    hardware/ADCS_subsystem/sensors/fine_sun_sensor.cpp
    hardware/ADCS_subsystem/sensors/autonomous_star_tracker.cpp
    environment/star_catalogue/star_catalogue.cpp
    hardware/ADCS_subsystem/sensors/gnss.cpp
    hardware/ADCS_subsystem/sensors/kernels.cpp
    bias/bias.cpp
    helpers/math/rotations/sensor_kernels.cpp
    helpers/random/philox.cpp
    propagation/orbital_propagators/keplerian_orbit_propagator.cpp
    propagation/orbital_propagators/sgp4_orbit_propagator.cpp
    propagation/orbital_propagators/tle.cpp
    propagation/attitude_propagators/rk4_attitude_propagator.cpp
    propagation/attitude_propagators/reference_attitude_propagator.cpp
    propagation/uncoupled.cpp
    propagation/coupled_propagators/_coupled_dynamics.cpp
    dynamics/_geometry.cpp
    dynamics/drag_model/projected_area.cpp
    dynamics/drag_model/sentman.cpp
    dynamics/srp_model/projected_area.cpp
    dynamics/gravity_gradient_model/static.cpp
    dynamics/residual_dipole_model/static.cpp
    dynamics/constant_torque_model/constant.cpp
    dynamics/body_fixed_force_model/body_fixed.cpp
    dynamics/third_body_model/lunisolar.cpp
    environment/native_models.cpp
    environment/atmosphere/NRMLSISE00/nrlmsise00.cpp
    environment/atmosphere/space_weather/space_weather.cpp
    environment/atmosphere/NRMLSISE00/_nrlmsise00_core.cpp
    environment/atmosphere/NRMLSISE00/_nrlmsise00_data.cpp
    environment/atmosphere/NRMLSISE00/nrlmsise00_core.c
    environment/ephemeris/de421/de421.cpp
    environment/ephemeris/ephemeris_model.cpp
    environment/magnetic_field_model/magnetic_field_model.cpp
    environment/magnetic_field_model/_spherical_harmonics.cpp
    environment/magnetic_field_model/igrf14/igrf14.cpp
    environment/magnetic_field_model/chaos8/chaos8.cpp
    environment/magnetic_field_model/wmm/wmm.cpp
    environment/gravity/j_gravity_model.cpp
    environment/atmosphere/atmospheric_model.cpp
    environment/atmosphere/SMAD/smad.cpp
    helpers/math/frames/frames.cpp
    helpers/math/frames/conversions.cpp
    helpers/math/time/conversions.cpp
    helpers/math/rotations/quaternion/conversions.cpp
    helpers/math/rotations/quaternion/algebra.cpp)
target_compile_features(separate_propagation_native PUBLIC cxx_std_17)
target_link_libraries(separate_propagation_native PUBLIC Eigen3::Eigen Threads::Threads attitude_estimator_native orbit_estimator_native goals_native_core controllers_native_core obc_subsystem_native_core)
target_include_directories(separate_propagation_native PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}" helpers/random helpers/math/rotations
    environment helpers/math helpers/math/frames helpers/math/time
    environment/atmosphere/NRMLSISE00)
set_target_properties(separate_propagation_native PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
    target_link_libraries(cpp_test_reference_attitude_propagator PRIVATE separate_propagation_native)
    add_executable(cpp_test_rk4_attitude_propagator
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/attitude_propagators/test_rk4_attitude_propagator.cpp")
    target_link_libraries(cpp_test_rk4_attitude_propagator PRIVATE separate_propagation_native)
    add_test(NAME cpp_rk4_attitude_propagator COMMAND cpp_test_rk4_attitude_propagator)
    add_executable(cpp_test_sensor_sampling_noise
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/coupled_propagators/test_sensor_sampling_noise.cpp")
    target_link_libraries(cpp_test_sensor_sampling_noise PRIVATE separate_propagation_native)
    add_test(NAME cpp_sensor_sampling_noise COMMAND cpp_test_sensor_sampling_noise)
    add_executable(cpp_test_uncoupled
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/test_uncoupled.cpp")
    target_link_libraries(cpp_test_uncoupled PRIVATE separate_propagation_native)
    add_test(NAME cpp_uncoupled COMMAND cpp_test_uncoupled)

    add_executable(cpp_test_member_threads
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/test_member_threads.cpp")
    target_include_directories(cpp_test_member_threads PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cpp_test_member_threads PRIVATE Threads::Threads)
    add_test(NAME cpp_member_threads COMMAND cpp_test_member_threads)
    add_executable(cpp_test_sgp4_orbit_propagator
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/test_sgp4_orbit_propagator.cpp")
    target_link_libraries(cpp_test_sgp4_orbit_propagator PRIVATE separate_propagation_native)
    add_test(NAME cpp_sgp4_orbit_propagator COMMAND cpp_test_sgp4_orbit_propagator)
    add_executable(cpp_test_sensor_bias_models
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem/sensors/test_sensor_bias_models.cpp")
    target_link_libraries(cpp_test_sensor_bias_models PRIVATE separate_propagation_native)
    add_test(NAME cpp_sensor_bias_models COMMAND cpp_test_sensor_bias_models)
    add_executable(cpp_test_sensor_sampling_bias
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/coupled_propagators/test_sensor_sampling_bias.cpp")
    target_link_libraries(cpp_test_sensor_sampling_bias PRIVATE separate_propagation_native)
    add_test(NAME cpp_sensor_sampling_bias COMMAND cpp_test_sensor_sampling_bias)
    add_executable(cpp_test_sensor_sampling_earthshine
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/coupled_propagators/test_sensor_sampling_earthshine.cpp")
    target_link_libraries(cpp_test_sensor_sampling_earthshine PRIVATE separate_propagation_native)
    add_test(NAME cpp_sensor_sampling_earthshine COMMAND cpp_test_sensor_sampling_earthshine)
    add_executable(cpp_test_expected_reading_missing
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/coupled_propagators/test_expected_reading_missing.cpp")
    target_link_libraries(cpp_test_expected_reading_missing PRIVATE separate_propagation_native)
    add_test(NAME cpp_expected_reading_missing COMMAND cpp_test_expected_reading_missing)
    add_executable(cpp_test_simulation_sampling_model
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/attitude_propagators/test_simulation_sampling_model.cpp")
    target_link_libraries(cpp_test_simulation_sampling_model PRIVATE separate_propagation_native)
    add_test(NAME cpp_simulation_sampling_model COMMAND cpp_test_simulation_sampling_model)
    add_executable(cpp_test_orbit_sampling
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/attitude_propagators/test_orbit_sampling.cpp")
    target_link_libraries(cpp_test_orbit_sampling PRIVATE separate_propagation_native)
    add_test(NAME cpp_orbit_sampling COMMAND cpp_test_orbit_sampling)
    add_executable(cpp_test_recorded_rows
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/test_recorded_rows.cpp")
    target_link_libraries(cpp_test_recorded_rows PRIVATE separate_propagation_native)
    add_test(NAME cpp_recorded_rows COMMAND cpp_test_recorded_rows)
    add_executable(cpp_test_coupled_smad_drag
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/coupled_propagators/test_coupled_smad_drag.cpp")
    target_link_libraries(cpp_test_coupled_smad_drag PRIVATE separate_propagation_native)
    add_test(NAME cpp_coupled_smad_drag COMMAND cpp_test_coupled_smad_drag)
    add_executable(cpp_test_coupled_rk4_propagator
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/coupled_propagators/test_coupled_rk4_propagator.cpp")
    target_link_libraries(cpp_test_coupled_rk4_propagator PRIVATE separate_propagation_native)
    add_test(NAME cpp_coupled_rk4_propagator COMMAND cpp_test_coupled_rk4_propagator)
    add_executable(cpp_test_coupled_dop853_wheel_saturation
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/coupled_propagators/test_coupled_dop853_wheel_saturation.cpp")
    target_link_libraries(cpp_test_coupled_dop853_wheel_saturation PRIVATE separate_propagation_native)
    add_test(NAME cpp_coupled_dop853_wheel_saturation COMMAND cpp_test_coupled_dop853_wheel_saturation)
    add_executable(cpp_test_coupled_dop853_propagator
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/coupled_propagators/test_coupled_dop853_propagator.cpp")
    target_link_libraries(cpp_test_coupled_dop853_propagator PRIVATE separate_propagation_native)
    add_test(NAME cpp_coupled_dop853_propagator COMMAND cpp_test_coupled_dop853_propagator)
    add_executable(cpp_test_coupled_sentman_drag
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/coupled_propagators/test_coupled_sentman_drag.cpp")
    target_link_libraries(cpp_test_coupled_sentman_drag PRIVATE separate_propagation_native)
    add_test(NAME cpp_coupled_sentman_drag COMMAND cpp_test_coupled_sentman_drag)
    add_executable(cpp_test_coupled_wheel_saturation
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/coupled_propagators/test_coupled_wheel_saturation.cpp")
    target_link_libraries(cpp_test_coupled_wheel_saturation PRIVATE separate_propagation_native)
    add_test(NAME cpp_coupled_wheel_saturation COMMAND cpp_test_coupled_wheel_saturation)
    add_executable(cpp_test_coupled_body_disturbances
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/propagation/coupled_propagators/test_body_disturbances.cpp")
    target_link_libraries(cpp_test_coupled_body_disturbances PRIVATE separate_propagation_native)
    add_test(NAME cpp_coupled_body_disturbances COMMAND cpp_test_coupled_body_disturbances)
endif()

pybind11_add_module(_separate ${GENADCS_PYBIND_OPTIONS}
    propagation/module_py.cpp
    propagation/orbital_propagators/keplerian_orbit_propagator_py.cpp
    propagation/orbital_propagators/sgp4_orbit_propagator_py.cpp
    propagation/attitude_propagators/rk4_attitude_propagator_py.cpp
    propagation/attitude_propagators/reference_attitude_propagator_py.cpp
    propagation/uncoupled_py.cpp)
target_link_libraries(_separate PRIVATE separate_propagation_native Eigen3::Eigen)
set_target_properties(_separate PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/propagation")

file(GLOB_RECURSE SOLVER_PYBIND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/solver/*_py.cpp")

pybind11_add_module(_solver ${GENADCS_PYBIND_OPTIONS} ${SOLVER_PYBIND_SOURCES}
    solver/coupled_solver.cpp solver/attitude_solver.cpp solver/orbital_solver.cpp
    propagation/orbital_propagators/keplerian_orbit_propagator.cpp)
target_link_libraries(_solver PRIVATE Eigen3::Eigen separate_propagation_native)
set_target_properties(_solver PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/solver")

pybind11_add_module(_satellite ${GENADCS_PYBIND_OPTIONS}
    hardware/satellite_py.cpp
    hardware/satellite.cpp
    hardware/satellite_geometry/satellite_geometry.cpp
    hardware/satellite_geometry/satellite_panel.cpp)
target_include_directories(_satellite PRIVATE hardware)
set_target_properties(_satellite PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/hardware")

set(ATTITUDE_ESTIMATOR_DIR hardware/ADCS_subsystem/estimator/attitude_estimator)
add_library(attitude_estimator_native STATIC
    ${ATTITUDE_ESTIMATOR_DIR}/base.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/censored_measurement.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/process_model.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/augmented_process.cpp
    helpers/math/matrix_exponential.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_mekf.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_ekf.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_sequential_ukf.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_batched_ukf.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_sequential_srukf.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_determination.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/augmented_attitude_mekf.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/augmented_attitude_ukf.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/augmented_attitude_srukf.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/handoff.cpp)
target_link_libraries(attitude_estimator_native PUBLIC Eigen3::Eigen)
target_include_directories(attitude_estimator_native PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(attitude_estimator_native PROPERTIES POSITION_INDEPENDENT_CODE ON)
pybind11_add_module(_attitude_estimator ${GENADCS_PYBIND_OPTIONS}
    ${ATTITUDE_ESTIMATOR_DIR}/module_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/base_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/censored_measurement_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_mekf_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_ekf_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_sequential_ukf_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_batched_ukf_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_sequential_srukf_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/attitude_determination_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/augmented_attitude_mekf_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/augmented_attitude_ukf_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/augmented_attitude_srukf_py.cpp
    ${ATTITUDE_ESTIMATOR_DIR}/handoff_py.cpp)
target_link_libraries(_attitude_estimator PRIVATE attitude_estimator_native)
set_target_properties(_attitude_estimator PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/${ATTITUDE_ESTIMATOR_DIR}")
if(BUILD_TESTING)
    foreach(component base censored_measurement coarse_sun_censoring fine_sensor_no_reading attitude_mekf attitude_ekf attitude_sequential_ukf attitude_batched_ukf attitude_sequential_srukf attitude_determination augmented_validation handoff process_model measurement_jacobians dynamics_jacobians rk4_transition)
        add_executable(cpp_test_estimator_${component}
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem/estimator/attitude_estimator/test_${component}.cpp")
        target_link_libraries(cpp_test_estimator_${component} PRIVATE attitude_estimator_native)
        add_test(NAME cpp_estimator_${component} COMMAND cpp_test_estimator_${component})
    endforeach()
endif()

set(ORBIT_ESTIMATOR_DIR hardware/ADCS_subsystem/estimator/orbit_estimator)
add_library(orbit_estimator_native STATIC
    ${ORBIT_ESTIMATOR_DIR}/base.cpp
    ${ORBIT_ESTIMATOR_DIR}/orbit_gnss.cpp
    ${ORBIT_ESTIMATOR_DIR}/orbit_ekf.cpp
    helpers/math/frames/frames.cpp
    helpers/math/frames/conversions.cpp)
target_compile_features(orbit_estimator_native PUBLIC cxx_std_17)
target_link_libraries(orbit_estimator_native PUBLIC Eigen3::Eigen)
target_include_directories(orbit_estimator_native PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} helpers/math/frames)
set_target_properties(orbit_estimator_native PROPERTIES POSITION_INDEPENDENT_CODE ON)
pybind11_add_module(_orbit_estimator ${GENADCS_PYBIND_OPTIONS}
    ${ORBIT_ESTIMATOR_DIR}/module_py.cpp
    ${ORBIT_ESTIMATOR_DIR}/base_py.cpp
    ${ORBIT_ESTIMATOR_DIR}/orbit_gnss_py.cpp
    ${ORBIT_ESTIMATOR_DIR}/orbit_ekf_py.cpp)
target_link_libraries(_orbit_estimator PRIVATE orbit_estimator_native)
set_target_properties(_orbit_estimator PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/${ORBIT_ESTIMATOR_DIR}")
if(BUILD_TESTING)
    foreach(component orbit_gnss orbit_ekf)
        add_executable(cpp_test_estimator_${component}
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/backends/cpp/hardware/ADCS_subsystem/estimator/orbit_estimator/test_${component}.cpp"
            environment/gravity/j_gravity_model.cpp)
        target_link_libraries(cpp_test_estimator_${component} PRIVATE orbit_estimator_native)
        add_test(NAME cpp_estimator_${component} COMMAND cpp_test_estimator_${component})
    endforeach()
endif()

add_library(noise_native STATIC noise/noise.cpp helpers/random/philox.cpp)
target_link_libraries(noise_native PUBLIC Eigen3::Eigen)
target_include_directories(noise_native PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(noise_native PROPERTIES POSITION_INDEPENDENT_CODE ON)
pybind11_add_module(_noise ${GENADCS_PYBIND_OPTIONS} noise/noise_py.cpp)
target_link_libraries(_noise PRIVATE noise_native)
set_target_properties(_noise PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${GENADCS_EXTENSION_OUTPUT_ROOT}/noise")
if(BUILD_TESTING)
    add_executable(cpp_test_noise ../../tests/backends/cpp/noise/test_noise.cpp)
    target_link_libraries(cpp_test_noise PRIVATE noise_native)
    add_test(NAME cpp_noise COMMAND cpp_test_noise)
endif()

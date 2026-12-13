cmake_minimum_required(VERSION 3.10)
project(legged_rl_deploy VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_compile_options(-Wno-return-type -Wno-deprecated-declarations)

##############################
# 1️⃣ ROS1 / Catkin 支持
##############################
find_package(catkin QUIET)
if(catkin_FOUND)
  message(STATUS "Found catkin")
  catkin_package(
    INCLUDE_DIRS include
    LIBRARIES ${PROJECT_NAME}
  )
endif()

##############################
# 2️⃣ 依赖
##############################

find_package(unitree_lowlevel REQUIRED)
find_package(legged_base REQUIRED)
find_package(ZLIB REQUIRED)
find_package(Torch QUIET)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

set(interfaces_target ${PROJECT_NAME}_interfaces)
rosidl_generate_interfaces(${interfaces_target}
  "msg/DeployStatus.msg"
  LIBRARY_NAME ${PROJECT_NAME}
)

##############################
# 3️⃣ 创建库（导出给上游用）
##############################
add_library(${PROJECT_NAME}
    src/policy/i_policy_runner.cpp
    src/policy/policy_factory.cpp
    src/external/ros_float32_tensor_input.cpp
    src/external/ros_image_tensor_input.cpp
    src/policy_slot.cpp
    src/legged_rl_deploy.cpp
    src/motion/cnpy.cpp
    src/motion/local_mimic_adapter.cpp
    src/motion/redis_mimic_adapter.cpp
    src/motion/motion_onnx_loader.cpp
)

add_library(${PROJECT_NAME}::${PROJECT_NAME} ALIAS ${PROJECT_NAME})

target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(${PROJECT_NAME}
  unitree_lowlevel::unitree_lowlevel
  legged_base::legged_base
  ZLIB::ZLIB
)

ament_target_dependencies(${PROJECT_NAME}
  rclcpp
  sensor_msgs
  std_msgs
)

if(COMMAND rosidl_get_typesupport_target)
  rosidl_get_typesupport_target(cpp_typesupport_target
    ${interfaces_target} rosidl_typesupport_cpp)
  target_link_libraries(${PROJECT_NAME} "${cpp_typesupport_target}")
else()
  rosidl_target_interfaces(${PROJECT_NAME}
    ${interfaces_target} rosidl_typesupport_cpp)
endif()

##############################
# 4.1️⃣ 绑定 Torch（可选）
##############################
if(Torch_FOUND)
  message(STATUS "Found libtorch: ${Torch_VERSION}")
  target_sources(${PROJECT_NAME} PRIVATE src/policy/torch_policy_runner.cpp)
  target_compile_definitions(${PROJECT_NAME} PRIVATE USE_TORCH)
  target_link_libraries(${PROJECT_NAME} ${TORCH_LIBRARIES})
  target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)
else()
  message(STATUS "libtorch not found. TorchScript inference will be disabled.")
endif()

##############################
# 4.2️⃣ 绑定 ORT（可选）
##############################
set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/onnxruntime")
set(ORT_INC  "${ORT_ROOT}/include")
set(ORT_LIB  "${ORT_ROOT}/lib/libonnxruntime.so")

if(EXISTS "${ORT_INC}/onnxruntime_cxx_api.h" AND EXISTS "${ORT_LIB}")
  message(STATUS "Found ORT in ${ORT_ROOT}")
  target_sources(${PROJECT_NAME} PRIVATE src/policy/ort_policy_runner.cpp)
  target_compile_definitions(${PROJECT_NAME} PRIVATE USE_ORT)
  target_include_directories(${PROJECT_NAME} PRIVATE "${ORT_INC}")
  target_link_libraries(${PROJECT_NAME} "${ORT_LIB}")
  target_link_options(${PROJECT_NAME} PUBLIC "-Wl,-rpath,${ORT_ROOT}/lib")

else()
  message(STATUS "ORT not found in ${ORT_ROOT} (skip ORT)")
endif()

##############################
# 4.3️⃣ 绑定 hiredis（可选）
##############################
find_path(HIREDIS_INCLUDE_DIR hiredis/hiredis.h)
find_library(HIREDIS_LIBRARY hiredis)
if(HIREDIS_INCLUDE_DIR AND HIREDIS_LIBRARY)
  message(STATUS "Found hiredis")
  target_compile_definitions(${PROJECT_NAME} PRIVATE USE_HIREDIS)
  target_include_directories(${PROJECT_NAME} PRIVATE ${HIREDIS_INCLUDE_DIR})
  target_link_libraries(${PROJECT_NAME} ${HIREDIS_LIBRARY})
else()
  message(STATUS "hiredis not found (redis mimic source disabled)")
endif()


##############################
# 5️⃣ 可执行文件（独立测试）
##############################
add_executable(legged_rl_deploy_node src/legged_rl_deploy_node.cpp)
target_link_libraries(legged_rl_deploy_node PRIVATE ${PROJECT_NAME})

add_executable(mimic_window_check src/tools/mimic_window_check.cpp)
target_link_libraries(mimic_window_check PRIVATE ${PROJECT_NAME})

##############################
# 6️⃣ 安装：库 + 头文件 + CMake Package
##############################
# 安装库
install(TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME}Targets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# 安装头文件
install(DIRECTORY include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# 导出 targets 文件（CMake 自动生成）
install(EXPORT ${PROJECT_NAME}Targets
  FILE ${PROJECT_NAME}Targets.cmake
  NAMESPACE ${PROJECT_NAME}::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}
)

# 生成并安装 Config.cmake + ConfigVersion.cmake（需要提供 .in 模板文件）
configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/${PROJECT_NAME}Config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}
)

##############################
# 7️⃣ ROS1 测试与安装
##############################
if(catkin_FOUND)
  # 安装库和头文件
  install(TARGETS ${PROJECT_NAME}
    ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
    LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
    RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
  )
  install(DIRECTORY include/${PROJECT_NAME}/
    DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
  )
endif()

##############################
# 8️⃣ ROS2 / ament_cmake 支持
##############################
install(TARGETS legged_rl_deploy_node mimic_window_check
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/depth_image_preprocessor_node.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_export_targets(${PROJECT_NAME}Targets HAS_LIBRARY_TARGET)
ament_export_dependencies(
  unitree_lowlevel
  legged_base
  rclcpp
  sensor_msgs
  std_msgs
  rosidl_default_runtime
)

ament_package()

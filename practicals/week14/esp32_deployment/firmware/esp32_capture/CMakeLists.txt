cmake_minimum_required(VERSION 3.16)

set(EXTRA_COMPONENT_DIRS
    "${CMAKE_CURRENT_LIST_DIR}/components/esp32-camera"
    "${CMAKE_CURRENT_LIST_DIR}/components/esp_jpeg")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(esp32_capture)

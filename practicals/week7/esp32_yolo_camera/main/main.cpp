#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

// The project is kept inside Week 7, next to this model header:
//   week7/best_int8_224_model.h
#include "../../best_int8_224_model.h"

namespace {

constexpr char kTag[] = "YOLO_CAMERA";
constexpr int kModelSize = 224;
constexpr int kCameraWidth = 320;
constexpr int kCameraHeight = 240;
constexpr int kMaxCandidates = 32;
constexpr float kConfidenceThreshold = 0.25f;
constexpr float kIouThreshold = 0.45f;

// The model is small enough for flash, but its working tensors need PSRAM.
// Increase this only after checking the free PSRAM reported at boot.
constexpr size_t kTensorArenaSize = 6 * 1024 * 1024;
uint8_t* tensor_arena = nullptr;

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

struct Detection {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
};

// OV2640 wiring supplied for this ESP32-S3 board.
camera_config_t camera_config = {};

float clamp01(float value) {
    return std::max(0.0f, std::min(1.0f, value));
}

void rgb565_to_float(uint16_t pixel, float* red, float* green, float* blue) {
    const float r = static_cast<float>((pixel >> 11) & 0x1F) / 31.0f;
    const float g = static_cast<float>((pixel >> 5) & 0x3F) / 63.0f;
    const float b = static_cast<float>(pixel & 0x1F) / 31.0f;
    *red = r;
    *green = g;
    *blue = b;
}

void fill_model_input(const camera_fb_t* frame) {
    if (input == nullptr || (input->type != kTfLiteFloat32 && input->type != kTfLiteInt8)) {
        ESP_LOGE(kTag, "Expected a float32 or int8 model input, got type=%d", input ? input->type : -1);
        return;
    }

    // Match the notebook's letterbox rule: preserve aspect ratio and use a
    // neutral gray border. QVGA 320x240 becomes 224x168 with 28 px top/bottom.
    const float scale = std::min(
        static_cast<float>(kModelSize) / static_cast<float>(frame->width),
        static_cast<float>(kModelSize) / static_cast<float>(frame->height));
    const int resized_width = static_cast<int>(std::round(frame->width * scale));
    const int resized_height = static_cast<int>(std::round(frame->height * scale));
    const int pad_left = (kModelSize - resized_width) / 2;
    const int pad_top = (kModelSize - resized_height) / 2;

    float* destination = input->data.f;
    for (int y = 0; y < kModelSize; ++y) {
        for (int x = 0; x < kModelSize; ++x) {
            float red = 114.0f / 255.0f;
            float green = 114.0f / 255.0f;
            float blue = 114.0f / 255.0f;

            const int resized_x = x - pad_left;
            const int resized_y = y - pad_top;
            if (resized_x >= 0 && resized_x < resized_width &&
                resized_y >= 0 && resized_y < resized_height) {
                const int source_x = std::min(
                    static_cast<int>(frame->width) - 1,
                    static_cast<int>(resized_x / scale));
                const int source_y = std::min(
                    static_cast<int>(frame->height) - 1,
                    static_cast<int>(resized_y / scale));
                const auto* pixels = reinterpret_cast<const uint16_t*>(frame->buf);
                rgb565_to_float(
                    pixels[source_y * frame->width + source_x],
                    &red, &green, &blue);
            }

            const size_t offset = static_cast<size_t>(y * kModelSize + x) * 3;
            if (input->type == kTfLiteFloat32) {
                destination[offset + 0] = red;
                destination[offset + 1] = green;
                destination[offset + 2] = blue;
            } else {
                if (input->params.scale <= 0.0f) {
                    ESP_LOGE(kTag, "Invalid int8 input scale");
                    return;
                }
                input->data.int8[offset + 0] = static_cast<int8_t>(std::round(
                    red / input->params.scale + input->params.zero_point));
                input->data.int8[offset + 1] = static_cast<int8_t>(std::round(
                    green / input->params.scale + input->params.zero_point));
                input->data.int8[offset + 2] = static_cast<int8_t>(std::round(
                    blue / input->params.scale + input->params.zero_point));
            }
        }
    }
}

float intersection_over_union(const Detection& first, const Detection& second) {
    const float x1 = std::max(first.x1, second.x1);
    const float y1 = std::max(first.y1, second.y1);
    const float x2 = std::min(first.x2, second.x2);
    const float y2 = std::min(first.y2, second.y2);
    const float intersection = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    const float first_area = std::max(0.0f, first.x2 - first.x1) * std::max(0.0f, first.y2 - first.y1);
    const float second_area = std::max(0.0f, second.x2 - second.x1) * std::max(0.0f, second.y2 - second.y1);
    return intersection / std::max(first_area + second_area - intersection, 1e-6f);
}

void print_detections() {
    if (output == nullptr || (output->type != kTfLiteFloat32 && output->type != kTfLiteInt8)) {
        ESP_LOGE(kTag, "Expected a float32 or int8 model output, got type=%d", output ? output->type : -1);
        return;
    }

    // Output layout is [1, 5, 1029] = [cx, cy, width, height, score].
    if (output->dims->size != 3 || output->dims->data[1] != 5) {
        ESP_LOGE(kTag, "Unexpected output tensor shape; expected [1, 5, candidates]");
        return;
    }
    const int candidate_count = output->dims->data[2];
    auto value_at = [candidate_count](int channel, int index) -> float {
        const int flat_index = channel * candidate_count + index;
        if (output->type == kTfLiteInt8) {
            return (static_cast<float>(output->data.int8[flat_index]) - output->params.zero_point) * output->params.scale;
        }
        return output->data.f[flat_index];
    };
    Detection candidates[kMaxCandidates]{};
    int candidate_size = 0;

    for (int index = 0; index < candidate_count; ++index) {
        const float score = value_at(4, index);
        if (score < kConfidenceThreshold) {
            continue;
        }

        const float center_x = value_at(0, index);
        const float center_y = value_at(1, index);
        const float width = value_at(2, index);
        const float height = value_at(3, index);
        // Depending on the conversion route, raw YOLO coordinates can be
        // normalized to [0, 1] or expressed in model-input pixels.
        const float coordinate_scale =
            std::max(std::fabs(center_x), std::max(std::fabs(center_y),
            std::max(std::fabs(width), std::fabs(height)))) > 2.0f
                ? 1.0f / static_cast<float>(kModelSize)
                : 1.0f;
        Detection detection{
            clamp01((center_x - width / 2.0f) * coordinate_scale),
            clamp01((center_y - height / 2.0f) * coordinate_scale),
            clamp01((center_x + width / 2.0f) * coordinate_scale),
            clamp01((center_y + height / 2.0f) * coordinate_scale),
            score,
        };

        if (candidate_size < kMaxCandidates) {
            candidates[candidate_size++] = detection;
        } else {
            int weakest = 0;
            for (int i = 1; i < candidate_size; ++i) {
                if (candidates[i].score < candidates[weakest].score) {
                    weakest = i;
                }
            }
            if (detection.score > candidates[weakest].score) {
                candidates[weakest] = detection;
            }
        }
    }

    int reported = 0;
    while (reported < candidate_size) {
        int best = reported;
        for (int i = reported + 1; i < candidate_size; ++i) {
            if (candidates[i].score > candidates[best].score) {
                best = i;
            }
        }
        std::swap(candidates[reported], candidates[best]);

        const Detection& selected = candidates[reported];
        const float scale = std::min(
            static_cast<float>(kModelSize) / static_cast<float>(kCameraWidth),
            static_cast<float>(kModelSize) / static_cast<float>(kCameraHeight));
        const float resized_width = kCameraWidth * scale;
        const float resized_height = kCameraHeight * scale;
        const float pad_left = (kModelSize - resized_width) / 2.0f;
        const float pad_top = (kModelSize - resized_height) / 2.0f;
        const float x1 = (selected.x1 * kModelSize - pad_left) / scale;
        const float y1 = (selected.y1 * kModelSize - pad_top) / scale;
        const float x2 = (selected.x2 * kModelSize - pad_left) / scale;
        const float y2 = (selected.y2 * kModelSize - pad_top) / scale;
        ESP_LOGI(kTag, "detected colony score=%.3f box=(%.1f, %.1f)-(%.1f, %.1f)",
                 selected.score, x1, y1, x2, y2);

        ++reported;
        for (int i = reported; i < candidate_size; ++i) {
            if (intersection_over_union(selected, candidates[i]) > kIouThreshold) {
                candidates[i] = candidates[candidate_size - 1];
                --candidate_size;
                --i;
            }
        }
    }

    ESP_LOGI(kTag, "reported detections: %d", reported);
}

bool init_camera() {
    // Assign fields after zero-initialization so fields added by newer
    // esp32-camera versions retain safe defaults and C++ designated
    // initializer ordering cannot drift between driver releases.
    camera_config.pin_pwdn = -1;
    camera_config.pin_reset = -1;
    camera_config.pin_xclk = 15;
    camera_config.pin_sccb_sda = 4;
    camera_config.pin_sccb_scl = 5;
    camera_config.pin_d0 = 11;
    camera_config.pin_d1 = 9;
    camera_config.pin_d2 = 8;
    camera_config.pin_d3 = 10;
    camera_config.pin_d4 = 12;
    camera_config.pin_d5 = 18;
    camera_config.pin_d6 = 17;
    camera_config.pin_d7 = 16;
    camera_config.pin_vsync = 6;
    camera_config.pin_href = 7;
    camera_config.pin_pclk = 13;
    camera_config.xclk_freq_hz = 20000000;
    camera_config.ledc_timer = LEDC_TIMER_0;
    camera_config.ledc_channel = LEDC_CHANNEL_0;
    camera_config.pixel_format = PIXFORMAT_RGB565;
    camera_config.frame_size = FRAMESIZE_QVGA;
    camera_config.jpeg_quality = 12;
    camera_config.fb_count = 1;
    camera_config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    camera_config.fb_location = CAMERA_FB_IN_PSRAM;

    const esp_err_t result = esp_camera_init(&camera_config);
    if (result != ESP_OK) {
        ESP_LOGE(kTag, "Camera initialization failed: %s", esp_err_to_name(result));
        return false;
    }
    sensor_t* sensor = esp_camera_sensor_get();
    if (sensor != nullptr) {
        sensor->set_framesize(sensor, FRAMESIZE_QVGA);
    }
    ESP_LOGI(kTag, "Camera initialized: OV2640, RGB565, QVGA");
    return true;
}

bool init_interpreter() {
    tensor_arena = static_cast<uint8_t*>(heap_caps_malloc(
        kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (tensor_arena == nullptr) {
        ESP_LOGE(kTag, "Could not allocate %u-byte tensor arena in PSRAM", static_cast<unsigned>(kTensorArenaSize));
        return false;
    }

    model = tflite::GetModel(g_yolo11n_int8_tflite);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(kTag, "Model schema %d, expected %d", model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }

    // YOLO export operators used by this model. The installed Espressif
    // TFLite Micro component provides MicroMutableOpResolver rather than
    // AllOpsResolver; keep the registry small and explicit for ESP32-S3.
    static tflite::MicroMutableOpResolver<19> resolver;
    if (resolver.AddConv2D() != kTfLiteOk ||
        resolver.AddBatchMatMul() != kTfLiteOk ||
        resolver.AddQuantize() != kTfLiteOk ||
        resolver.AddDepthwiseConv2D() != kTfLiteOk ||
        resolver.AddAdd() != kTfLiteOk ||
        resolver.AddMul() != kTfLiteOk ||
        resolver.AddConcatenation() != kTfLiteOk ||
        resolver.AddMaxPool2D() != kTfLiteOk ||
        resolver.AddResizeNearestNeighbor() != kTfLiteOk ||
        resolver.AddLogistic() != kTfLiteOk ||
        resolver.AddReshape() != kTfLiteOk ||
        resolver.AddStridedSlice() != kTfLiteOk ||
        resolver.AddPad() != kTfLiteOk ||
        resolver.AddTranspose() != kTfLiteOk ||
        resolver.AddSplit() != kTfLiteOk ||
        resolver.AddFullyConnected() != kTfLiteOk ||
        resolver.AddPack() != kTfLiteOk ||
        resolver.AddSoftmax() != kTfLiteOk ||
        resolver.AddSub() != kTfLiteOk) {
        ESP_LOGE(kTag, "Could not register model operators");
        return false;
    }
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(kTag, "AllocateTensors failed; increase tensor arena or inspect unsupported operators");
        return false;
    }

    input = interpreter->input(0);
    output = interpreter->output(0);
    ESP_LOGI(kTag, "Input bytes=%u type=%d", static_cast<unsigned>(input->bytes), input->type);
    ESP_LOGI(kTag, "Output bytes=%u type=%d", static_cast<unsigned>(output->bytes), output->type);
    ESP_LOGI(kTag, "Free PSRAM after allocation: %u bytes", static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
    return true;
}

void run_one_snapshot() {
    camera_fb_t* frame = esp_camera_fb_get();
    if (frame == nullptr) {
        ESP_LOGE(kTag, "Could not capture a camera frame");
        return;
    }
    ESP_LOGI(kTag, "Snapshot captured: %ux%u, %u bytes", frame->width, frame->height, static_cast<unsigned>(frame->len));

    fill_model_input(frame);
    esp_camera_fb_return(frame);

    const int64_t start = esp_timer_get_time();
    if (interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(kTag, "Model invocation failed");
        return;
    }
    const int64_t elapsed_ms = (esp_timer_get_time() - start) / 1000;
    ESP_LOGI(kTag, "Inference time: %lld ms", elapsed_ms);
    print_detections();
}

}  // namespace

extern "C" void app_main(void) {
    ESP_LOGI(kTag, "ESP32-S3 YOLO camera test starting");
    ESP_LOGI(kTag, "Free PSRAM at boot: %u bytes", static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));

    if (!init_camera() || !init_interpreter()) {
        ESP_LOGE(kTag, "Initialization failed; stopping");
        return;
    }

    vTaskDelay(pdMS_TO_TICKS(1000));
    run_one_snapshot();
    ESP_LOGI(kTag, "Snapshot inference complete");
}

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "../../esp32_compression_artifacts/best_int8_split_224_model.h"
#include "test_image_rgb565.h"

namespace {

constexpr char kTag[] = "HW_TEST";
constexpr gpio_num_t kButtonGpio = GPIO_NUM_21;
constexpr gpio_num_t kOledSda = GPIO_NUM_1;
constexpr gpio_num_t kOledScl = GPIO_NUM_2;
constexpr int kModelSize = 224;
// Set to true only for repeatable board-level testing with frame_107.png.
// Normal operation captures a fresh frame from the OV2640 camera.
constexpr bool kUseEmbeddedTestImage = false;
constexpr int kMaxCandidates = 64;
constexpr float kConfidenceThreshold = 0.10f;
constexpr float kIouThreshold = 0.45f;
constexpr int kDiagnosticTopK = 10;
constexpr size_t kTensorArenaSize = 6 * 1024 * 1024;

camera_config_t camera_config = {};
i2c_master_bus_handle_t i2c_bus = nullptr;
i2c_master_dev_handle_t oled = nullptr;
uint8_t oled_address = 0;
std::array<uint8_t, 1024> oled_buffer{};

uint8_t* tensor_arena = nullptr;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* boxes_output = nullptr;
TfLiteTensor* scores_output = nullptr;

struct Detection { float x1, y1, x2, y2, score; };

// Minimal 5x7 font used by the OLED diagnostic screen.
constexpr char kFontChars[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 :-";
constexpr uint8_t kFont[][5] = {
    {0x7E,0x09,0x09,0x09,0x7E},{0x7F,0x49,0x49,0x49,0x36},
    {0x3E,0x41,0x41,0x41,0x22},{0x7F,0x41,0x41,0x22,0x1C},
    {0x7F,0x49,0x49,0x49,0x41},{0x7F,0x09,0x09,0x09,0x01},
    {0x3E,0x41,0x49,0x49,0x7A},{0x7F,0x08,0x08,0x08,0x7F},
    {0x00,0x41,0x7F,0x41,0x00},{0x20,0x40,0x41,0x3F,0x01},
    {0x7F,0x08,0x14,0x22,0x41},{0x7F,0x40,0x40,0x40,0x40},
    {0x7F,0x02,0x0C,0x02,0x7F},{0x7F,0x04,0x08,0x10,0x7F},
    {0x3E,0x41,0x41,0x41,0x3E},{0x7F,0x09,0x09,0x09,0x06},
    {0x3E,0x41,0x51,0x21,0x5E},{0x7F,0x09,0x19,0x29,0x46},
    {0x46,0x49,0x49,0x49,0x31},{0x01,0x01,0x7F,0x01,0x01},
    {0x3F,0x40,0x40,0x40,0x3F},{0x1F,0x20,0x40,0x20,0x1F},
    {0x7F,0x20,0x18,0x20,0x7F},{0x63,0x14,0x08,0x14,0x63},
    {0x07,0x08,0x70,0x08,0x07},{0x61,0x51,0x49,0x45,0x43},
    {0x3E,0x51,0x49,0x45,0x3E},{0x00,0x42,0x7F,0x40,0x00},
    {0x62,0x51,0x49,0x49,0x46},{0x22,0x41,0x49,0x49,0x36},
    {0x18,0x14,0x12,0x7F,0x10},{0x2F,0x49,0x49,0x49,0x31},
    {0x3C,0x4A,0x49,0x49,0x30},{0x01,0x71,0x09,0x05,0x03},
    {0x36,0x49,0x49,0x49,0x36},{0x06,0x49,0x49,0x29,0x1E},
    {0x00,0x00,0x00,0x00,0x00},{0x00,0x00,0x36,0x00,0x00},
    {0x08,0x08,0x08,0x08,0x08},
};

void oled_command(uint8_t command) {
    if (oled == nullptr) return;
    const uint8_t packet[] = {0x00, command};
    i2c_master_transmit(oled, packet, sizeof(packet), 100);
}

void oled_pixel(int x, int y, bool on = true) {
    if (x < 0 || x >= 128 || y < 0 || y >= 64) return;
    const size_t index = static_cast<size_t>(x) + static_cast<size_t>(y / 8) * 128;
    const uint8_t mask = static_cast<uint8_t>(1U << (y % 8));
    if (on) oled_buffer[index] |= mask;
    else oled_buffer[index] &= static_cast<uint8_t>(~mask);
}

void oled_char(int x, int y, char character) {
    const char* position = std::strchr(kFontChars, character);
    if (position == nullptr) return;
    const size_t glyph_index = static_cast<size_t>(position - kFontChars);
    for (int column = 0; column < 5; ++column) {
        for (int row = 0; row < 7; ++row) {
            oled_pixel(x + column, y + row, (kFont[glyph_index][column] >> row) & 1U);
        }
    }
}

void oled_text(int x, int y, const char* text) {
    while (*text != '\0') { oled_char(x, y, *text++); x += 6; }
}

void oled_flush() {
    if (oled == nullptr) return;
    for (uint8_t page = 0; page < 8; ++page) {
        oled_command(static_cast<uint8_t>(0xB0U + page));
        oled_command(0x00); oled_command(0x10);
        uint8_t packet[129] = {0x40};
        std::memcpy(packet + 1, oled_buffer.data() + page * 128, 128);
        i2c_master_transmit(oled, packet, sizeof(packet), 100);
    }
}

void show_message(const char* first, const char* second, const char* third) {
    if (oled == nullptr) return;
    oled_buffer.fill(0);
    oled_text(0, 0, first); oled_text(0, 18, second); oled_text(0, 36, third);
    oled_flush();
}

bool init_oled() {
    i2c_master_bus_config_t bus_config = {};
    bus_config.i2c_port = I2C_NUM_0;
    bus_config.sda_io_num = kOledSda;
    bus_config.scl_io_num = kOledScl;
    bus_config.clk_source = I2C_CLK_SRC_DEFAULT;
    bus_config.glitch_ignore_cnt = 7;
    bus_config.flags.enable_internal_pullup = true;
    if (i2c_new_master_bus(&bus_config, &i2c_bus) != ESP_OK) return false;

    for (uint8_t address = 1; address < 0x78; ++address) {
        if (i2c_master_probe(i2c_bus, address, 30) == ESP_OK) {
            ESP_LOGI(kTag, "I2C device found at 0x%02X", address);
            if (address == 0x3C || address == 0x3D) oled_address = address;
        }
    }
    if (oled_address == 0) {
        ESP_LOGE(kTag, "No SSD1306 address found at 0x3C or 0x3D");
        return false;
    }

    i2c_device_config_t device_config = {};
    device_config.dev_addr_length = I2C_ADDR_BIT_LEN_7;
    device_config.device_address = oled_address;
    device_config.scl_speed_hz = 400000;
    if (i2c_master_bus_add_device(i2c_bus, &device_config, &oled) != ESP_OK) return false;

    const uint8_t init_sequence[] = {
        0xAE,0xD5,0x80,0xA8,0x3F,0xD3,0x00,0x40,0x8D,0x14,
        0x20,0x00,0xA1,0xC8,0xDA,0x12,0x81,0x8F,0xD9,0xF1,0xDB,0x40,0xAF,
    };
    for (uint8_t command : init_sequence) oled_command(command);
    show_message("BOARD READY", "PRESS BUTTON", "MODEL TEST");
    return true;
}

bool init_button() {
    gpio_config_t config = {};
    config.pin_bit_mask = 1ULL << kButtonGpio;
    config.mode = GPIO_MODE_INPUT;
    config.pull_up_en = GPIO_PULLUP_ENABLE;
    config.pull_down_en = GPIO_PULLDOWN_DISABLE;
    config.intr_type = GPIO_INTR_DISABLE;
    const bool ok = gpio_config(&config) == ESP_OK;
    ESP_LOGI(kTag, "Button GPIO21 configured: %s", ok ? "PASS" : "FAIL");
    return ok;
}

bool init_camera() {
    camera_config.pin_pwdn = -1; camera_config.pin_reset = -1;
    camera_config.pin_xclk = 15; camera_config.pin_sccb_sda = 4; camera_config.pin_sccb_scl = 5;
    camera_config.pin_d0 = 11; camera_config.pin_d1 = 9; camera_config.pin_d2 = 8; camera_config.pin_d3 = 10;
    camera_config.pin_d4 = 12; camera_config.pin_d5 = 18; camera_config.pin_d6 = 17; camera_config.pin_d7 = 16;
    camera_config.pin_vsync = 6; camera_config.pin_href = 7; camera_config.pin_pclk = 13;
    camera_config.xclk_freq_hz = 20000000;
    camera_config.ledc_timer = LEDC_TIMER_0; camera_config.ledc_channel = LEDC_CHANNEL_0;
    camera_config.pixel_format = PIXFORMAT_RGB565; camera_config.frame_size = FRAMESIZE_QVGA;
    camera_config.jpeg_quality = 12; camera_config.fb_count = 1;
    camera_config.grab_mode = CAMERA_GRAB_WHEN_EMPTY; camera_config.fb_location = CAMERA_FB_IN_PSRAM;
    const esp_err_t result = esp_camera_init(&camera_config);
    if (result != ESP_OK) { ESP_LOGE(kTag, "Camera initialization failed: %s", esp_err_to_name(result)); return false; }
    ESP_LOGI(kTag, "Camera initialized: OV2640, RGB565, QVGA");
    return true;
}

bool init_interpreter() {
    tensor_arena = static_cast<uint8_t*>(heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (tensor_arena == nullptr) { ESP_LOGE(kTag, "Could not allocate tensor arena"); return false; }
    model = tflite::GetModel(g_yolo11n_int8_tflite);
    if (model->version() != TFLITE_SCHEMA_VERSION) { ESP_LOGE(kTag, "Unexpected model schema"); return false; }

    static tflite::MicroMutableOpResolver<20> resolver;
    if (resolver.AddConv2D() != kTfLiteOk || resolver.AddBatchMatMul() != kTfLiteOk ||
        resolver.AddQuantize() != kTfLiteOk || resolver.AddDepthwiseConv2D() != kTfLiteOk ||
        resolver.AddDequantize() != kTfLiteOk ||
        resolver.AddAdd() != kTfLiteOk || resolver.AddMul() != kTfLiteOk ||
        resolver.AddConcatenation() != kTfLiteOk || resolver.AddMaxPool2D() != kTfLiteOk ||
        resolver.AddResizeNearestNeighbor() != kTfLiteOk || resolver.AddLogistic() != kTfLiteOk ||
        resolver.AddReshape() != kTfLiteOk || resolver.AddStridedSlice() != kTfLiteOk ||
        resolver.AddPad() != kTfLiteOk || resolver.AddTranspose() != kTfLiteOk ||
        resolver.AddSplit() != kTfLiteOk || resolver.AddFullyConnected() != kTfLiteOk ||
        resolver.AddPack() != kTfLiteOk || resolver.AddSoftmax() != kTfLiteOk ||
        resolver.AddSub() != kTfLiteOk) return false;

    static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;
    if (interpreter->AllocateTensors() != kTfLiteOk) { ESP_LOGE(kTag, "AllocateTensors failed"); return false; }
    if (interpreter->outputs_size() != 2) {
        ESP_LOGE(kTag, "Expected two model outputs, found %u",
                 static_cast<unsigned>(interpreter->outputs_size()));
        return false;
    }
    input = interpreter->input(0);
    boxes_output = interpreter->output(0);
    scores_output = interpreter->output(1);
    ESP_LOGI(kTag, "Model ready: input=%u bytes boxes=%u bytes scores=%u bytes outputs=%d",
             static_cast<unsigned>(input->bytes),
             static_cast<unsigned>(boxes_output->bytes),
             static_cast<unsigned>(scores_output->bytes),
             interpreter->outputs_size());
    return true;
}

void rgb565_to_float(uint16_t pixel, float* red, float* green, float* blue) {
    *red = static_cast<float>((pixel >> 11) & 0x1F) / 31.0f;
    *green = static_cast<float>((pixel >> 5) & 0x3F) / 63.0f;
    *blue = static_cast<float>(pixel & 0x1F) / 31.0f;
}

void fill_model_input_pixels(const uint16_t* pixels, int width, int height) {
    // The training images are square. Crop the central square from the 4:3
    // camera frame instead of letterboxing it, which would change the input
    // geometry seen by the detector.
    const int crop_size = std::min(width, height);
    const int crop_left = (width - crop_size) / 2;
    const int crop_top = (height - crop_size) / 2;
    const float scale = static_cast<float>(kModelSize) / crop_size;
    for (int y = 0; y < kModelSize; ++y) {
        for (int x = 0; x < kModelSize; ++x) {
            float red, green, blue;
            const int source_x = crop_left + std::min(crop_size - 1, static_cast<int>(x / scale));
            const int source_y = crop_top + std::min(crop_size - 1, static_cast<int>(y / scale));
            rgb565_to_float(pixels[source_y * width + source_x], &red, &green, &blue);
            const size_t offset = static_cast<size_t>(y * kModelSize + x) * 3;
            if (input->type == kTfLiteInt8) {
                auto quantize_int8 = [](float channel, float scale, int zero_point) -> int8_t {
                    const int rounded = static_cast<int>(std::round(channel / scale + zero_point));
                    return static_cast<int8_t>(std::clamp(rounded, -128, 127));
                };
                input->data.int8[offset + 0] = quantize_int8(red, input->params.scale, input->params.zero_point);
                input->data.int8[offset + 1] = quantize_int8(green, input->params.scale, input->params.zero_point);
                input->data.int8[offset + 2] = quantize_int8(blue, input->params.scale, input->params.zero_point);
            } else {
                input->data.f[offset + 0] = red; input->data.f[offset + 1] = green; input->data.f[offset + 2] = blue;
            }
        }
    }
}

void fill_model_input(const camera_fb_t* frame) {
    fill_model_input_pixels(reinterpret_cast<const uint16_t*>(frame->buf),
                            frame->width, frame->height);
}

void log_input_diagnostics() {
    if (input == nullptr || input->type != kTfLiteInt8) return;
    int minimum = 127;
    int maximum = -128;
    int64_t sum = 0;
    uint32_t fnv1a = 2166136261U;
    for (size_t index = 0; index < input->bytes; ++index) {
        const int value = static_cast<int>(input->data.int8[index]);
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
        sum += value;
        fnv1a ^= static_cast<uint8_t>(input->data.int8[index]);
        fnv1a *= 16777619U;
    }
    ESP_LOGI(kTag, "Input INT8 bytes=%u sum=%lld min=%d max=%d fnv1a=0x%08X first=[%d,%d,%d,%d,%d,%d]",
             static_cast<unsigned>(input->bytes), static_cast<long long>(sum),
             minimum, maximum, static_cast<unsigned>(fnv1a),
             static_cast<int>(input->data.int8[0]), static_cast<int>(input->data.int8[1]),
             static_cast<int>(input->data.int8[2]), static_cast<int>(input->data.int8[3]),
             static_cast<int>(input->data.int8[4]), static_cast<int>(input->data.int8[5]));
}

float intersection_over_union(const Detection& first, const Detection& second) {
    const float x1 = std::max(first.x1, second.x1), y1 = std::max(first.y1, second.y1);
    const float x2 = std::min(first.x2, second.x2), y2 = std::min(first.y2, second.y2);
    const float intersection = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    const float area_a = std::max(0.0f, first.x2 - first.x1) * std::max(0.0f, first.y2 - first.y1);
    const float area_b = std::max(0.0f, second.x2 - second.x1) * std::max(0.0f, second.y2 - second.y1);
    return intersection / std::max(area_a + area_b - intersection, 1e-6f);
}

int count_detections() {
    if (boxes_output == nullptr || scores_output == nullptr ||
        boxes_output->dims->size != 3 || scores_output->dims->size != 3 ||
        boxes_output->dims->data[1] != 4 || scores_output->dims->data[1] != 1 ||
        boxes_output->dims->data[2] != scores_output->dims->data[2]) return -1;
    const int candidate_count = boxes_output->dims->data[2];
    auto box_value_at = [candidate_count](int channel, int index) -> float {
        const int flat_index = channel * candidate_count + index;
        if (boxes_output->type == kTfLiteInt8) {
            return (static_cast<float>(boxes_output->data.int8[flat_index]) - boxes_output->params.zero_point) * boxes_output->params.scale;
        }
        return boxes_output->data.f[flat_index];
    };
    auto score_at = [](int index) -> float {
        if (scores_output->type == kTfLiteInt8) {
            const int8_t value = scores_output->data.int8[index];
            const float scaled_score = (static_cast<float>(value) - scores_output->params.zero_point) * scores_output->params.scale;
            return scaled_score / 255.0f;
        }
        return scores_output->data.f[index];
    };
    float maximum_score = -INFINITY;
    int above_threshold = 0;
    float top_scores[kDiagnosticTopK];
    int top_indices[kDiagnosticTopK];
    int top_raw_values[kDiagnosticTopK];
    for (int rank = 0; rank < kDiagnosticTopK; ++rank) {
        top_scores[rank] = -INFINITY;
        top_indices[rank] = -1;
        top_raw_values[rank] = 0;
    }
    for (int index = 0; index < candidate_count; ++index) {
        const float score = score_at(index);
        maximum_score = std::max(maximum_score, score);
        if (score >= kConfidenceThreshold) ++above_threshold;

        // Keep the top raw scores before confidence filtering and NMS. This
        // shows whether INT8 quantization has collapsed weak predictions.
        for (int rank = 0; rank < kDiagnosticTopK; ++rank) {
            if (score > top_scores[rank]) {
                for (int shift = kDiagnosticTopK - 1; shift > rank; --shift) {
                    top_scores[shift] = top_scores[shift - 1];
                    top_indices[shift] = top_indices[shift - 1];
                    top_raw_values[shift] = top_raw_values[shift - 1];
                }
                top_scores[rank] = score;
                top_indices[rank] = index;
                top_raw_values[rank] = scores_output->type == kTfLiteInt8
                    ? static_cast<int>(scores_output->data.int8[index])
                    : -1;
                break;
            }
        }
    }
    ESP_LOGI(kTag, "Outputs boxes=[%d,%d,%d] scale=%.6f scores=[%d,%d,%d] scale=%.6f zero=%d score_factor=255 max_score=%.6f above_threshold=%d",
             boxes_output->dims->data[0], boxes_output->dims->data[1], boxes_output->dims->data[2],
             boxes_output->params.scale,
             scores_output->dims->data[0], scores_output->dims->data[1], scores_output->dims->data[2],
             scores_output->params.scale, scores_output->params.zero_point,
             maximum_score, above_threshold);
    for (int rank = 0; rank < kDiagnosticTopK && top_indices[rank] >= 0; ++rank) {
        ESP_LOGI(kTag, "Score rank=%d index=%d raw=%d decoded=%.6f",
                 rank + 1, top_indices[rank], top_raw_values[rank], top_scores[rank]);
    }
    Detection candidates[kMaxCandidates]{};
    int candidate_size = 0;
    for (int index = 0; index < candidate_count; ++index) {
        const float score = score_at(index);
        if (score < kConfidenceThreshold) continue;
        const float cx = box_value_at(0, index), cy = box_value_at(1, index);
        const float width = box_value_at(2, index), height = box_value_at(3, index);
        const float coordinate_scale = std::max(std::fabs(cx), std::max(std::fabs(cy), std::max(std::fabs(width), std::fabs(height)))) > 2.0f ? 1.0f / kModelSize : 1.0f;
        Detection detection{
            std::clamp((cx - width / 2.0f) * coordinate_scale, 0.0f, 1.0f),
            std::clamp((cy - height / 2.0f) * coordinate_scale, 0.0f, 1.0f),
            std::clamp((cx + width / 2.0f) * coordinate_scale, 0.0f, 1.0f),
            std::clamp((cy + height / 2.0f) * coordinate_scale, 0.0f, 1.0f), score};
        if (candidate_size < kMaxCandidates) candidates[candidate_size++] = detection;
        else {
            int weakest = 0;
            for (int i = 1; i < candidate_size; ++i) if (candidates[i].score < candidates[weakest].score) weakest = i;
            if (detection.score > candidates[weakest].score) candidates[weakest] = detection;
        }
    }
    int reported = 0;
    while (reported < candidate_size) {
        int best = reported;
        for (int i = reported + 1; i < candidate_size; ++i) if (candidates[i].score > candidates[best].score) best = i;
        std::swap(candidates[reported], candidates[best]);
        const Detection selected = candidates[reported++];
        ESP_LOGI(kTag, "Colony %d score=%.3f", reported, selected.score);
        for (int i = reported; i < candidate_size; ++i) {
            if (intersection_over_union(selected, candidates[i]) > kIouThreshold) {
                candidates[i] = candidates[candidate_size - 1]; --candidate_size; --i;
            }
        }
    }
    return reported;
}

int run_inference() {
    if (kUseEmbeddedTestImage) {
        ESP_LOGI(kTag, "Using embedded test image: frame_107.png");
        fill_model_input_pixels(g_embedded_test_image_rgb565,
                                kEmbeddedTestImageWidth, kEmbeddedTestImageHeight);
    } else {
        camera_fb_t* frame = esp_camera_fb_get();
        if (frame == nullptr) { ESP_LOGE(kTag, "Could not capture camera frame"); return -1; }
        ESP_LOGI(kTag, "Snapshot captured: %ux%u", frame->width, frame->height);
        fill_model_input(frame);
        esp_camera_fb_return(frame);
    }
    log_input_diagnostics();
    const int64_t start = esp_timer_get_time();
    if (interpreter->Invoke() != kTfLiteOk) { ESP_LOGE(kTag, "Model invocation failed"); return -1; }
    const int elapsed_ms = static_cast<int>((esp_timer_get_time() - start) / 1000);
    const int count = count_detections();
    ESP_LOGI(kTag, "Inference complete: %d colonies, %d ms", count, elapsed_ms);
    return count;
}

void show_result(int count) {
    char count_text[32];
    std::snprintf(count_text, sizeof(count_text), "COUNT: %d", count);
    show_message("INFERENCE DONE", count_text, "PRESS AGAIN");
}

}  // namespace

extern "C" void app_main() {
    ESP_LOGI(kTag, "Hardware test and colony counter starting");
    ESP_LOGI(kTag, "Free PSRAM: %u bytes", static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
    const bool button_ok = init_button();
    const bool oled_ok = init_oled();
    const bool camera_ok = init_camera();
    const bool model_ok = init_interpreter();
    ESP_LOGI(kTag, "RESULT button=%s oled=%s camera=%s model=%s",
             button_ok ? "PASS" : "FAIL", oled_ok ? "PASS" : "FAIL",
             camera_ok ? "PASS" : "FAIL", model_ok ? "PASS" : "FAIL");
    if (oled_ok) show_message("BOARD READY", model_ok ? "PRESS BUTTON" : "MODEL FAIL", "COLONY COUNTER");

    bool last_raw = gpio_get_level(kButtonGpio) == 0;
    bool stable = last_raw;
    int64_t changed_at = 0;
    while (true) {
        const bool raw = gpio_get_level(kButtonGpio) == 0;
        const int64_t now_ms = esp_timer_get_time() / 1000;
        if (raw != last_raw) { last_raw = raw; changed_at = now_ms; }
        if (raw != stable && now_ms - changed_at >= 50) {
            stable = raw;
            ESP_LOGI(kTag, "Button %s", stable ? "PRESSED" : "RELEASED");
            if (stable && model_ok && camera_ok) {
                show_message("RUNNING MODEL", "PLEASE WAIT", "CAMERA INPUT");
                const int count = run_inference();
                if (oled_ok) show_result(count);
            }
        }
        vTaskDelay(pdMS_TO_TICKS(20));
    }
}

#include <cstdio>
#include <cstdlib>
#include <cstdint>

#include "driver/gpio.h"
#include "esp_camera.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "img_converters.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

namespace {

constexpr char kTag[] = "ESP32_CAPTURE";
constexpr gpio_num_t kButtonGpio = GPIO_NUM_21;
constexpr int kJpegQuality = 85;
constexpr uint8_t kFrameMagic[] = {'E', 'S', 'P', '3', '2', 'I', 'M', 'G'};

camera_config_t camera_config = {};

void configure_button() {
    gpio_config_t config = {};
    config.pin_bit_mask = 1ULL << kButtonGpio;
    config.mode = GPIO_MODE_INPUT;
    config.pull_up_en = GPIO_PULLUP_ENABLE;
    config.pull_down_en = GPIO_PULLDOWN_DISABLE;
    config.intr_type = GPIO_INTR_DISABLE;
    ESP_ERROR_CHECK(gpio_config(&config));
}

bool configure_camera() {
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
    ESP_LOGI(kTag, "Camera initialized: OV2640, RGB565, QVGA 320x240");
    return true;
}

void send_capture(const uint8_t* jpeg, size_t jpeg_length, uint16_t width, uint16_t height) {
    // Host protocol: 8-byte magic, little-endian uint32 JPEG length,
    // little-endian uint16 width/height, then exactly JPEG length bytes.
    const uint32_t length = static_cast<uint32_t>(jpeg_length);
    const uint16_t frame_width = width;
    const uint16_t frame_height = height;

    std::fwrite(kFrameMagic, 1, sizeof(kFrameMagic), stdout);
    std::fwrite(&length, sizeof(length), 1, stdout);
    std::fwrite(&frame_width, sizeof(frame_width), 1, stdout);
    std::fwrite(&frame_height, sizeof(frame_height), 1, stdout);
    std::fwrite(jpeg, 1, jpeg_length, stdout);
    std::fflush(stdout);
}

void capture_one_frame() {
    camera_fb_t* frame = esp_camera_fb_get();
    if (frame == nullptr) {
        ESP_LOGE(kTag, "Could not capture a camera frame");
        return;
    }

    uint8_t* jpeg = nullptr;
    size_t jpeg_length = 0;
    const bool converted = frame2jpg(frame, kJpegQuality, &jpeg, &jpeg_length);
    const uint16_t width = frame->width;
    const uint16_t height = frame->height;
    esp_camera_fb_return(frame);

    if (!converted || jpeg == nullptr || jpeg_length == 0) {
        ESP_LOGE(kTag, "Could not encode the camera frame as JPEG");
        if (jpeg != nullptr) std::free(jpeg);
        return;
    }

    ESP_LOGI(kTag, "Sending capture: %ux%u, %u JPEG bytes",
             width, height, static_cast<unsigned>(jpeg_length));
    send_capture(jpeg, jpeg_length, width, height);
    std::free(jpeg);
    ESP_LOGI(kTag, "Capture sent");
}

}  // namespace

extern "C" void app_main() {
    // Do not buffer the binary capture protocol in the C standard library.
    setvbuf(stdout, nullptr, _IONBF, 0);

    ESP_LOGI(kTag, "ESP32 capture firmware starting");
    configure_button();
    if (!configure_camera()) return;
    ESP_LOGI(kTag, "READY: press GPIO21 button to capture a JPEG frame");

    bool last_raw = gpio_get_level(kButtonGpio) == 0;
    bool stable = last_raw;
    int64_t changed_at = 0;

    while (true) {
        const bool raw = gpio_get_level(kButtonGpio) == 0;
        const int64_t now_ms = esp_timer_get_time() / 1000;
        if (raw != last_raw) {
            last_raw = raw;
            changed_at = now_ms;
        }
        if (raw != stable && now_ms - changed_at >= 50) {
            stable = raw;
            if (stable) capture_one_frame();
        }
        vTaskDelay(pdMS_TO_TICKS(20));
    }
}
